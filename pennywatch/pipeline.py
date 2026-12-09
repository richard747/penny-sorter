"""Preview loop, still capture, and the background processing queue.

The preview thread only detects a circle and waits for it to sit still. The
worker thread classifies the still, runs OCR, applies the flag rules, and
writes the log. A queue of two keeps a slow Tesseract call from piling up
frames on a 512 MB Pi.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from pennywatch.classify import Classification, Classifier
from pennywatch.config import AppConfig
from pennywatch.detect import StabilityTracker, annotate, crop_coin, detect_coin
from pennywatch.flags import Assessment, evaluate_flags
from pennywatch.ocr import OcrResult, read_date_and_mint, skipped_reverse
from pennywatch.store import Store

log = logging.getLogger(__name__)

_STATE_TEXT = {
    "waiting": "Waiting for a coin",
    "tracking": "Coin in frame — hold still",
    "stable": "Capturing",
    "holding": "Saved this side — take the coin away",
    "removed": "Ready for the next coin",
    "cooldown": "Processor is busy — leave the coin a moment",
    "starting": "Starting",
}


def new_id(now: datetime | None = None) -> str:
    moment = now or datetime.now()
    return f"{moment.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"


def observation_from(classification, ocr) -> dict:
    return {
        "side": classification.side,
        "reverse_type": classification.reverse_type,
        "confidence": float(classification.confidence),
        "metal": classification.metal,
        "metal_confidence": float(classification.metal_confidence),
        "year": ocr.year,
        "mint": ocr.mint,
        "ocr_confidence": ocr.confidence,
        "ocr_message": ocr.message,
        "guess": classification.guess,
        "scores": dict(classification.scores),
    }


def assessment_from_observations(observations: list[dict]) -> Assessment:
    reverse = next((item for item in observations if item.get("side") == "reverse"), None)
    obverse = next((item for item in observations if item.get("side") == "obverse"), None)
    if reverse and obverse:
        side = "both"
    elif reverse:
        side = "reverse"
    elif obverse:
        side = "obverse"
    else:
        side = observations[0]["side"] if observations else "unknown"
    confidences = [float(item["confidence"]) for item in observations] or [0.0]
    metal_source = max(observations, key=lambda item: float(item.get("metal_confidence") or 0.0))
    if obverse is not None:
        year = obverse.get("year")
        mint = obverse.get("mint")
        ocr_confidence = obverse.get("ocr_confidence")
        guess = obverse.get("guess") or ""
    elif side == "reverse":
        year = None
        mint = None
        ocr_confidence = None
        guess = (reverse or observations[0]).get("guess") or ""
    else:
        unknown = observations[0]
        year = unknown.get("year")
        mint = unknown.get("mint")
        ocr_confidence = unknown.get("ocr_confidence")
        guess = unknown.get("guess") or ""
    if reverse and reverse.get("guess"):
        guess = reverse["guess"]
    return Assessment(
        side=side,
        reverse_type=None if reverse is None else reverse.get("reverse_type"),
        classification_confidence=min(confidences),
        metal=metal_source.get("metal") or "unknown",
        metal_confidence=float(metal_source.get("metal_confidence") or 0.0),
        year=year,
        mint=mint,
        ocr_confidence=ocr_confidence,
        guess=guess or "",
    )


class Pipeline:
    def __init__(
        self,
        cfg: AppConfig,
        camera,
        store: Store,
        ocr_fn=None,
        async_processing: bool = True,
    ):
        self.cfg = cfg
        self.camera = camera
        self.store = store
        self.ocr_fn = ocr_fn or read_date_and_mint
        self.async_processing = async_processing
        self.classifier = Classifier(cfg.classify)
        self.tracker = StabilityTracker(cfg.detect)
        self.jobs: queue.Queue = queue.Queue(maxsize=2)
        self._stop = False
        self._status_lock = threading.Lock()
        self.status = {
            "state": "starting",
            "label": _STATE_TEXT["starting"],
            "coin_found": False,
            "message": "Starting the camera",
            "fps": 0.0,
        }
        self._live_path = Path(cfg.storage.dir) / "live.jpg"
        self._status_path = Path(cfg.storage.dir) / "status.json"

    def snapshot_status(self) -> dict:
        with self._status_lock:
            return dict(self.status)

    def request_stop(self) -> None:
        self._stop = True

    def process_still(self, image: np.ndarray) -> dict:
        """Classify one still and log it. Safe to call directly from tests."""
        detection = detect_coin(image, self.cfg.detect)
        if not detection.found:
            classification = Classification(
                side="unknown",
                reverse_type=None,
                confidence=0.0,
                metal="unknown",
                metal_confidence=0.0,
                guess="",
                orientation_deg=0.0,
            )
            ocr = OcrResult(True, None, None, 0.0, 0.0, 0.0, message="no coin found in the still")
            labeled = "capture"
        else:
            crop = crop_coin(image, detection, int(self.cfg.classify.template_size))
            classification = self.classifier.classify(crop)
            if classification.side == "reverse":
                ocr = skipped_reverse()
            else:
                ocr = self.ocr_fn(crop, self.cfg.ocr)
            labeled = classification.side if classification.side in {"obverse", "reverse"} else "capture"
        observation = observation_from(classification, ocr)
        return self._commit(observation, {labeled: image})

    def _commit(self, observation: dict, images: dict[str, np.ndarray]) -> dict:
        previous = self.store.latest()
        if self._can_pair(previous, observation):
            observations = list(previous.get("observations") or [])
            observations.append(observation)
            merged_images = {}
            for label, relative in (previous.get("images") or {}).items():
                path = self.store.resolve_image(relative)
                if path is None:
                    continue
                loaded = cv2.imread(str(path), cv2.IMREAD_COLOR)
                if loaded is not None:
                    merged_images[label] = loaded
            merged_images.update(images)
            record = self._record(previous["id"], previous["timestamp"], observations)
            stored = self.store.replace(
                previous["id"],
                record,
                merged_images,
                keep_images=self.cfg.storage.retain_unflagged_images,
            )
            self._set_status(extra=f"Paired both sides of {stored['id']}")
            return stored
        now = datetime.now(timezone.utc).astimezone()
        record = self._record(new_id(now), now.isoformat(timespec="seconds"), [observation])
        stored = self.store.add(record, images, keep_images=self.cfg.storage.retain_unflagged_images)
        note = "flagged for review" if stored["flagged"] else "logged"
        self._set_status(extra=f"Captured {stored['id']} ({note})")
        return stored

    def _record(self, coin_id: str, timestamp: str, observations: list[dict]) -> dict:
        assessment = assessment_from_observations(observations)
        decision = evaluate_flags(assessment, self.cfg.flags)
        obverse = next((item for item in observations if item["side"] == "obverse"), None)
        reverse = next((item for item in observations if item["side"] == "reverse"), None)
        return {
            "id": coin_id,
            "timestamp": timestamp,
            "side": assessment.side,
            "sides": [item["side"] for item in observations],
            "reverse_type": assessment.reverse_type,
            "classification_confidence": round(assessment.classification_confidence, 4),
            "obverse_confidence": None if obverse is None else round(float(obverse["confidence"]), 4),
            "reverse_confidence": None if reverse is None else round(float(reverse["confidence"]), 4),
            "metal": assessment.metal,
            "metal_confidence": round(assessment.metal_confidence, 4),
            "year": assessment.year,
            "mint": assessment.mint,
            "ocr_confidence": assessment.ocr_confidence,
            "ocr_message": None if obverse is None else obverse.get("ocr_message"),
            "guess": assessment.guess,
            "flagged": decision.flagged,
            "reasons": [reason.as_dict() for reason in decision.reasons],
            "status": "pending",
            "observations": observations,
        }

    def _can_pair(self, previous: dict | None, observation: dict) -> bool:
        if not self.cfg.pairing.enabled or previous is None:
            return False
        if previous.get("status") != "pending":
            return False
        if observation.get("side") not in {"obverse", "reverse"}:
            return False
        try:
            then = datetime.fromisoformat(previous["timestamp"])
        except (TypeError, ValueError):
            return False
        if then.tzinfo is None:
            now = datetime.now()
        else:
            now = datetime.now(then.tzinfo)
        if (now - then).total_seconds() > self.cfg.pairing.window_seconds:
            return False
        seen = set(previous.get("sides") or [])
        if seen >= {"obverse", "reverse"}:
            return False
        if observation["side"] in seen:
            return False
        if not seen.intersection({"obverse", "reverse"}):
            return False
        return True

    def _set_status(self, state: str | None = None, coin_found: bool | None = None, extra: str | None = None, fps: float | None = None) -> None:
        with self._status_lock:
            if state is not None:
                self.status["state"] = state
                self.status["label"] = _STATE_TEXT.get(state, state)
            if coin_found is not None:
                self.status["coin_found"] = coin_found
            if extra is not None:
                self.status["message"] = extra
            if fps is not None:
                self.status["fps"] = round(fps, 1)
            payload = dict(self.status)
        try:
            self._status_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._status_path.with_suffix(".json.tmp")
            import json

            tmp.write_text(json.dumps(payload), encoding="utf-8")
            tmp.replace(self._status_path)
        except OSError:
            log.debug("could not write status file", exc_info=True)

    def _write_live(self, frame: np.ndarray) -> None:
        self._live_path.parent.mkdir(parents=True, exist_ok=True)
        ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
        if not ok:
            return
        tmp = self._live_path.with_suffix(".jpg.tmp")
        tmp.write_bytes(encoded.tobytes())
        tmp.replace(self._live_path)

    def _handle_preview(self, frame: np.ndarray) -> None:
        detection = detect_coin(frame, self.cfg.detect)
        event = self.tracker.update(detection)
        self._write_live(annotate(frame, detection, event))
        self._set_status(state=event, coin_found=detection.found)
        if event != "stable":
            return
        still = self.camera.capture_still()
        if still is None:
            self.tracker.release_hold()
            self._set_status(extra="Still capture failed")
            return
        if not self.async_processing:
            try:
                self.process_still(still)
            except Exception:
                log.exception("processing failed")
            return
        try:
            self.jobs.put_nowait(still)
        except queue.Full:
            self.tracker.release_hold()
            self._set_status(state="cooldown", extra="Processor is busy; it will try this coin again")

    def _worker(self) -> None:
        while True:
            item = self.jobs.get()
            try:
                if item is None:
                    return
                self.process_still(item)
            except Exception:
                log.exception("processing failed")
            finally:
                self.jobs.task_done()

    def run(self, max_frames: int | None = None) -> None:
        self._stop = False
        worker = None
        if self.async_processing:
            worker = threading.Thread(target=self._worker, name="pennywatch-worker", daemon=True)
            worker.start()
        processed = 0
        last_tick = time.monotonic()
        frames_since = 0
        interval = max(0.0, self.cfg.camera.preview_interval_ms / 1000.0)
        failures = 0
        try:
            while not self._stop:
                if max_frames is not None and processed >= max_frames:
                    break
                try:
                    frame = self.camera.read_preview()
                except Exception:
                    failures += 1
                    log.exception("preview failed")
                    if failures >= 8:
                        raise
                    time.sleep(0.5)
                    continue
                failures = 0
                processed += 1
                if frame is None:
                    break
                self._handle_preview(frame)
                frames_since += 1
                now = time.monotonic()
                if now - last_tick >= 1.0:
                    self._set_status(fps=frames_since / (now - last_tick))
                    frames_since = 0
                    last_tick = now
                if interval:
                    time.sleep(interval)
        finally:
            self._stop = True
            if worker is not None:
                self.jobs.put(None)
                worker.join(timeout=60)
