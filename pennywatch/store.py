"""JSON and CSV log of every capture, plus image folders for review."""

from __future__ import annotations

import csv
import json
import threading
from pathlib import Path

import cv2
import numpy as np

CSV_FIELDS = [
    "id",
    "timestamp",
    "side",
    "reverse_type",
    "classification_confidence",
    "metal",
    "metal_confidence",
    "year",
    "mint",
    "ocr_confidence",
    "flagged",
    "reasons",
    "status",
    "image",
]


class Store:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.json_path = self.root / "coins.json"
        self.csv_path = self.root / "coins.csv"
        self._lock = threading.Lock()
        self._records: list[dict] = []
        if self.json_path.is_file():
            try:
                loaded = json.loads(self.json_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                loaded = []
            if isinstance(loaded, list):
                self._records = loaded

    def add(self, record: dict, images: dict[str, np.ndarray], keep_images: bool) -> dict:
        with self._lock:
            stored = self._write_record(record, images, keep_images)
            self._records.append(stored)
            self._flush()
            return stored

    def replace(self, coin_id: str, record: dict, images: dict[str, np.ndarray], keep_images: bool) -> dict:
        with self._lock:
            self._delete_files(coin_id)
            stored = self._write_record(record, images, keep_images)
            for index, existing in enumerate(self._records):
                if existing.get("id") == coin_id:
                    self._records[index] = stored
                    break
            else:
                self._records.append(stored)
            self._flush()
            return stored

    def update_status(self, coin_id: str, status: str) -> dict | None:
        if status not in {"pending", "reviewed", "keep", "discard"}:
            raise ValueError(f"unknown status {status!r}")
        with self._lock:
            for record in self._records:
                if record.get("id") == coin_id:
                    record["status"] = status
                    self._flush()
                    return record
        return None

    def get(self, coin_id: str) -> dict | None:
        with self._lock:
            for record in self._records:
                if record.get("id") == coin_id:
                    return json.loads(json.dumps(record))
        return None

    def list_records(self) -> list[dict]:
        with self._lock:
            return json.loads(json.dumps(self._records))

    def latest(self) -> dict | None:
        with self._lock:
            if not self._records:
                return None
            return json.loads(json.dumps(self._records[-1]))

    def counts(self) -> dict:
        with self._lock:
            flagged = [record for record in self._records if record.get("flagged")]
            pending = [record for record in flagged if record.get("status") == "pending"]
            return {
                "total": len(self._records),
                "flagged": len(flagged),
                "pending": len(pending),
            }

    def _write_record(self, record: dict, images: dict[str, np.ndarray], keep_images: bool) -> dict:
        stored = json.loads(json.dumps(record))
        folder_name = "review" if stored.get("flagged") else "passed"
        rel_images: dict[str, str] = {}
        save = bool(stored.get("flagged") or keep_images)
        if save and images:
            dest = self.root / folder_name / stored["id"]
            dest.mkdir(parents=True, exist_ok=True)
            for label, image in images.items():
                if image is None:
                    continue
                filename = f"{label}.jpg"
                path = dest / filename
                ok = cv2.imwrite(str(path), image, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                if ok:
                    rel_images[label] = f"{folder_name}/{stored['id']}/{filename}"
            (dest / "record.json").write_text(json.dumps(stored | {"images": rel_images}, indent=2), encoding="utf-8")
        stored["images"] = rel_images
        stored["image"] = rel_images.get("reverse") or rel_images.get("obverse") or rel_images.get("capture")
        return stored

    def _delete_files(self, coin_id: str) -> None:
        for folder_name in ("review", "passed"):
            path = self.root / folder_name / coin_id
            if not path.is_dir():
                continue
            for child in path.iterdir():
                if child.is_file():
                    child.unlink()
            path.rmdir()

    def _flush(self) -> None:
        payload = json.dumps(self._records, indent=2)
        tmp = self.json_path.with_suffix(".json.tmp")
        tmp.write_text(payload, encoding="utf-8")
        tmp.replace(self.json_path)
        with self.csv_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
            writer.writeheader()
            for record in self._records:
                reasons = record.get("reasons") or []
                codes = ";".join(reason.get("code", "") for reason in reasons)
                writer.writerow(
                    {
                        "id": record.get("id"),
                        "timestamp": record.get("timestamp"),
                        "side": record.get("side"),
                        "reverse_type": record.get("reverse_type") or "",
                        "classification_confidence": record.get("classification_confidence"),
                        "metal": record.get("metal"),
                        "metal_confidence": record.get("metal_confidence"),
                        "year": "" if record.get("year") is None else record.get("year"),
                        "mint": "" if record.get("mint") is None else record.get("mint"),
                        "ocr_confidence": "" if record.get("ocr_confidence") is None else record.get("ocr_confidence"),
                        "flagged": record.get("flagged"),
                        "reasons": codes,
                        "status": record.get("status"),
                        "image": record.get("image") or "",
                    }
                )

    def resolve_image(self, relative: str) -> Path | None:
        path = (self.root / relative).resolve()
        root = self.root.resolve()
        if root not in path.parents and path != root:
            return None
        if not path.is_file():
            return None
        return path
