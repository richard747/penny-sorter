"""Small phone-friendly review UI. One process, no extra frontend build."""

from __future__ import annotations

import json
import re
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, abort, redirect, render_template, request, send_file, url_for

from pennywatch.store import Store

_COIN_ID = re.compile(r"^[A-Za-z0-9_-]{1,80}$")
_IMAGE_NAME = re.compile(r"^(obverse|reverse|capture)$")


def _placeholder_jpeg() -> bytes:
    image = np.zeros((240, 320, 3), np.uint8)
    image[:] = (26, 20, 16)
    cv2.putText(
        image,
        "waiting for the camera",
        (28, 124),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (220, 210, 200),
        1,
        cv2.LINE_AA,
    )
    ok, encoded = cv2.imencode(".jpg", image)
    if not ok:
        return b""
    return encoded.tobytes()


def create_app(store: Store, pipeline=None, live_path: Path | None = None) -> Flask:
    web_dir = Path(__file__).resolve().parent / "web"
    app = Flask(
        __name__,
        template_folder=str(web_dir / "templates"),
        static_folder=str(web_dir / "static"),
    )
    app.config["STORE"] = store
    app.config["PIPELINE"] = pipeline
    app.config["LIVE_PATH"] = Path(live_path) if live_path else store.root / "live.jpg"

    def status() -> dict:
        if pipeline is not None:
            return pipeline.snapshot_status()
        path = store.root / "status.json"
        if path.is_file():
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                pass
        return {
            "state": "offline",
            "label": "Scanner is not running",
            "coin_found": False,
            "message": "Start pennywatch to see a live preview.",
            "fps": 0,
        }

    @app.get("/")
    def index():
        counts = store.counts()
        return render_template(
            "index.html",
            status=status(),
            latest=store.latest(),
            counts=counts,
        )

    @app.get("/review")
    def review():
        show = request.args.get("show", "pending")
        records = [record for record in store.list_records() if record.get("flagged")]
        if show != "all":
            records = [record for record in records if record.get("status") == "pending"]
        records.reverse()
        return render_template("review.html", coins=records, show=show, counts=store.counts())

    @app.get("/coin/<coin_id>")
    def coin(coin_id: str):
        if not _COIN_ID.match(coin_id):
            abort(404)
        record = store.get(coin_id)
        if record is None:
            abort(404)
        return render_template("coin.html", coin=record)

    @app.post("/coin/<coin_id>/status")
    def set_status(coin_id: str):
        if not _COIN_ID.match(coin_id):
            abort(404)
        status_value = (request.form.get("status") or "").strip().lower()
        if status_value not in {"pending", "reviewed", "keep", "discard"}:
            abort(400)
        updated = store.update_status(coin_id, status_value)
        if updated is None:
            abort(404)
        return redirect(url_for("coin", coin_id=coin_id))

    @app.get("/media/<coin_id>/<name>")
    def media(coin_id: str, name: str):
        if not _COIN_ID.match(coin_id) or not _IMAGE_NAME.match(name):
            abort(404)
        record = store.get(coin_id)
        if record is None:
            abort(404)
        relative = (record.get("images") or {}).get(name)
        if not relative:
            abort(404)
        path = store.resolve_image(relative)
        if path is None:
            abort(404)
        return send_file(path, mimetype="image/jpeg")

    @app.get("/live.jpg")
    def live():
        path = app.config["LIVE_PATH"]
        if path.is_file():
            response = send_file(path, mimetype="image/jpeg")
        else:
            response = app.response_class(_placeholder_jpeg(), mimetype="image/jpeg")
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.get("/api/status")
    def api_status():
        payload = status()
        payload["counts"] = store.counts()
        latest = store.latest()
        payload["latest_id"] = None if latest is None else latest.get("id")
        return payload

    @app.get("/health")
    def health():
        return {"ok": True}

    return app
