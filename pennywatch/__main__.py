"""Command line entry points.

    python -m pennywatch all --config config.yaml
    python -m pennywatch run --config config.yaml
    python -m pennywatch web --config config.yaml
    python -m pennywatch classify samples/crop_wheat.png
    python -m pennywatch generate-samples
    python -m pennywatch train --dataset dataset --out models/penny.npz
"""

from __future__ import annotations

import argparse
import json
import logging
import signal
import threading
from pathlib import Path

import cv2

from pennywatch import __version__
from pennywatch.camera import open_camera
from pennywatch.classify import classify_coin
from pennywatch.config import load_config
from pennywatch.detect import crop_coin, detect_coin
from pennywatch.pipeline import Pipeline
from pennywatch.store import Store
from pennywatch.synth import write_samples
from pennywatch.train import train_directory
from pennywatch.webapp import create_app


def _serve(cfg, store, pipeline) -> None:
    app = create_app(store, pipeline=pipeline, live_path=Path(cfg.storage.dir) / "live.jpg")
    thread = threading.Thread(
        target=lambda: app.run(
            host=cfg.web.host,
            port=cfg.web.port,
            threaded=True,
            use_reloader=False,
        ),
        name="pennywatch-web",
        daemon=True,
    )
    thread.start()
    logging.getLogger(__name__).info("review UI at http://%s:%s", cfg.web.host, cfg.web.port)


def _run_scanner(cfg, serve: bool) -> None:
    store = Store(cfg.storage.dir)
    camera = open_camera(cfg.camera)
    pipeline = Pipeline(cfg, camera, store, async_processing=True)

    def _stop(signum, _frame) -> None:
        logging.getLogger(__name__).info("signal %s, stopping", signum)
        pipeline.request_stop()

    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)
    if serve:
        _serve(cfg, store, pipeline)
    try:
        pipeline.run()
    finally:
        camera.close()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="pennywatch", description="Lincoln cent watcher for a Raspberry Pi.")
    parser.add_argument("--config", default=None, help="YAML config. Defaults to ./config.yaml when present.")
    parser.add_argument("--version", action="version", version=f"pennywatch {__version__}")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("all", help="Run the scanner and the review web UI.")
    sub.add_parser("run", help="Run the scanner without the web UI.")
    sub.add_parser("web", help="Serve the review UI for an existing data directory.")

    classify_parser = sub.add_parser("classify", help="Classify one still image and print JSON.")
    classify_parser.add_argument("image")

    samples_parser = sub.add_parser("generate-samples", help="Write synthetic penny images.")
    samples_parser.add_argument("--out", default="samples")

    train_parser = sub.add_parser("train", help="Train the optional prototype model from labeled photos.")
    train_parser.add_argument("--dataset", required=True)
    train_parser.add_argument("--out", default="models/penny.npz")

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    if args.cmd == "generate-samples":
        written = write_samples(Path(args.out))
        print(f"wrote {len(written)} images under {args.out}")
        return

    cfg = load_config(args.config)

    if args.cmd == "train":
        counts = train_directory(Path(args.dataset), Path(args.out), cfg.classify)
        print(json.dumps({"model": args.out, "counts": counts}, indent=2))
        return

    if args.cmd == "classify":
        image = cv2.imread(args.image, cv2.IMREAD_COLOR)
        if image is None:
            raise SystemExit(f"could not read {args.image}")
        detection = detect_coin(image, cfg.detect)
        crop = crop_coin(image, detection, cfg.classify.template_size) if detection.found else image
        result = classify_coin(crop, cfg.classify)
        print(json.dumps({"detection": detection.as_dict(), "classification": result.as_dict()}, indent=2))
        return

    if args.cmd == "web":
        store = Store(cfg.storage.dir)
        app = create_app(store, pipeline=None, live_path=Path(cfg.storage.dir) / "live.jpg")
        app.run(host=cfg.web.host, port=cfg.web.port, threaded=True, use_reloader=False)
        return

    _run_scanner(cfg, serve=(args.cmd == "all"))


if __name__ == "__main__":
    main()
