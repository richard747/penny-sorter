"""Camera backends.

``Picamera2Camera`` is what runs on a Raspberry Pi. ``MockCamera`` replays still
images so the rest of the pipeline can be tested on a laptop.
"""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np

from pennywatch.config import CameraConfig

log = logging.getLogger(__name__)

_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


class MockCamera:
    """Serve frames from memory or from a directory, in filename order."""

    def __init__(
        self,
        frames: list[np.ndarray] | None = None,
        directory: str | Path | None = None,
        loop: bool = False,
    ):
        if frames is not None:
            self.frames = list(frames)
        else:
            folder = Path(directory or "samples/demo")
            paths = [
                path
                for path in sorted(folder.iterdir())
                if path.is_file() and path.suffix.lower() in _IMAGE_SUFFIXES
            ] if folder.is_dir() else []
            if not paths:
                raise FileNotFoundError(f"no images for the mock camera in {folder}")
            loaded = []
            for path in paths:
                image = cv2.imread(str(path), cv2.IMREAD_COLOR)
                if image is not None:
                    loaded.append(image)
            if not loaded:
                raise FileNotFoundError(f"could not read images in {folder}")
            self.frames = loaded
        self.loop = loop
        self.index = 0
        self._current: np.ndarray | None = self.frames[0] if self.frames else None

    def read_preview(self) -> np.ndarray | None:
        if self.index >= len(self.frames):
            if self.loop and self.frames:
                self.index = 0
            else:
                return None
        frame = self.frames[self.index]
        self.index += 1
        self._current = frame
        return frame.copy()

    def capture_still(self) -> np.ndarray | None:
        if self._current is None:
            return None
        return self._current.copy()

    def close(self) -> None:
        return None


def _picamera2_available() -> bool:
    try:
        import picamera2  # noqa: F401
    except Exception:
        return False
    return True


class Picamera2Camera:
    """Low-resolution preview, full still on demand.

    Mode switches are the expensive part, so the preview loop never requests a
    still until a coin has been sitting still. Camera Module 3 can autofocus;
    fixed-focus modules ignore the focus controls.
    """

    def __init__(self, cfg: CameraConfig):
        self.cfg = cfg
        self._started = False
        self._open()

    def _open(self) -> None:
        try:
            from picamera2 import Picamera2
        except Exception as exc:  # pragma: no cover - hardware only
            raise RuntimeError(
                "picamera2 is not importable. On Raspberry Pi OS Bookworm install "
                "python3-picamera2, or set camera.backend to mock."
            ) from exc
        self.picam2 = Picamera2()
        self.preview_config = self.picam2.create_preview_configuration(
            main={"size": tuple(self.cfg.preview_size), "format": "RGB888"}
        )
        self.still_config = self.picam2.create_still_configuration(
            main={"size": tuple(self.cfg.still_size), "format": "RGB888"}
        )
        self.picam2.configure(self.preview_config)
        self.picam2.start()
        self._started = True
        self._apply_controls()

    def _apply_controls(self) -> None:
        controls = {}
        for key, value in (self.cfg.controls or {}).items():
            if isinstance(value, (bool, int, float)):
                controls[key] = value
        self._apply_focus(controls)
        if not controls:
            return
        try:
            self.picam2.set_controls(controls)
        except Exception:
            log.warning("camera controls were rejected: %s", controls, exc_info=True)

    def _apply_focus(self, controls: dict) -> None:
        available = set()
        try:
            available = set(self.picam2.camera_controls)
        except Exception:
            log.info("could not read camera controls; leaving focus alone")
            return
        if "AfMode" not in available:
            log.info("camera has no autofocus (fixed-focus module); focus settings ignored")
            return
        try:
            from libcamera import controls as lib_controls

            manual = lib_controls.AfModeEnum.Manual
            auto = lib_controls.AfModeEnum.Auto
            continuous = lib_controls.AfModeEnum.Continuous
        except Exception:
            manual, auto, continuous = 0, 1, 2
        mode = (self.cfg.focus_mode or "continuous").lower()
        if mode == "manual" and self.cfg.lens_position is not None and "LensPosition" in available:
            controls["AfMode"] = manual
            controls["LensPosition"] = float(self.cfg.lens_position)
        elif mode == "auto":
            controls["AfMode"] = auto
        else:
            controls["AfMode"] = continuous

    def _as_bgr(self, array: np.ndarray) -> np.ndarray:
        frame = np.ascontiguousarray(array)
        if frame.ndim == 3 and frame.shape[2] == 4:
            frame = frame[:, :, :3]
        if self.cfg.swap_rb and frame.ndim == 3 and frame.shape[2] == 3:
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        return frame

    def read_preview(self) -> np.ndarray:
        return self._as_bgr(self.picam2.capture_array("main"))

    def capture_still(self) -> np.ndarray:
        try:
            array = self.picam2.switch_mode_and_capture_array(self.still_config, "main")
            return self._as_bgr(array)
        finally:
            try:
                self.picam2.switch_mode(self.preview_config)
            except Exception:
                log.exception("failed to return to preview mode")

    def close(self) -> None:
        if not self._started:
            return
        try:
            self.picam2.stop()
        except Exception:
            log.exception("error stopping camera")
        self._started = False


def open_camera(cfg: CameraConfig):
    backend = (cfg.backend or "auto").lower()
    if backend == "auto":
        backend = "picamera2" if _picamera2_available() else "mock"
        if backend == "mock":
            log.warning("picamera2 is not available; using the mock camera at %s", cfg.mock_dir)
    if backend == "mock":
        return MockCamera(directory=cfg.mock_dir, loop=cfg.loop)
    if backend == "picamera2":
        return Picamera2Camera(cfg)
    raise ValueError(f"unknown camera backend {cfg.backend!r}")
