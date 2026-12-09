"""Light coin detection for the live preview.

The preview on a Pi Zero 2 W is meant to stay small (about 320x240). A penny on
a dark mat is a bright, round blob, so the fast path is a threshold and a
circularity check. Hough circles are only a fallback for low-contrast frames.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from pennywatch.config import DetectConfig


@dataclass
class Detection:
    found: bool
    cx: float = 0.0
    cy: float = 0.0
    r: float = 0.0
    circularity: float = 0.0
    score: float = 0.0
    method: str = ""

    def as_dict(self) -> dict:
        return {
            "found": self.found,
            "cx": round(self.cx, 2),
            "cy": round(self.cy, 2),
            "r": round(self.r, 2),
            "circularity": round(self.circularity, 3),
            "score": round(self.score, 3),
            "method": self.method,
        }


def _contours(mask: np.ndarray):
    found = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    # OpenCV 3 returned (image, contours, hierarchy); 4 and 5 return (contours, hierarchy).
    if len(found) == 3:
        return found[1]
    return found[0]


def _disk_fill(mask: np.ndarray, cx: float, cy: float, radius: float) -> float:
    """Fraction of the disk that the foreground mask actually covers."""
    height, width = mask.shape
    yy, xx = np.ogrid[:height, :width]
    disk = (xx - cx) ** 2 + (yy - cy) ** 2 <= (radius * 0.90) ** 2
    count = int(disk.sum())
    if count < 10:
        return 0.0
    return float((mask[disk] > 0).mean())


def _contrast_ok(gray: np.ndarray, contour, minimum: float) -> bool:
    mask = np.zeros(gray.shape, np.uint8)
    cv2.drawContours(mask, [contour], -1, 255, -1)
    inside = gray[mask > 0]
    outside = gray[mask == 0]
    if inside.size == 0 or outside.size == 0:
        return False
    return float(inside.mean()) >= float(outside.mean()) + minimum


def _consider_contours(
    gray: np.ndarray,
    mask: np.ndarray,
    cfg: DetectConfig,
    min_r: float,
    max_r: float,
    contrast: float,
) -> Detection | None:
    height, width = gray.shape
    best: Detection | None = None
    for contour in _contours(mask):
        area = float(cv2.contourArea(contour))
        if area <= 1:
            continue
        perimeter = float(cv2.arcLength(contour, True))
        if perimeter <= 1:
            continue
        circularity = 4.0 * math.pi * area / (perimeter * perimeter)
        if circularity < cfg.min_circularity:
            continue
        (cx, cy), radius = cv2.minEnclosingCircle(contour)
        if radius < min_r or radius > max_r:
            continue
        if cx - radius < 1 or cy - radius < 1 or cx + radius > width - 1 or cy + radius > height - 1:
            continue
        if not _contrast_ok(gray, contour, contrast):
            continue
        contour_mask = np.zeros_like(gray)
        cv2.drawContours(contour_mask, [contour], -1, 255, -1)
        if _disk_fill(contour_mask, cx, cy, radius) < 0.82:
            continue
        # Prefer round blobs near the middle of the rig.
        norm = math.hypot(cx - width / 2, cy - height / 2) / (math.hypot(width, height) / 2)
        score = circularity * (1.0 - 0.25 * min(1.0, norm))
        if best is None or score > best.score:
            best = Detection(True, float(cx), float(cy), float(radius), float(circularity), float(score), "contour")
    return best


def detect_coin(frame: np.ndarray, cfg: DetectConfig | None = None) -> Detection:
    """Find one penny in a BGR or gray frame. ``found`` is False when the rig is empty."""
    cfg = cfg or DetectConfig()
    if frame is None or frame.size == 0:
        return Detection(False)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    height, width = gray.shape
    short = float(min(height, width))
    min_r = cfg.min_radius_frac * short
    max_r = cfg.max_radius_frac * short

    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    opened = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)

    if cfg.background == "light":
        candidates = [cv2.bitwise_not(opened)]
        contrast = cfg.min_contrast
    elif cfg.background == "auto":
        candidates = [opened, cv2.bitwise_not(opened)]
        contrast = cfg.min_contrast
    else:
        candidates = [opened]
        contrast = cfg.min_contrast

    best: Detection | None = None
    for candidate in candidates:
        found = _consider_contours(gray, candidate, cfg, min_r, max_r, contrast)
        if found is not None and (best is None or found.score > best.score):
            best = found
    if best is not None:
        return best

    # Fallback: an edge circle, for a penny that does not threshold cleanly.
    circles = cv2.HoughCircles(
        gray,
        cv2.HOUGH_GRADIENT,
        dp=cfg.hough_dp,
        minDist=max(20.0, min_r),
        param1=cfg.hough_param1,
        param2=cfg.hough_param2,
        minRadius=int(min_r),
        maxRadius=int(max_r),
    )
    if circles is None:
        return Detection(False)
    choice = None
    for cx, cy, radius in circles[0]:
        if cx - radius < 1 or cy - radius < 1 or cx + radius > width - 1 or cy + radius > height - 1:
            continue
        # A square or a bright corner can still produce a Hough hit. Require the
        # otsu foreground to actually fill the disk.
        fill_mask = opened if cfg.background != "light" else cv2.bitwise_not(opened)
        if _disk_fill(fill_mask, float(cx), float(cy), float(radius)) < 0.75:
            continue
        norm = math.hypot(cx - width / 2, cy - height / 2) / (math.hypot(width, height) / 2)
        score = 1.0 - 0.25 * min(1.0, norm)
        if choice is None or score > choice.score:
            choice = Detection(True, float(cx), float(cy), float(radius), 0.0, float(score), "hough")
    return choice or Detection(False)


class StabilityTracker:
    """Watch detections until a coin sits still, then until it is taken away.

    The live loop calls :meth:`update` once per preview frame.

    * ``"stable"`` is returned on the single frame where the coin first qualifies
      for a still capture.
    * Further frames return ``"holding"`` until the coin has been gone for
      ``absent_frames`` frames, which returns ``"removed"``.
    """

    def __init__(self, cfg: DetectConfig | None = None):
        cfg = cfg or DetectConfig()
        self.need = max(1, int(cfg.stability_frames))
        self.center_tol = float(cfg.stability_center_px)
        self.radius_tol = float(cfg.stability_radius_px)
        self.absent_need = max(1, int(cfg.absent_frames))
        self.cooldown_frames = max(0, int(cfg.busy_cooldown_frames))
        self.holding = False
        self._count = 0
        self._absent = 0
        self._cooldown = 0
        self._last: Detection | None = None

    def reset(self) -> None:
        self.holding = False
        self._count = 0
        self._absent = 0
        self._cooldown = 0
        self._last = None

    def release_hold(self) -> None:
        """The still was not accepted (worker queue full). Try again after a short pause."""
        self.holding = False
        self._absent = 0
        self._count = 0
        self._last = None
        self._cooldown = self.cooldown_frames

    def _close(self, a: Detection, b: Detection) -> bool:
        return (
            math.hypot(a.cx - b.cx, a.cy - b.cy) <= self.center_tol
            and abs(a.r - b.r) <= self.radius_tol
        )

    def update(self, detection: Detection) -> str:
        if self._cooldown:
            self._cooldown -= 1
            return "cooldown"

        if self.holding:
            if not detection.found:
                self._absent += 1
                if self._absent >= self.absent_need:
                    self.holding = False
                    self._absent = 0
                    self._count = 0
                    self._last = None
                    return "removed"
                return "holding"
            self._absent = 0
            return "holding"

        if not detection.found:
            self._count = 0
            self._last = None
            return "waiting"

        if self._last is not None and self._close(self._last, detection):
            self._count += 1
        else:
            self._count = 1
        self._last = detection
        if self._count >= self.need:
            self.holding = True
            self._absent = 0
            return "stable"
        return "tracking"


def crop_coin(frame: np.ndarray, detection: Detection, size: int = 128, radius_frac: float = 0.46) -> np.ndarray:
    """Cut a square around the detection and scale it to ``size``.

    The penny is centered and its radius is ``radius_frac * size``, matching
    :func:`pennywatch.synth.render_class`.
    """
    if not detection.found or detection.r <= 1:
        raise ValueError("crop_coin requires a positive detection")
    height, width = frame.shape[:2]
    side = detection.r / float(radius_frac)
    half = side / 2.0
    x0 = int(round(detection.cx - half))
    y0 = int(round(detection.cy - half))
    x1 = int(round(detection.cx + half))
    y1 = int(round(detection.cy + half))
    side_px = max(x1 - x0, y1 - y0, 2)
    canvas = np.zeros((side_px, side_px, 3), np.uint8)
    src_x0, src_y0 = max(0, x0), max(0, y0)
    src_x1, src_y1 = min(width, x0 + side_px), min(height, y0 + side_px)
    dst_x0, dst_y0 = src_x0 - x0, src_y0 - y0
    if src_x1 > src_x0 and src_y1 > src_y0:
        canvas[dst_y0 : dst_y0 + (src_y1 - src_y0), dst_x0 : dst_x0 + (src_x1 - src_x0)] = frame[
            src_y0:src_y1, src_x0:src_x1
        ]
    resized = cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA)
    mask = np.zeros((size, size), np.uint8)
    cv2.circle(mask, (size // 2, size // 2), int(round(size * radius_frac)) + 2, 255, -1)
    return cv2.bitwise_and(resized, resized, mask=mask)


def annotate(frame: np.ndarray, detection: Detection, state: str) -> np.ndarray:
    """Draw the live detection on a copy of the preview for the phone UI."""
    out = frame.copy()
    color = (80, 180, 255) if detection.found else (80, 80, 80)
    if detection.found:
        cv2.circle(out, (int(detection.cx), int(detection.cy)), int(detection.r), color, 2)
    cv2.putText(
        out,
        state,
        (8, out.shape[0] - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )
    return out
