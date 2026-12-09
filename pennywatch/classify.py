"""Classify a cropped penny: obverse or reverse, reverse design, and a rough metal color.

The default matcher compares Canny edges with schematic templates from
``pennywatch.synth``, trying a handful of rotations. That is honest about what
it can do: it is a lightweight prototype, strongest when you add your own
photos under ``references/<class>/`` or train ``models/penny.npz``.

Optional model: one L2-normalized gradient histogram per class (see
``pennywatch.train``). If the file is missing, templates are used alone.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from pennywatch.config import ClassifyConfig
from pennywatch.detect import crop_coin, detect_coin
from pennywatch.synth import CLASSES, COIN_RADIUS_FRAC, render_class, rotate_image

log = logging.getLogger(__name__)

_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


@dataclass
class Classification:
    side: str
    reverse_type: str | None
    confidence: float
    metal: str
    metal_confidence: float
    guess: str
    orientation_deg: float
    scores: dict[str, float] = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "side": self.side,
            "reverse_type": self.reverse_type,
            "confidence": round(float(self.confidence), 4),
            "metal": self.metal,
            "metal_confidence": round(float(self.metal_confidence), 4),
            "guess": self.guess,
            "orientation_deg": int(self.orientation_deg),
            "scores": {key: round(float(value), 4) for key, value in self.scores.items()},
        }


def interior_edges(image: np.ndarray) -> np.ndarray:
    """Edges inside the design, ignoring the rim that every class shares."""
    edges = edge_map(image)
    height, width = edges.shape
    mask = np.zeros((height, width), np.uint8)
    radius = int(round(min(height, width) * COIN_RADIUS_FRAC * 0.82))
    cv2.circle(mask, (width // 2, height // 2), max(1, radius), 255, -1)
    return cv2.bitwise_and(edges, mask)


def edge_map(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    edges = cv2.Canny(gray, 40, 120)
    height, width = edges.shape
    mask = np.zeros((height, width), np.uint8)
    cv2.circle(
        mask,
        (width // 2, height // 2),
        int(round(min(width, height) * COIN_RADIUS_FRAC)) + 2,
        255,
        -1,
    )
    return cv2.bitwise_and(edges, mask)


def chamfer_similarity(query_edges: np.ndarray, template_edges: np.ndarray, tolerance_px: float = 7.0) -> float:
    """How well template edges land on query edges. 1 is a perfect overlap.

    A distance transform tolerates a few pixels of rotation or crop error, which
    plain normalized correlation does not. ``tolerance_px`` is the mean distance
    that maps to a score of 0.
    """
    inv = cv2.bitwise_not(query_edges)
    dist = cv2.distanceTransform(inv, cv2.DIST_L2, 3)
    ys, xs = np.where(template_edges > 0)
    if ys.size < 10 or int((query_edges > 0).sum()) < 10:
        return 0.0
    mean_dist = float(dist[ys, xs].mean())
    return max(0.0, 1.0 - mean_dist / float(tolerance_px))


def gradient_descriptor(image: np.ndarray, cells: int = 8, bins: int = 9) -> np.ndarray:
    """Small rotation-sensitive descriptor used by the optional trained prototypes.

    Implemented with Sobel so it runs on both OpenCV 4 (Raspberry Pi OS) and
    OpenCV 5, where ``cv2.HOGDescriptor`` is not always present.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    if gray.shape != (128, 128):
        gray = cv2.resize(gray, (128, 128), interpolation=cv2.INTER_AREA)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    ang = np.mod(np.degrees(np.arctan2(gy, gx)), 180.0)
    height, width = gray.shape
    cell_h, cell_w = height // cells, width // cells
    hist = np.zeros((cells, cells, bins), np.float32)
    for row in range(cells):
        for col in range(cells):
            m = mag[row * cell_h : (row + 1) * cell_h, col * cell_w : (col + 1) * cell_w]
            a = ang[row * cell_h : (row + 1) * cell_h, col * cell_w : (col + 1) * cell_w]
            bucket = np.clip((a / 180.0 * bins).astype(np.int32), 0, bins - 1)
            for index in range(bins):
                hist[row, col, index] = float(m[bucket == index].sum())
    vector = hist.ravel()
    norm = float(np.linalg.norm(vector)) + 1e-6
    return (vector / norm).astype(np.float32)


@lru_cache(maxsize=4)
def _builtin_edges(size: int) -> dict[str, np.ndarray]:
    return {name: interior_edges(render_class(name, size=size)) for name in CLASSES}


def estimate_metal(image: np.ndarray, cfg: ClassifyConfig | None = None) -> tuple[str, float]:
    """Rough copper / zinc / steel guess from the mean color inside the coin.

    Real zinc cents are copper-plated, so they often look like copper. Treat
    this as a hint. Dates (when OCR works) are the better composition signal.
    """
    cfg = cfg or ClassifyConfig()
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    height, width = hsv.shape[:2]
    yy, xx = np.ogrid[:height, :width]
    radius = min(height, width) * COIN_RADIUS_FRAC * 0.85
    mask = (xx - width / 2) ** 2 + (yy - height / 2) ** 2 <= radius**2
    if int(mask.sum()) < 10:
        return "unknown", 0.0
    hue = hsv[:, :, 0][mask].astype(np.float32)
    sat = hsv[:, :, 1][mask].astype(np.float32)
    val = hsv[:, :, 2][mask].astype(np.float32)
    mean_h = float(np.median(hue))
    mean_s = float(sat.mean())
    mean_v = float(val.mean())
    if mean_s <= cfg.metal_steel_max_saturation:
        # How far below the cutoff we are, mapped loosely to 0.55–0.9.
        confidence = min(0.9, 0.55 + (cfg.metal_steel_max_saturation - mean_s) / 120.0)
        return "steel", float(confidence)
    if mean_v >= cfg.metal_zinc_min_value and mean_h <= 40:
        confidence = min(0.85, 0.5 + (mean_v - cfg.metal_zinc_min_value) / 200.0)
        return "zinc", float(confidence)
    if mean_s >= cfg.metal_copper_min_saturation and mean_h <= cfg.metal_copper_max_hue:
        confidence = min(0.8, 0.45 + (mean_s - cfg.metal_copper_min_saturation) / 250.0)
        return "copper", float(confidence)
    return "unknown", 0.25


def _load_model(path: Path) -> dict[str, np.ndarray] | None:
    if not path.is_file():
        return None
    try:
        data = np.load(path, allow_pickle=False)
    except Exception:
        log.warning("could not read classifier model %s", path, exc_info=True)
        return None
    if "classes" not in data:
        log.warning("model %s has no classes array", path)
        return None
    names = [str(item) for item in data["classes"].tolist()]
    model = {}
    for name in names:
        if name not in data:
            continue
        vector = np.asarray(data[name], dtype=np.float32).ravel()
        norm = float(np.linalg.norm(vector)) + 1e-6
        model[name] = vector / norm
    return model or None


def _load_references(directory: Path, size: int, limit: int) -> dict[str, list[np.ndarray]]:
    found: dict[str, list[np.ndarray]] = {name: [] for name in CLASSES}
    if not directory.is_dir():
        return found
    for name in CLASSES:
        folder = directory / name
        if not folder.is_dir():
            continue
        paths = [
            path
            for path in sorted(folder.iterdir())
            if path.suffix.lower() in _IMAGE_SUFFIXES and path.is_file()
        ]
        for path in paths[:limit]:
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is None:
                continue
            detection = detect_coin(image)
            if detection.found and min(image.shape[:2]) > size:
                try:
                    image = crop_coin(image, detection, size)
                except ValueError:
                    image = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
            else:
                image = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
            found[name].append(interior_edges(image))
    return found


class Classifier:
    def __init__(self, cfg: ClassifyConfig | None = None):
        self.cfg = cfg or ClassifyConfig()
        size = int(self.cfg.template_size)
        self.templates = _builtin_edges(size)
        self.model = _load_model(Path(self.cfg.model_path))
        self.references = _load_references(
            Path(self.cfg.references_dir),
            size,
            int(self.cfg.max_references_per_class),
        )

    def classify(self, crop: np.ndarray) -> Classification:
        cfg = self.cfg
        size = int(cfg.template_size)
        if crop.shape[0] != size or crop.shape[1] != size:
            crop = cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)
        metal, metal_confidence = estimate_metal(crop, cfg)
        step = max(5, int(cfg.rotation_step_deg))
        scores = {name: -1.0 for name in CLASSES}
        angles = {name: 0 for name in CLASSES}
        for angle in range(0, 360, step):
            rotated = crop if angle == 0 else rotate_image(crop, float(angle))
            edges = interior_edges(rotated)
            descriptor = gradient_descriptor(rotated) if self.model else None
            for name in CLASSES:
                score = chamfer_similarity(edges, self.templates[name])
                refs = self.references.get(name) or []
                if refs:
                    ref_mean = sum(chamfer_similarity(edges, ref) for ref in refs) / len(refs)
                    score = 0.5 * score + 0.5 * ref_mean
                if descriptor is not None and name in self.model:
                    cosine = float(np.dot(descriptor, self.model[name]))
                    score = 0.65 * score + 0.35 * max(0.0, cosine)
                if score > scores[name]:
                    scores[name] = score
                    angles[name] = angle
        ordered = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        guess, best_score = ordered[0]
        second_score = ordered[1][1]
        margin = best_score - second_score
        # On the built-in schematics a correct call leads by about 0.10 or more.
        # Real photographs usually lead by less, which lowers confidence on purpose
        # so the flag rules can ask for a person.
        confidence = max(0.0, min(1.0, margin / 0.12))
        if best_score < cfg.min_score:
            confidence = min(confidence, 0.2)
        called = confidence >= cfg.min_confidence and best_score >= cfg.min_score
        if not called:
            side, reverse_type = "unknown", None
        elif guess == "obverse":
            side, reverse_type = "obverse", None
        else:
            side, reverse_type = "reverse", guess
        return Classification(
            side=side,
            reverse_type=reverse_type,
            confidence=float(confidence),
            metal=metal,
            metal_confidence=float(metal_confidence),
            guess=guess,
            orientation_deg=float(angles[guess]),
            scores=scores,
        )


def align_to_class(crop: np.ndarray, class_name: str, step: int = 10) -> np.ndarray:
    """Rotate a crop so it lines up with the built-in schematic for ``class_name``."""
    size = crop.shape[0]
    template = _builtin_edges(size)[class_name]
    best_image = crop
    best_score = -1.0
    for angle in range(0, 360, max(5, step)):
        rotated = crop if angle == 0 else rotate_image(crop, float(angle))
        score = chamfer_similarity(interior_edges(rotated), template)
        if score > best_score:
            best_score = score
            best_image = rotated
    return best_image


def classify_coin(crop: np.ndarray, cfg: ClassifyConfig | None = None) -> Classification:
    return Classifier(cfg).classify(crop)
