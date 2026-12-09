"""Train the optional gradient-histogram prototypes from the user's own photos.

Layout::

    dataset/obverse/*.jpg
    dataset/wheat/*.jpg
    dataset/memorial/*.jpg
    dataset/bicentennial/*.jpg
    dataset/shield/*.jpg

The output is a small ``.npz`` file, not a TensorFlow model, so it loads on a
Pi Zero 2 W without TensorFlow. Point ``classify.model_path`` at it. Photos
should be taken on the same rig you will run, one class per folder. A couple
of dozen pictures per class is a reasonable start; more is better. Worn and
tilted examples help.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from pennywatch.classify import align_to_class, gradient_descriptor
from pennywatch.config import ClassifyConfig
from pennywatch.detect import crop_coin, detect_coin
from pennywatch.synth import CLASSES

_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def _load_crop(path: Path, size: int) -> np.ndarray | None:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        return None
    detection = detect_coin(image)
    if detection.found and min(image.shape[:2]) > size:
        try:
            return crop_coin(image, detection, size)
        except ValueError:
            pass
    return cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)


def train_directory(dataset: Path, out_path: Path, cfg: ClassifyConfig | None = None) -> dict[str, int]:
    cfg = cfg or ClassifyConfig()
    dataset = Path(dataset)
    counts: dict[str, int] = {}
    prototypes: dict[str, np.ndarray] = {}
    for name in CLASSES:
        folder = dataset / name
        if not folder.is_dir():
            continue
        vectors = []
        for path in sorted(folder.iterdir()):
            if not path.is_file() or path.suffix.lower() not in _IMAGE_SUFFIXES:
                continue
            crop = _load_crop(path, int(cfg.template_size))
            if crop is None:
                continue
            aligned = align_to_class(crop, name, step=int(cfg.rotation_step_deg))
            vectors.append(gradient_descriptor(aligned))
        if not vectors:
            continue
        mean = np.mean(np.stack(vectors, axis=0), axis=0).astype(np.float32)
        mean /= float(np.linalg.norm(mean)) + 1e-6
        prototypes[name] = mean
        counts[name] = len(vectors)
    if not prototypes:
        raise FileNotFoundError(f"no class folders with images under {dataset}")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, classes=np.array(list(prototypes)), **prototypes)
    return counts
