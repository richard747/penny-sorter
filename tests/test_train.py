from pathlib import Path

import cv2

from pennywatch.classify import Classifier
from pennywatch.config import ClassifyConfig
from pennywatch.synth import CLASSES, render_class, render_scene
from pennywatch.train import train_directory


def test_prototypes_from_synthetic_photos_still_name_the_class(tmp_path: Path):
    dataset = tmp_path / "dataset"
    for name in CLASSES:
        folder = dataset / name
        folder.mkdir(parents=True)
        cv2.imwrite(str(folder / "a.png"), render_scene(render_class(name), seed=3, radius=70))
        cv2.imwrite(str(folder / "b.png"), render_scene(render_class(name), seed=4, radius=66, center=(170, 110)))
    model = tmp_path / "penny.npz"
    counts = train_directory(dataset, model, ClassifyConfig())
    assert counts.keys() == set(CLASSES)
    cfg = ClassifyConfig(model_path=str(model), references_dir=str(tmp_path / "missing"))
    result = Classifier(cfg).classify(render_class("wheat"))
    assert result.reverse_type == "wheat"
    assert result.confidence >= 0.5
