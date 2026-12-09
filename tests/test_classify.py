import cv2
import numpy as np

from pennywatch.classify import classify_coin
from pennywatch.detect import crop_coin, detect_coin
from pennywatch.synth import COPPER_BGR, ZINC_BGR, STEEL_BGR, render_class, render_scene, rotate_image


def test_each_builtin_class_matches_itself():
    expected = {
        "obverse": ("obverse", None),
        "wheat": ("reverse", "wheat"),
        "memorial": ("reverse", "memorial"),
        "bicentennial": ("reverse", "bicentennial"),
        "shield": ("reverse", "shield"),
    }
    for name, (side, reverse_type) in expected.items():
        result = classify_coin(render_class(name))
        assert result.side == side
        assert result.reverse_type == reverse_type
        assert result.confidence >= 0.8


def test_rotation_still_picks_the_right_design():
    for name, reverse_type in (
        ("wheat", "wheat"),
        ("memorial", "memorial"),
        ("bicentennial", "bicentennial"),
        ("shield", "shield"),
    ):
        result = classify_coin(rotate_image(render_class(name), 25))
        assert result.reverse_type == reverse_type
        assert result.confidence >= 0.55


def test_color_does_not_change_the_design_call():
    result = classify_coin(render_class("shield", color=ZINC_BGR))
    assert result.reverse_type == "shield"
    assert result.metal == "zinc"


def test_steel_and_copper_colors():
    steel = classify_coin(render_class("obverse", color=STEEL_BGR))
    copper = classify_coin(render_class("wheat", color=COPPER_BGR))
    assert steel.metal == "steel"
    assert copper.metal == "copper"
    assert steel.side == "obverse"


def test_plain_disk_is_unknown():
    plain = np.zeros((128, 128, 3), np.uint8)
    cv2.circle(plain, (64, 64), int(128 * 0.46), COPPER_BGR, -1)
    result = classify_coin(plain)
    assert result.side == "unknown"
    assert result.confidence < 0.45


def test_scene_crop_classifies_wheat():
    scene = render_scene(render_class("wheat"), radius=72, center=(168, 118), seed=8)
    detection = detect_coin(scene)
    assert detection.found
    result = classify_coin(crop_coin(scene, detection))
    assert result.reverse_type == "wheat"
    assert result.confidence >= 0.7
