from pennywatch.config import DetectConfig
from pennywatch.detect import Detection, StabilityTracker, detect_coin
from pennywatch.synth import blank_frame, render_class, render_scene, square_frame


def test_empty_frame_has_no_coin():
    found = detect_coin(blank_frame())
    assert found.found is False


def test_square_is_not_a_coin():
    found = detect_coin(square_frame())
    assert found.found is False


def test_penny_sized_circle_is_found_near_the_center():
    scene = render_scene(render_class("memorial"), center=(150, 130), radius=70, seed=4)
    found = detect_coin(scene)
    assert found.found is True
    assert found.method == "contour"
    assert abs(found.cx - 150) < 8
    assert abs(found.cy - 130) < 8
    assert abs(found.r - 70) < 8
    assert found.circularity >= 0.8


def test_tiny_circle_is_ignored():
    scene = render_scene(render_class("wheat"), radius=16, seed=5)
    assert detect_coin(scene).found is False


def test_offcenter_coin_is_still_found():
    scene = render_scene(render_class("shield"), center=(90, 70), radius=48, seed=6)
    found = detect_coin(scene)
    assert found.found is True
    assert abs(found.cx - 90) < 8


def test_stability_fires_once_then_waits_for_removal():
    tracker = StabilityTracker(
        DetectConfig(stability_frames=3, absent_frames=2, stability_center_px=6, stability_radius_px=4)
    )
    coin = Detection(True, 100, 80, 40, 0.9, 0.9, "contour")
    assert tracker.update(coin) == "tracking"
    assert tracker.update(coin) == "tracking"
    assert tracker.update(coin) == "stable"
    assert tracker.update(coin) == "holding"
    assert tracker.update(Detection(False)) == "holding"
    assert tracker.update(Detection(False)) == "removed"
    assert tracker.update(coin) == "tracking"


def test_jitter_resets_the_stable_count():
    tracker = StabilityTracker(
        DetectConfig(stability_frames=3, stability_center_px=5, stability_radius_px=3)
    )
    first = Detection(True, 100, 80, 40, 0.9, 0.9, "contour")
    jumped = Detection(True, 130, 80, 40, 0.9, 0.9, "contour")
    assert tracker.update(first) == "tracking"
    assert tracker.update(first) == "tracking"
    assert tracker.update(jumped) == "tracking"
    assert tracker.holding is False
