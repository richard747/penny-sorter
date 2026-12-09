import csv
import time

from pennywatch.config import load_config
from pennywatch.camera import MockCamera
from pennywatch.pipeline import Pipeline
from pennywatch.store import Store
from pennywatch.synth import blank_frame, render_class, render_scene
from pennywatch.webapp import create_app
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def make_config(tmp_path):
    cfg = load_config(ROOT / "config.yaml")
    cfg.storage.dir = str(tmp_path / "data")
    cfg.camera.preview_interval_ms = 0
    cfg.detect.stability_frames = 3
    cfg.detect.absent_frames = 2
    cfg.pairing.window_seconds = 60
    return cfg


def wheat_scene():
    return render_scene(render_class("wheat"), radius=72, center=(160, 120), seed=1)


def shield_scene():
    return render_scene(render_class("shield"), radius=72, center=(160, 120), seed=2)


def obverse_scene(year, mint):
    return render_scene(render_class("obverse", year=year, mint=mint), radius=76, center=(160, 120), seed=year)


def test_preview_loop_captures_a_stable_wheat_once(tmp_path):
    cfg = make_config(tmp_path)
    frames = [blank_frame(seed=i) for i in range(2)]
    frames += [wheat_scene() for _ in range(4)]
    frames += [blank_frame(seed=20 + i) for i in range(3)]
    frames += [shield_scene() for _ in range(4)]
    frames += [blank_frame(seed=40 + i) for i in range(2)]
    store = Store(cfg.storage.dir)
    pipeline = Pipeline(cfg, MockCamera(frames=frames), store, async_processing=False)
    pipeline.run()
    records = store.list_records()
    assert len(records) == 2
    wheat, shield = records
    assert wheat["reverse_type"] == "wheat"
    assert wheat["flagged"] is True
    assert "wheat_cent" in [reason["code"] for reason in wheat["reasons"]]
    assert wheat["image"]
    assert (tmp_path / "data" / wheat["image"]).is_file()
    assert "review" in wheat["image"]
    assert shield["reverse_type"] == "shield"
    assert shield["flagged"] is False
    assert "passed" in (shield["image"] or "")
    with (tmp_path / "data" / "coins.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["reverse_type"] for row in rows] == ["wheat", "shield"]
    assert rows[0]["flagged"] == "True"
    assert rows[1]["flagged"] == "False"


def test_worker_queue_records_the_coin(tmp_path):
    cfg = make_config(tmp_path)
    frames = [wheat_scene() for _ in range(4)] + [blank_frame(seed=i) for i in range(2)]
    store = Store(cfg.storage.dir)
    pipeline = Pipeline(cfg, MockCamera(frames=frames), store, async_processing=True)
    pipeline.run()
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and not store.list_records():
        time.sleep(0.05)
    assert len(store.list_records()) == 1


def test_obverse_and_reverse_within_the_window_become_one_coin(tmp_path):
    cfg = make_config(tmp_path)
    store = Store(cfg.storage.dir)
    pipeline = Pipeline(cfg, MockCamera(frames=[blank_frame()]), store, async_processing=False)
    pipeline.process_still(wheat_scene())
    pipeline.process_still(obverse_scene(1931, "S"))
    records = store.list_records()
    assert len(records) == 1
    coin = records[0]
    assert coin["side"] == "both"
    assert coin["reverse_type"] == "wheat"
    assert coin["year"] == 1931
    assert coin["mint"] == "S"
    codes = [reason["code"] for reason in coin["reasons"]]
    assert "wheat_cent" in codes
    assert "key_date" in codes
    assert "pre_1982_copper" in codes
    assert "obverse" in coin["images"]
    assert "reverse" in coin["images"]


def test_review_ui_can_keep_a_flagged_coin(tmp_path):
    cfg = make_config(tmp_path)
    store = Store(cfg.storage.dir)
    pipeline = Pipeline(cfg, MockCamera(frames=[blank_frame()]), store, async_processing=False)
    pipeline.process_still(wheat_scene())
    coin_id = store.list_records()[0]["id"]
    app = create_app(store, pipeline=pipeline)
    client = app.test_client()
    review = client.get("/review")
    assert review.status_code == 200
    assert b"wheat cent" in review.data
    page = client.get(f"/coin/{coin_id}")
    assert page.status_code == 200
    assert b"Wheat" in page.data or b"wheat" in page.data
    updated = client.post(f"/coin/{coin_id}/status", data={"status": "keep"}, follow_redirects=True)
    assert updated.status_code == 200
    assert store.get(coin_id)["status"] == "keep"
    pending = client.get("/review")
    assert coin_id.encode() not in pending.data
    everything = client.get("/review?show=all")
    assert coin_id.encode() in everything.data
    assert client.get("/health").status_code == 200
    assert client.post(f"/coin/{coin_id}/status", data={"status": "nope"}).status_code == 400
    assert client.get("/coin/../../etc/passwd").status_code == 404
