import json
import os
import time

from flowlib.dashboard import alerts, logs


def _status(folder, age_s=0.0, **status):
    path = folder / "train" / "stream-status.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(status))
    when = time.time() - age_s
    os.utime(path, (when, when))


def test_a_trainer_without_its_process_is_an_alert(tmp_path, monkeypatch):
    _status(tmp_path, 3600, stage="training")
    monkeypatch.setattr(logs, "trainer_pids", lambda _t: [])
    (alert,) = alerts.run_alerts(tmp_path)
    assert "no trainer process" in alert


def test_a_long_wait_is_an_alert(tmp_path):
    now = time.time()
    _status(tmp_path, stage="waiting for outbreaks 1-100", waiting_since=now)
    assert alerts.run_alerts(tmp_path, now + 60) == []
    (alert,) = alerts.run_alerts(tmp_path, now + 31 * 60)
    assert "waiting for outbreaks 1-100 for 31 min" in alert


def test_a_live_trainer_with_no_status_is_an_alert(tmp_path, monkeypatch):
    _status(tmp_path, 40 * 60, stage="training")
    monkeypatch.setattr(logs, "trainer_pids", lambda _t: [7])
    monkeypatch.setattr(logs, "child_count", lambda _p: 0)
    (alert,) = alerts.run_alerts(tmp_path)
    assert "no trainer status for 40 min" in alert


def test_an_idle_gpu_between_segments_is_an_alert(tmp_path, monkeypatch):
    # archie, 2026-12-04: n100 saved, n200 never scheduled for 2 h while
    # the jobs beside it held the memory it claimed.
    monkeypatch.setattr(logs, "trainer_pids", lambda _t: [])
    _status(tmp_path, 10 * 60, stage="stopped at n100")
    assert alerts.run_alerts(tmp_path) == []
    _status(tmp_path, 40 * 60, stage="stopped at n100")
    (alert,) = alerts.run_alerts(tmp_path)
    assert "GPU idle for 40 min since n100" in alert
    # A finished run leaves its GPU idle on purpose.
    _status(tmp_path, 40 * 60, stage="finished")
    assert alerts.run_alerts(tmp_path) == []


def test_skipped_steps_past_one_percent_are_an_alert(tmp_path):
    _status(tmp_path, stage="training", skipped_steps=3, skipped_share=0.004)
    assert alerts.run_alerts(tmp_path) == []
    _status(tmp_path, stage="training", skipped_steps=30, skipped_share=0.02)
    (alert,) = alerts.run_alerts(tmp_path)
    assert "30 fp16 steps skipped, 2.0%" in alert


def test_a_stopped_or_skipped_tick_is_an_alert(tmp_path):
    (tmp_path / "status").mkdir()
    for host, step in (("a", "stopped: incomplete markers"), ("b", "finetune")):
        (tmp_path / "status" / f"{host}.json").write_text(
            json.dumps({"step": step})
        )
    assert alerts.host_alerts(tmp_path) == [
        "a: tick stopped: incomplete markers"
    ]


def test_an_alert_is_posted_once_while_it_holds(tmp_path):
    box = tmp_path / "mail"
    cfg = {"NOTIFY": "1", "MAILBOX": str(box)}
    seen = tmp_path / "seen.txt"
    assert alerts.post_new(["x"], cfg, seen) == ["x"]
    assert alerts.post_new(["x"], cfg, seen) == []
    assert alerts.post_new([], cfg, seen) == []
    assert alerts.post_new(["x"], cfg, seen) == ["x"]
    assert box.read_text().count("alert: x") == 2
