from mehtar.av_sync import evaluate_av_sync


def test_av_sync_aligned() -> None:
    probe = {
        "video": {"start_time_sec": "0/1", "duration_sec": "10/1"},
        "audio": {"start_time_sec": "1/100", "duration_sec": "1001/100"},
    }
    res = evaluate_av_sync(probe, warn_offset_ms=40.0, fail_offset_ms=120.0)
    assert res["status"] == "OK"
    assert res["start_offset_ms"] == 10.0
    assert res["duration_delta_ms"] == 10.0
    assert res["lip_sync_assessment"] == "NOT_ASSESSED"


def test_av_sync_warning_and_large_offset() -> None:
    warn_probe = {
        "video": {"start_time_sec": "0/1", "duration_sec": "10/1"},
        "audio": {"start_time_sec": "60/1000", "duration_sec": "10/1"},
    }
    assert evaluate_av_sync(warn_probe)["status"] == "WARNING"

    fail_probe = {
        "video": {"start_time_sec": "0/1", "duration_sec": "10/1"},
        "audio": {"start_time_sec": "250/1000", "duration_sec": "10/1"},
    }
    assert evaluate_av_sync(fail_probe)["status"] == "WARNING_LARGE_OFFSET"


def test_av_sync_no_audio() -> None:
    res = evaluate_av_sync({"video": {"start_time_sec": "0/1", "duration_sec": "1/1"}, "audio": None})
    assert res["status"] == "NO_AUDIO"
    assert res["has_audio"] is False
    assert res["lip_sync_assessment"] == "NOT_ASSESSED"
