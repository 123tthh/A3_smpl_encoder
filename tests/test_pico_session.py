"""Exercise the deployment boundary without a headset or local motion recordings."""

import json
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from a3_smpl import pico_session
from a3_smpl.pico import SHARE, SONIC
from scripts.check_public import findings


def test_single_receiver_and_passive_status(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    assert pico_session.status()["state"] == "STOPPED"
    with pico_session.receiver():
        assert pico_session.status()["state"] == "STARTING"
        pico_session.publish("LIVE", 101, 48, 0)
        assert pico_session.status() == {
            "state": "LIVE",
            "body": 101,
            "frames": 48,
            "errors": 0,
        }
        with (
            pytest.raises(SystemExit, match="already running"),
            pico_session.receiver(),
        ):
            pytest.fail("Second receiver acquired lock")
        tick = pico_session.time.monotonic()
        monkeypatch.setattr(pico_session.time, "monotonic", lambda: tick + 10)
        assert pico_session.status()["state"] == "STALE"
    assert pico_session.status()["state"] == "STOPPED"
    assert not (pico_session.cache() / "status.json").exists()


def test_public_checks_and_native_output(capfd):
    address = ".".join(map(str, [192, 0, 2, 17]))
    assert findings("src=" + address) == {"IP address"}
    v6_parts = ["2001", "db8", "", "a"]
    assert findings(":".join(v6_parts)) == {"IP address"}
    assert not findings("x[::2] y[1::2] and example.invalid")
    with pico_session.quiet_native_sdk():
        os.write(1, address.encode())
        os.write(2, b"native device details")
        print("safe counter")
    print("restored")
    out, err = capfd.readouterr()
    assert out == "safe counter\nrestored\n" and err == ""


def test_synthetic_live_to_metrics(tmp_path, monkeypatch, capfd):
    if (
        not (SONIC / "gear_sonic/data").is_dir()
        or not (SHARE / "models/model_step_032000_smpl.onnx").is_file()
    ):
        pytest.skip(
            "Install the A3 assets and ONNX policy to run the live integration test"
        )
    # Synthetic Y-up headset pose. Each joint has the same global orientation,
    # so relative rotations are identity. Supply valid hip spacing and head height.
    from scipy.spatial.transform import Rotation as R

    from a3_smpl import pico_demo, pico_metrics
    from a3_smpl.pico_live import PERIOD_NS

    rotation = (
        R.from_euler("x", -np.pi / 2)
        * R.from_quat([0.5] * 4)
        * R.from_euler("y", np.pi)
    )
    pose = np.tile(np.r_[np.zeros(3), rotation.as_quat()], (24, 1))
    pose[1, 0], pose[2, 0], pose[15, 1] = 0.1, -0.1, 1.65
    stamp = 0

    def available():
        nonlocal stamp
        stamp += PERIOD_NS
        return True

    sdk = SimpleNamespace(
        init=lambda: os.write(1, b"private device details"),
        close=lambda: None,
        get_B_button=lambda: False,
        is_body_data_available=available,
        get_body_timestamp_ns=lambda: stamp,
        get_body_joints_pose=lambda: pose,
    )
    monkeypatch.setitem(sys.modules, "xrobotoolkit_sdk", sdk)
    monkeypatch.setenv("HOME", str(tmp_path))
    record, summary = tmp_path / "sample.npz", tmp_path / "summary.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "pico_demo",
            "--live",
            "--headless",
            "--frames",
            "25",
            "--timeout",
            "10",
            "--record",
            str(record),
            "--summary",
            str(summary),
        ],
    )
    pico_demo.main()
    assert "private device details" not in capfd.readouterr().out
    result = json.loads(summary.read_text())
    assert result["frames"] == 25 and result["live_errors"] == 0
    assert result["source"] == "XRoboToolkit"
    with np.load(record, allow_pickle=False) as z:
        assert z["xr_pose"].shape[1:] == (24, 7)
        assert z["action"].shape == (25, 29)
        arrays = dict(z)
    # Verify that resets split the analysis and constant references have no r.
    arrays["segment"][10:] = 1
    np.savez(record, **arrays)
    reports = list(map(pico_metrics.summarize, pico_metrics.pairs(record)))
    assert [r["frames"] for r in reports] == [10, 15]
    assert reports[0]["pelvis_yaw_deg"]["r"] is None
    assert pico_session.status()["state"] == "STOPPED"
