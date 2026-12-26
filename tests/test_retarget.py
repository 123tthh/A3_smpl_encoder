import json

import joblib
import numpy as np
import pytest
from gear_sonic.data_process.convert_soma_csv_to_motion_lib import A3_29D_SPEC

from a3_smpl import rt_jobs, rt_quality, rt_run


def test_plan(tmp_path, monkeypatch):
    if not (rt_jobs.VERIFIED / "eligible.jsonl").is_file():
        pytest.skip("candidate index unavailable")
    monkeypatch.setattr(rt_jobs, "WORK", tmp_path)
    batches = rt_jobs.initialize()
    assert [len(batches[i]) for i in [0, 1, -1]] == [64, 2048, 248]
    ids = [r["id"] for b in batches for r in b]
    assert len(set(ids)) == len(ids) == 131384
    squat = [r["id"] for r in batches[0] if "squat" in r["id"].lower()]
    assert (
        len(squat) == 32
        and sum(rt_quality.split_for(k)[1] == "val" for k in squat) == 8
    )
    for key in ("squat_001__A359", "jog__A492", "walk__A359", "other__A492"):
        assert rt_quality.split_for(key) == rt_quality.split_for(key + "_M")
        assert rt_quality.split_for(key)[1] == "val"


def test_ground_projection():
    root = np.zeros((51, 3), dtype=np.float32)
    root[:, 2] = 0.99
    robot = dict(
        root_trans_offset=root,
        root_rot=np.tile([0, 0, 0, 1], (51, 1)),
        dof=np.zeros((51, 29)),
    )
    p, ground, speed = rt_quality.fk(robot)
    assert p["left_ankle_roll_Link"][0, 1] > p["right_ankle_roll_Link"][0, 1]
    assert ground.min() < 0 and speed.max() < 1e-5
    rt_quality.ground_reference(robot)
    assert abs(rt_quality.fk(robot)[1].min()) < 1e-6
    robot["root_trans_offset"][:, 2] += 1
    assert rt_quality.ground_reference(robot)["raw_penetration_m"] == 0


def test_retry_resume(tmp_path, monkeypatch):
    for module in [rt_jobs, rt_quality]:
        monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setattr(rt_run, "WORK", tmp_path)
    (tmp_path / "lists").mkdir()
    raw = tmp_path / "data/raw"
    raw.mkdir(parents=True)
    keys = ["walk__A359", "walk__A361"]
    (tmp_path / "lists/001.jsonl").write_text(
        "".join(json.dumps({"key": k}) + "\n" for k in keys)
    )
    rows = []
    for k in keys:
        rows.append(
            dict(
                id=k,
                bvh_paths=k + ".bvh",
                smpl_paths=k + ".pkl",
                bvh_frames="121",
                smpl_frames="51",
            )
        )
        (raw / (k + ".bvh")).write_text("Frames: 121\nFrame Time: 0.008333\n")
        joblib.dump(
            dict(
                pose_aa=np.zeros((51, 72)),
                smpl_joints=np.ones((51, 24, 3)),
                transl=np.zeros((51, 3)),
                fps=50,
            ),
            raw / (k + ".pkl"),
        )
    calls = []

    def mock(rows, out, devices, size, pilot):
        calls.append([r["id"] for r in rows])
        out.mkdir(parents=True)
        header = (
            ["Frame"]
            + [
                "root_" + field + axis
                for field in ["translate", "rotate"]
                for axis in "XYZ"
            ]
            + A3_29D_SPEC["joint_names"]
        )
        for r in rows:
            n = 120 if r["id"] == keys[0] and len(calls) == 1 else 121
            (out / (r["id"] + ".csv")).write_text(
                ",".join(header)
                + "\n"
                + "".join(str(i) + ",0" * 37 + "\n" for i in range(n))
            )
            (out / (r["id"] + ".json")).write_text('{"clamp_rad":0}')

    monkeypatch.setattr(rt_run, "solve", mock)
    args = (1, rows, ["4", "5", "6", "7"], 16, 1, 2)
    data = rt_run.package_batch(*args)
    assert calls == [keys, keys[:1]]
    assert rt_run.package_batch(*args) == data
    assert len(calls) == 2
    assert rt_run.summary(data)["failed"] == 0
    assert rt_run.collect_one(1, rows)[0]["split"] == "val"
    lib = tmp_path / "batches/001/lib"

    (lib / "train/robot" / (keys[1] + ".pkl")).unlink()
    assert rt_run.package_batch(*args) == data
    assert len(calls) == 2
    assert (lib / "train/robot" / (keys[1] + ".pkl")).is_file()
    final_rows = rt_run.collect_one(1, rows)
    rt_run.publish(final_rows, 2)
    assert (tmp_path / "library/val/robot/walk__A359.pkl").is_file()
    assert (tmp_path / "library/train/robot/walk__A361.pkl").is_symlink()
    assert json.loads((tmp_path / "library/READY.json").read_text())["packed"] == 2
    with pytest.raises(RuntimeError):
        rt_run.publish(final_rows, 1)
    (lib / "manifest.jsonl").write_text("")
    with pytest.raises(ValueError):
        rt_run.collect_one(1, rows)
