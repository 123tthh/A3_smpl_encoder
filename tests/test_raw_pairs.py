import json

import joblib
import numpy as np
import pytest

from scripts.audit_raw_pairs import audit, classify, inventory


@pytest.mark.parametrize(
    ("left", "right", "expected"),
    [
        ([121], [51], "ok"),
        ([116], [49], "short"),
        ([121], [55], "duration_mismatch"),
        ([None], [51], "invalid"),
        ([], [51], "smpl_only"),
        ([121], [], "bvh_only"),
        ([121, 121], [51], "duplicate"),
    ],
)
def test_status(left, right, expected):
    assert (
        classify([{"frames": n} for n in left], [{"frames": n} for n in right])
        == expected
    )


def test_nested_assets_and_exceptions(tmp_path):
    raw = tmp_path / "raw"
    bvh = raw / "bvh" / "part_018"
    smpl = raw / "smpl" / "part_005"
    bvh.mkdir(parents=True)
    smpl.mkdir(parents=True)
    output = tmp_path / "results"
    for name in ["walk", "short", "invalid", "orphan"]:
        frames = 61 if name == "short" else 121
        (bvh / f"{name}.bvh").write_text(
            f"MOTION\nFrames: {frames}\nFrame Time: 0.008333\n"
        )
        if name == "orphan":
            continue
        n = 26 if name == "short" else 51
        data = {
            "pose_aa": np.ones((n, 72)),
            "transl": np.zeros((n, 3)),
            "smpl_joints": np.ones((n, 24, 3)),
            "fps": 50,
        }
        if name == "invalid":
            data["transl"][0, 1] = np.nan
        joblib.dump(data, smpl / f"{name}.pkl")
    joblib.dump(
        {
            key: {"fps": 50.0, "length": n, "duration": n / 50}
            for key, n in [("walk", 51), ("short", 26), ("invalid", 51)]
        },
        smpl / "metadata.pkl",
    )
    r = audit(raw, output, 2)
    assert r["smpl"]["files"] == 3
    assert r["metadata"]["examples"] == ["invalid"]
    assert not r["exact_bijection"]
    assert r["unique_pairs"] == 3
    assert r["statuses"] == {
        "ok": 1,
        "short": 1,
        "invalid": 1,
        "bvh_only": 1,
        "smpl_only": 0,
        "duplicate": 0,
        "duration_mismatch": 0,
    }
    assert json.loads((output / "eligible.jsonl").read_text()) == {"key": "walk"}
    manifest = tmp_path / "manifest"
    manifest.write_text('["missing.bvh",123]\n')
    with pytest.raises(ValueError, match="Missing 1"):
        inventory(raw / "bvh", ".bvh", manifest)
