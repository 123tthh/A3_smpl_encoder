from types import SimpleNamespace

import pytest

from a3_smpl.scene import scale_patch_limit


@pytest.mark.parametrize(
    "n,original,expected",
    [
        (64, 327680, 327680),
        (4096, 327680, 327680),
        (12288, 327680, 983040),
        (12288, 1048576, 1048576),
    ],
)
def test_physx_patch_limit(n, original, expected):
    physx = SimpleNamespace(gpu_max_rigid_patch_count=original)
    cfg = SimpleNamespace(
        scene=SimpleNamespace(num_envs=n), sim=SimpleNamespace(physx=physx)
    )
    assert scale_patch_limit(cfg) is cfg
    assert physx.gpu_max_rigid_patch_count == expected


def test_invalid_simulation_and_rank_mismatch(tmp_path):
    import json

    from scripts.check_ranks import check_ranks

    log = tmp_path / "train.rank0.log"
    log.write_text("PhysX error: Patch buffer overflow detected")
    with pytest.raises(ValueError, match="overflow"):
        check_ranks(tmp_path, 2)
    log.write_text("OK")
    for rank in (0, 1):
        record = {"rank": rank, "step": 1, "sha256": {"encoders.smpl": "ab"}}
        (tmp_path / f"memory.rank{rank}.jsonl").write_text(json.dumps(record) + "\n")
    assert check_ranks(tmp_path, 2)["identical_ranks"] == 2
    record["sha256"]["encoders.smpl"] = "cd"
    (tmp_path / "memory.rank1.jsonl").write_text(json.dumps(record) + "\n")
    with pytest.raises(ValueError, match="differs"):
        check_ranks(tmp_path, 2)
