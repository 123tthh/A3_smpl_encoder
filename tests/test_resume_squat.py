from types import SimpleNamespace as NS

import pytest
import torch

from a3_smpl.resume_squat import apply_strata, mix, squat_tracking, stratify


def test_squat_adaptive_probabilities():
    p = torch.tensor([0.01, 0.03, 0.32, 0.64])
    mask = torch.tensor([1, 1, 0, 0]).bool()
    q = mix(p, mask, 0.05)
    assert q[mask].sum().item() == pytest.approx(0.05)
    assert q.sum().item() == pytest.approx(1.0)
    assert q[1] / q[0] == pytest.approx(3.0)
    assert q[3] / q[2] == pytest.approx(2.0)
    lib = NS(
        _motion_data_keys=["squat_" + str(i) for i in range(24)] + ["walk"] * 113828,
        _sampling_prob=torch.ones(113852),
        _device="cpu",
        m_cfg=NS(squat_share=0.05),
    )
    ids = stratify(lib, 1024)
    assert len(ids) == 1024 and sorted(ids[ids < 24].tolist()) == list(range(24))
    lib.adp_samp_bin_motion_ids = torch.arange(113852).repeat_interleave(2)
    lib.adp_samp_active_motion_bins = (
        ids.repeat_interleave(2) * 2 + torch.arange(2048) % 2
    )
    lib.adp_sampling_active_prob = torch.rand(2048)
    apply_strata(lib)
    assert lib.adp_sampling_active_prob[lib.squat_bins].sum().item() == pytest.approx(
        0.05
    )
    lib._motion_data_keys[0] = "squat__A359"
    del lib.squat_dataset
    with pytest.raises(ValueError, match="split"):
        stratify(lib, 1024)


def test_deep_tracking_height_and_tile_origin():
    refs = torch.zeros(6, 3)
    refs[:, 2] = torch.tensor([0.8, 0.5, 0.66, 0.45, 0.90, 0.625])
    pred = refs.clone()
    pred[2, 2] -= 0.16
    origins = torch.zeros_like(refs)
    origins[[2, 4], 2] = torch.tensor([0.16, 0.40])
    cmd = NS(
        anchor_pos_w=refs,
        robot_anchor_pos_w=pred,
        motion_ids=torch.arange(6),
        motion_lib=NS(squat_pool=torch.tensor([1, 1, 1, 0, 1, 1], dtype=torch.bool)),
    )
    env = NS(command_manager=NS(get_term=lambda _: cmd), scene=NS(env_origins=origins))
    reward = squat_tracking(env, "motion", 0.16, 0.75, 0.5)
    torch.testing.assert_close(
        reward, torch.tensor([0.0, 1.0, 0.36787944, 0.0, 1.0, 0.5])
    )
