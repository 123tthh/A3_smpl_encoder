"""Offline, CPU-only token diversity diagnostic for the A3 089 scratch run.
Use trusted local checkpoints only. The robot pelvis is assumed at its reference rotation.
This is a sensitivity test, not a rollout or a success-rate evaluation.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import joblib
import numpy as np
import torch
from gear_sonic.data_process.convert_soma_csv_to_motion_lib import A3_29D_SPEC
from scipy.spatial.transform import Rotation
from torch.nn import functional as F
from vector_quantize_pytorch import FSQ

SPEC = A3_29D_SPEC
JOINTS = [SPEC["joint_names"][i] for i in SPEC["dof_output_indices"]]
WRISTS = [
    JOINTS.index(f"{side}_wrist_{axis}_joint")
    for axis in ("roll", "pitch", "yaw")
    for side in ("left", "right")
]


def sample(p):
    h = joblib.load(p)
    r = joblib.load(p.parent.parent / "robot" / p.name)[p.stem]
    n = len(h["pose_aa"])
    if n < 10 or n != len(r["dof"]) or r["fps"] != 50 or h["fps"] != 50:
        raise ValueError(p.name)
    starts = np.linspace(0, n - 10, 5, dtype=int)
    t = starts[:, None] + np.arange(10)
    # commands.py: smpl_root_ytoz_up, remove_smpl_base_rot, robot-relative first 2 columns
    root = (
        (
            Rotation.from_euler("x", np.pi / 2)
            * Rotation.from_rotvec(h["pose_aa"][t, :3].reshape(-1, 3))
            * Rotation.from_quat([0.5] * 4).inv()
        )
        .as_matrix()
        .reshape(5, 10, 3, 3)
    )
    local = (h["smpl_joints"][t] @ root).reshape(5, 10, 72)
    pelvis = Rotation.from_quat(r["root_rot"][starts]).inv().as_matrix()
    diff = (pelvis[:, None] @ root)[..., :2].reshape(5, 10, 6)
    wrist = r["dof"][t][..., WRISTS]
    return np.concatenate([local, diff, wrist], axis=-1).astype("float32")


@torch.inference_mode()
def run(ckpt, val):
    state = torch.load(ckpt, map_location="cpu", weights_only=False, mmap=True)
    weights = state["policy_state_dict"]
    for name in ["policy_state_dict", "value_state_dict"]:
        for key, tensor in state[name].items():
            if torch.is_tensor(tensor) and not torch.isfinite(tensor).all():
                raise ValueError(f"nonfinite tensor in {name}.{key}")
    prefix = "actor_module.encoders.smpl.module."
    layers = sorted(
        int(k.split(".")[-2])
        for k in weights
        if k.startswith(prefix) and k.endswith(".weight")
    )
    if layers != [0, 2, 4, 6, 8]:
        raise ValueError(f"Unexpected SMPL MLP layers {layers}")
    quantizer = FSQ(levels=[32] * 32, return_indices=False).eval()
    files = sorted((val / "smpl").glob("*.pkl"))
    with ThreadPoolExecutor(8) as pool:
        inputs = torch.from_numpy(np.concatenate(list(pool.map(sample, files))))

    def encode(x):
        out = x.flatten(1)
        for i in layers:
            base = f"{prefix}{i}"
            out = F.linear(out, weights[base + ".weight"], weights[base + ".bias"])
            if i != layers[-1]:
                out = F.silu(out)
        assert torch.isfinite(out).all()
        codes = quantizer(out.reshape(-1, 2, 32))[0].flatten(1)
        return codes, out

    z, raw = encode(inputs)
    perm = torch.roll(inputs, shifts=5, dims=0)

    def changed(a, b):
        return float((a != b).any(1).float().mean())

    _, freq = torch.unique(z, dim=0, return_counts=True)
    return {
        "step": int(state["state"].global_step),
        "policy_and_value_finite": True,
        "clips": len(files),
        "windows": len(z),
        "features": inputs.shape[-1],
        "distinct_codes": len(freq),
        "most_common_windows": int(freq.max()),
        "zero_codes": int((z == 0).all(1).sum()),
        "varying_dimensions": int((z.std(0) > 0).sum()),
        "avg_raw_std": float(raw.std(0).mean()),
        "avg_token_std": float(z.std(0).mean()),
        "adjacent_clip_changed": changed(z, z.roll(5, 0)),
        "joint_only_swap_changed": changed(
            z, encode(torch.cat((perm[:, :, :72], inputs[:, :, 72:]), -1))[0]
        ),
        "wrist_only_swap_changed": changed(
            z, encode(torch.cat((inputs[:, :, :78], perm[:, :, 78:]), -1))[0]
        ),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("val", type=Path)
    args = ap.parse_args()
    print(json.dumps(run(args.checkpoint, args.val), indent=2))
