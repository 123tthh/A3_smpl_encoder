"""Verify the saved policy from our own trusted SONIC run on CPU."""

import argparse
import json
import sys
from pathlib import Path

import torch
import yaml


def fingerprint(weights, step, destination):
    """Fingerprint a saved CPU policy off the training path. Never load it into the trainer."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from a3_smpl.fingerprint import tensor_shas

    tensors = {k: t for k, t in sorted(weights.items()) if torch.is_tensor(t)}
    digests = tensor_shas(tensors.values())
    entries = {
        k: {"shape": list(t.shape), "dtype": str(t.dtype), "sha256": digest}
        for (k, t), digest in zip(tensors.items(), digests, strict=True)
    }
    with destination.open("x") as f:
        json.dump({"global_step": step, "policy": entries}, f, indent=2)
    print(
        f"Policy fingerprints: {len(entries)} tensors in {destination}"
    )


def check(path, fingerprints=None):
    if __package__:
        from .check_ranks import check_sim
    else:
        from check_ranks import check_sim

    check_sim(path)
    cfg = yaml.safe_load((path / "config.yaml").read_text())
    if any(
        cfg.get(k)
        for k in ("checkpoint", "resume", "resume_in_place", "auto_load_latest")
    ):
        raise ValueError("not a scratch run")
    logs = [
        json.loads(line)
        for line in (path / "joint_updates.jsonl").read_text().splitlines()
    ]
    if not logs[-1]["verified"]:
        raise ValueError("no verified joint update")
    info = logs[-1]
    print("Joint update", info)
    ckpt = torch.load(
        path / "last.pt", map_location="cpu", weights_only=False, mmap=True
    )
    weights = ckpt["policy_state_dict"]
    shapes = {}
    for group, names in (
        ("encoders", ("g1", "smpl")),
        ("decoders", ("g1_dyn", "g1_kin")),
    ):
        for branch in names:
            prefix = f"actor_module.{group}.{branch}."
            matrices = [
                v for k, v in weights.items() if k.startswith(prefix) and v.ndim == 2
            ]
            if not matrices:
                raise ValueError(f"missing {branch}")
            shapes[branch] = (matrices[0].shape[1], matrices[-1].shape[0])
    for name, tensor in weights.items():
        if torch.is_tensor(tensor) and not torch.isfinite(tensor).all():
            raise ValueError(f"nonfinite policy tensor {name}")
    if fingerprints is not None:
        fingerprint(weights, ckpt["state"].global_step, fingerprints)
    print(
        json.dumps(
            {
                "global_step": ckpt["state"].global_step,
                "policy_finite": True,
                "first_in_last_out": shapes,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--fingerprints", type=Path)
    args = parser.parse_args()
    check(args.run, args.fingerprints)
