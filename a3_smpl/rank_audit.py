"""Optional, passive GPU memory and replicated parameter checks for a fresh run."""

import json
import os

import torch


def fingerprint(actor):
    from .fingerprint import tensor_shas

    parts = ("encoders.g1.", "encoders.smpl.", "decoders.g1_dyn.", "decoders.g1_kin.")
    params = {
        k: v
        for k, v in actor.named_parameters()
        if k.startswith(parts) and v.requires_grad
    }
    if not all(any(k.startswith(prefix) for k in params) for prefix in parts):
        raise RuntimeError("missing trainable branch in rank audit")
    hashes = tensor_shas(params.values())
    return dict(zip(params, hashes, strict=True))


def record(directory, step, actor):
    if step not in (1, 20, 55, 90, 125, 249, 250, 251) and step % 1000:
        return
    rank = int(os.environ.get("RANK", "0"))
    device = next(actor.parameters()).device
    row = {
        "step": step,
        "rank": rank,
        "device": str(device),
        "allocated": torch.cuda.memory_allocated(device),
        "reserved": torch.cuda.memory_reserved(device),
        "peak_allocated": torch.cuda.max_memory_allocated(device),
        "peak_reserved": torch.cuda.max_memory_reserved(device),
    }
    if step == 1:
        row["sha256"] = fingerprint(actor)
    with (directory / f"memory.rank{rank}.jsonl").open("a") as f:
        print(json.dumps(row), file=f)
