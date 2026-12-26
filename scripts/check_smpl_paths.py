"""Audit a trusted lazy SONIC SMPL index against its original flat directory."""

import argparse
import json
import sys
from pathlib import Path

import joblib
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from a3_smpl.fingerprint import tensor_shas


def check(lib, index):
    train = lib.resolve() / "train"
    by_key = joblib.load(index)
    frames = {}
    with (train / "semantic_manifest.jsonl").open() as f:
        for line in f:
            for item in json.loads(line)["variants"]:
                frames[item["output_key"]] = item["frames"]
    if not frames or frames.keys() != by_key.keys():
        raise ValueError("mismatched robot and SMPL indices")
    for k, entry in by_key.items():
        if entry != {"seq": k, "path": str(train / "smpl" / (k + ".pkl"))}:
            raise ValueError(f"bad lazy entry {k}")
    keys = sorted(frames)
    squat = [k for k in keys if "squat" in k.lower()]
    samples = sorted(set(squat + keys[:: max(1, len(keys) // 32)] + [keys[-1]]))
    fields = ("pose_aa", "transl", "smpl_joints")
    count = 0
    for k in samples:
        direct = joblib.load(train / "smpl" / (k + ".pkl"))
        indexed = joblib.load(by_key[k]["path"])
        if direct["fps"] != 50 or indexed["fps"] != 50:
            raise ValueError(f"unexpected frame rate for {k}")
        tensors = [torch.as_tensor(r[n]) for r in (direct, indexed) for n in fields]
        if any(len(t) != frames[k] or not torch.isfinite(t).all() for t in tensors):
            raise ValueError(f"invalid frames for {k}")
        digests = tensor_shas(tensors)
        for i in range(len(fields)):
            a, b = tensors[i], tensors[len(fields) + i]
            if (a.dtype, a.shape, digests[i]) != (
                b.dtype,
                b.shape,
                digests[len(fields) + i],
            ):
                raise ValueError(f"tensor mismatch {k}/{fields[i]}")
            count += 1
    print(
        json.dumps(
            {
                "paths": len(by_key),
                "sampled": len(samples),
                "squat": len(squat),
                "identical_tensors": count,
                "fps": 50,
            }
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("index", type=Path)
    opts = parser.parse_args()
    check(opts.library, opts.index)
