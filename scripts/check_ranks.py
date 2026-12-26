"""Check first-step trainable branch fingerprints and the simulation log."""

import argparse
import json
from pathlib import Path


def check_sim(path):
    with (path / "train.rank0.log").open("rb") as f:
        for line in f:
            if any(
                token in line
                for token in (
                    b"PhysX error:",
                    b"buffer overflow",
                    b"CUDA out of memory",
                )
            ):
                raise ValueError(line.decode(errors="replace")[:260])


def check_ranks(path, world_size):
    check_sim(path)
    results = []
    base = None
    for rank in range(world_size):
        with (path / f"memory.rank{rank}.jsonl").open() as f:
            first = json.loads(next(f))
            if first["rank"] != rank or first["step"] != 1 or not first["sha256"]:
                raise ValueError(f"incomplete fingerprint for rank {rank}")
            if base is None:
                base = first["sha256"]
            if first["sha256"] != base:
                raise ValueError(f"first update differs on rank {rank}")
            last = first
            for line in f:
                if line.endswith("\n"):
                    last = json.loads(line)
            results.append({k: v for k, v in last.items() if k != "sha256"})
    return {
        "identical_ranks": world_size,
        "first_step_tensors": len(base),
        "memory": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--world-size", type=int, default=8)
    args = parser.parse_args()
    print(json.dumps(check_ranks(args.run, args.world_size), indent=2))
