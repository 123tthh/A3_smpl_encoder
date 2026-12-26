"""Audit the resumed run, including all rank fingerprints and bounded reloads."""

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np
import yaml
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def read(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s]


def check(run):
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    assert cfg["resume"] and not cfg["resume_in_place"] and not cfg["auto_load_latest"]
    assert cfg["checkpoint"].endswith("/source/step_003200.pt")
    assert (
        cfg["num_envs"] == 12288
        and cfg["algo"]["config"]["num_learning_iterations"] == 200000
    )
    lib = cfg["manager_env"]["commands"]["motion"]["motion_lib_cfg"]
    assert not lib["multi_thread"] and lib["squat_share"] == 0.05
    log = (run / "train.rank0.log").read_text(errors="replace")
    assert not any(
        w in log
        for w in [
            "CUDA out of memory",
            "ERROR_OUT_OF_HOST_MEMORY",
            "buffer overflow",
            "PhysX error:",
            "Traceback (most recent call last)",
        ]
    )
    assert log.count("envs=12288 rigid_patches=983040") == 8
    assert log.count("Restored adaptive sampling state: bins=892960") == 8
    assert log.count("Loaded checkpoint from step 3200") == 8
    assert log.count("Loading motions with 32 jobs") == 0
    assert read(run / "joint_updates.jsonl")[0]["verified"]
    hashes = []
    monitor = run / "monitor"
    active = []
    batches = []
    for rank in range(8):
        first = read(run / f"memory.rank{rank}.jsonl")[0]
        assert first["step"] == 3201 and first["rank"] == rank
        hashes.append(first["sha256"])
        events = read(monitor / f"loader.{rank}.jsonl")
        batches.append([r for r in events if r["event"] == "end"])
        active.extend(r for r in events if r["event"] in ("begin", "end"))
    assert len(hashes[0]) == 44 and all(h == hashes[0] for h in hashes)
    slots = set()
    peak = 0
    for r in sorted(active, key=lambda r: r["time"]):
        if r["event"] == "begin":
            assert r["slot"] not in slots
            slots.add(r["slot"])
            peak = max(peak, len(slots))
        else:
            slots.remove(r["slot"])
            assert r["squat"] == 24 and abs(r["share"] - 0.05) < 1e-5
    with (monitor / "resources.csv").open() as f:
        mem = list(csv.DictReader(f))
    rounds = []
    for batch in zip(*batches):
        start = min(x["time"] - x["duration"] for x in batch)
        end = max(x["time"] for x in batch)
        samples = [r for r in mem if start <= float(r["unix"]) <= end]
        rounds.append(
            {
                "seconds": round(end - start, 1),
                "host_min_gib": min(float(r["available_gib"]) for r in samples),
                "cgroup_min_gib": min(float(r["cgroup_free_gib"]) for r in samples),
                "failcnt": max(int(r["failcnt"]) for r in samples),
                "max_resident_gib_per_rank": max(r["rss_gib"] for r in batch),
            }
        )
    tb = EventAccumulator(
        str(run / "tensorboard"), size_guidance={"scalars": 0}
    ).Reload()
    metrics = {k: tb.Scalars(k) for k in tb.Tags()["scalars"]}
    last = min(v[-1].step for v in metrics.values())
    expected = list(range(3201, last + 1))
    for v in metrics.values():
        assert [x.step for x in v if x.step <= last] == expected
        assert all(np.isfinite(x.value) for x in v)
    keys = [
        "Objective/rewards",
        "Objective/length",
        "Train/fps",
        "Loss/value_avg",
        "Loss/aux_g1_smpl_latent_avg",
        "Loss/aux_reencoded_smpl_g1_latent_avg",
        "Rewards/deep_squat_height",
    ]
    return {
        "first": 3201,
        "last": last,
        "all_finite_tags": len(metrics),
        "identical_tensors_8ranks": len(hashes[0]),
        "max_concurrent_loads": peak,
        "complete_batches": rounds,
        "logged_step": int(re.findall(r"Learning iteration (\d+)", log)[-1]),
        "last20": {
            k: float(np.mean([x.value for x in metrics[k][-20:]])) for k in keys
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    print(json.dumps(check(p.parse_args().run), indent=2))
