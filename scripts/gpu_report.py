"""Summarize a live SONIC run from existing TensorBoard and nvidia-smi UTC samples.

These are operational metrics. They do not establish a controlled speedup.
"""

import argparse
import csv
import json
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean, median

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def gpu_stats(rows, devices):
    gpu = {}
    for i in range(devices):
        samples = [r for r in rows if r[1] == i]
        if not samples:
            raise ValueError(f"missing GPU {i} in measurement window")
        gpu[i] = {
            "samples": len(samples),
            "mean_mib": round(mean(r[3] for r in samples), 1),
            "max_mib": max(r[3] for r in samples),
            "mean_used_pct": round(mean(r[3] / r[2] * 100 for r in samples), 2),
            "gpu_busy_pct": round(mean(r[4] for r in samples), 2),
            "mem_busy_pct": round(mean(r[5] for r in samples), 2),
            "power_w": round(mean(r[6] for r in samples), 1),
        }
    return gpu


def report(root, devices, start, width, windows):
    tb = EventAccumulator(
        str(root / "tensorboard"), size_guidance={"scalars": 0}
    ).Reload()
    tags = ["Train/fps", "Train/collection_time", "Train/learn_time"]
    events = {tag: {e.step: e for e in tb.Scalars(tag)} for tag in tags}
    rows = []
    with (root / "gpu.csv").open() as f:
        for row in list(csv.reader(f, skipinitialspace=True))[1:]:
            if len(row) != 7:
                continue
            stamp = datetime.strptime(row[0], "%Y/%m/%d %H:%M:%S.%f").replace(
                tzinfo=UTC
            )
            rows.append((stamp.timestamp(), int(row[1]), *map(float, row[2:])))
    results = []
    for w in range(windows):
        a = start + w * width
        b = a + width
        lo, hi = (events["Train/fps"][i].wall_time for i in (a, b))
        if min(r[0] for r in rows) > lo + 3 or max(r[0] for r in rows) < hi - 3:
            raise ValueError("GPU samples do not cover these steps")
        g = gpu_stats([r for r in rows if lo < r[0] <= hi], devices)
        totals = {
            k: round(mean(r[k] for r in g.values()), 2)
            for k in (
                "mean_mib",
                "mean_used_pct",
                "gpu_busy_pct",
                "mem_busy_pct",
                "power_w",
            )
        }
        results.append(
            {
                "steps": [a + 1, b],
                "observed_utc": [
                    datetime.fromtimestamp(t, UTC).isoformat() for t in (lo, hi)
                ],
                "native_means": {
                    tag: round(mean(data[i].value for i in range(a + 1, b + 1)), 4)
                    for tag, data in events.items()
                },
                "per_gpu_mean": totals,
                "peak_mib": max(r["max_mib"] for r in g.values()),
                "gpu": g,
            }
        )
    return {
        "windows": results,
        "median_native_fps": median(w["native_means"]["Train/fps"] for w in results),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--devices", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--width", type=int, default=35)
    parser.add_argument("--windows", type=int, default=3)
    args = parser.parse_args()
    print(
        json.dumps(
            report(args.root, args.devices, args.warmup, args.width, args.windows),
            indent=2,
        )
    )
