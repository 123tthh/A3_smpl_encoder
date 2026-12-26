"""Read-only checks on a packed SONIC library. Run on trusted data."""
import argparse
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import joblib
import numpy as np


def audit(folder, workers=8):
    records = [json.loads(s) for s in (folder / "manifest.jsonl").read_text().splitlines()]
    for split in ("train", "val"):
        ids = {r["key"] for r in records if r.get("split") == split}
        for branch in ("smpl", "robot"):
            if {p.stem for p in (folder / split / branch).glob("*.pkl")} != ids:
                raise ValueError(f"unexpected keys in {split}/{branch}")
    actors = {s: {r["actor"] for r in records if r.get("split") == s} for s in ("train", "val")}
    if actors["train"] & actors["val"]:
        raise ValueError("actor leakage")

    def compare(row):
        directory, key = folder / row["split"], row["key"]
        human = joblib.load(directory / "smpl" / (key + ".pkl"))
        robot = joblib.load(directory / "robot" / (key + ".pkl"))[key]
        n = row["frames"]
        if not (human["fps"] == robot["fps"] == 50 and
                human["smpl_joints"].shape == (n, 24, 3) and robot["dof"].shape == (n, 29)):
            raise ValueError(f"shape/timebase mismatch {key}")
        # NVIDIA's transl is Y-up. AgiBot root_trans_offset is Z-up.
        h = human["transl"][:, 1]
        z = robot["root_trans_offset"][:, 2]
        if not np.isfinite(h).all() or not np.isfinite(z).all():
            raise ValueError(f"nonfinite root height in {key}")
        if np.ptp(h) < 0.15 or np.ptp(z) < 0.05:
            return None
        return (float(np.corrcoef(h, z)[0, 1]), key)

    report = {}
    with ThreadPoolExecutor(workers) as pool:
        for split in ("train", "val"):
            rows = [r for r in records if r.get("split") == split]
            checked = list(pool.map(compare, rows))
            motion = sorted(v for v in checked if v is not None)
            report[split] = dict(clips=len(rows), actors=len(actors[split]),
                                 hours=sum(r["frames"] for r in rows)/50/3600,
                                 clips_with_vertical_motion=len(motion),
                                 median_height_correlation=float(np.median([v[0] for v in motion]))
                                 if motion else None, inspect_lowest=motion[:5])
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    print(json.dumps(audit(args.library, args.workers), indent=2))
