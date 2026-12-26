"""Read-only reconciliation of pilot, batches, source index and final files."""

import csv
import json
import sys
from collections import Counter
from pathlib import Path

from a3_smpl.rt_jobs import SHA, VERIFIED, WORK, digest
from a3_smpl.rt_quality import split_for
from a3_smpl.rt_run import collect_one, read, write


def inventory(out, merged=False):
    if digest(VERIFIED / "eligible.jsonl") != SHA:
        raise ValueError("eligible hash")
    target = {r["key"] for r in read(VERIFIED / "eligible.jsonl")}
    with (VERIFIED / "pairs.csv").open() as f:
        index = {r["id"]: r for r in csv.DictReader(f) if r["status"] == "ok"}
    if index.keys() != target or len(target) != 131384:
        raise ValueError("raw index")
    seen = {}
    stats = []
    counts = Counter()
    reasons = Counter()
    actors = {"train": set(), "val": set()}
    for i in range(66):
        name = f"{i:03}"
        job = WORK / "batches" / name
        ids = [r["key"] for r in read(WORK / "lists" / (name + ".jsonl"))]
        rows = collect_one(i, [index[k] for k in ids])
        dirs = [job / "csv", *sorted(job.glob("retry_*/csv"))]
        csv_ids = {f.stem for d in dirs for f in d.glob("*.csv")}
        if csv_ids - set(ids):
            raise ValueError(f"foreign CSV {job}")
        timing = [
            json.loads(
                (
                    d
                    / (
                        "timing_checked.json"
                        if (d / "timing_checked.json").exists()
                        else "timing.json"
                    )
                ).read_text()
            )
            for d in dirs
        ]
        peak = max(
            int(s.split(",")[-1])
            for d in dirs
            for s in (d / "memory.log").read_text().splitlines()
            if s.strip()
        )
        if not (job / "ACCEPTED.json").exists():
            raise ValueError(f"not accepted {job}")
        batch = Counter()
        for r in rows:
            k = r["key"]
            if k in seen:
                raise ValueError(f"duplicate {k}")
            seen[k] = r.get("split")
            if "error" in r:
                batch["failed"] += 1
                continue
            if k not in csv_ids or (r["actor"], r["split"]) != split_for(k):
                raise ValueError(k)
            raw = index[k]
            frames = int(raw["bvh_frames"])
            n = int(raw["smpl_frames"])
            expected = min(n, (frames - 1) * 50 // 120 + 1)
            if (
                r["source_frames"] != frames
                or r["frames"] != expected
                or r["trimmed_smpl"] != n - expected
            ):
                raise ValueError(f"timestamp mismatch {k}")
            actors[r["split"]].add(r["actor"])
            batch.update([r["split"]])
            batch["source_frames"] += frames
            batch["frames"] += expected
            batch["trimmed_smpl"] += r["trimmed_smpl"]
            batch["trimmed_clips"] += int(r["trimmed_smpl"] > 0)
            ultra = max(r["ultra_rad"], r["csv_ultra_rad"]) > 1e-5
            batch["clean_089"] += int(not r["flags"])
            batch["ultra_review"] += int(ultra)
            batch["clean_both"] += int(not r["flags"] and not ultra)
            batch["clamp_frames"] += r["clamp_frames"]
            batch["projected_clips"] += int(r["clamp_frames"] > 0)
            batch["vertical_clips"] += int(r["height_r"] is not None)
            batch["lag_pm1"] += int(abs(r.get("lag_frames", 999)) <= 1)
            batch["squat"] += int("squat" in k.lower())
            reasons.update(r["flags"])
        counts.update(batch)
        stats.append(
            dict(
                batch=name,
                candidates=len(ids),
                csv=len(csv_ids),
                failed=batch["failed"],
                retries=len(dirs) - 1,
                peak_device_mib=peak,
                devices=",".join(timing[0]["devices"]),
                seconds=sum(t["end"] - t["start"] for t in timing),
                **{k: v for k, v in batch.items() if k != "failed"},
            )
        )
    if seen.keys() != target or actors["train"] & actors["val"]:
        raise ValueError("coverage or leakage")
    mirrors = [k for k in target if k.endswith("_M") and k[:-2] in target]
    if any(seen[k] and seen[k[:-2]] and seen[k] != seen[k[:-2]] for k in mirrors):
        raise ValueError("mirror leakage")
    if merged:
        lib = WORK / "library"
        ready = json.loads((lib / "READY.json").read_text())
        if ready["manifest"] != digest(lib / "manifest.jsonl"):
            raise ValueError("final manifest hash")
        with (lib / "manifest.jsonl").open() as f:
            final = [(r["key"], r.get("split")) for r in map(json.loads, f)]
        if len(final) != len(seen) or dict(final) != seen:
            raise ValueError("merged manifest")
    out.mkdir(parents=True, exist_ok=True)
    with (out / "batches.csv").open("w", newline="") as f:
        w = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for s in stats for k in s))
        )
        w.writeheader()
        w.writerows(stats)
    record = dict(
        sha256=SHA,
        eligible=len(target),
        batches=len(stats),
        mirrored_pairs=len(mirrors),
        actors={s: len(v) for s, v in actors.items()},
        merged_verified=merged,
        unique_csv=sum(s["csv"] for s in stats),
        retries=sum(s["retries"] for s in stats),
        reasons=reasons,
        counts=counts,
        peak_device_mib=max(s["peak_device_mib"] for s in stats),
    )
    write(out / "inventory.json", record)
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    inventory(Path(sys.argv[1]), "--merged" in sys.argv)
