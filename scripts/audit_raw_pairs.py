"""Audit trusted BONES-SEED BVH and SMPL files without loading Isaac or starting RL."""

import argparse
import csv
import json
import multiprocessing
import re
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import joblib
import numpy as np


def inspect_motion(path):
    if path.suffix == ".bvh":
        with path.open("rb") as stream:
            header = stream.read(65536)
        match = re.search(
            rb"MOTION\s+Frames:\s*(\d+)\s+Frame Time:\s*([0-9.eE+-]+)", header
        )
        if not match or int(match[1]) < 1 or abs(float(match[2]) - 1 / 120) > 1e-6:
            raise ValueError("unexpected BVH frame count or timebase")
        return int(match[1])

    human = joblib.load(path)
    n = len(human["pose_aa"])
    if float(human["fps"]) != 50 or n < 1:
        raise ValueError("unexpected SMPL timebase or empty motion")
    for field, shape in {
        "pose_aa": (n, 72),
        "smpl_joints": (n, 24, 3),
        "transl": (n, 3),
    }.items():
        arr = np.asarray(human[field])
        if arr.shape != shape or not np.isfinite(arr).all():
            raise ValueError("invalid " + field)
    if not np.any(human["smpl_joints"]):
        raise ValueError("empty skeleton")
    return n


def inspect_file(job):
    path, expected = job
    try:
        size = path.stat().st_size
        if size <= 0 or (expected is not None and size != expected):
            raise ValueError(f"size {size}, expected {expected}")
        return inspect_motion(path), size, ""
    except Exception as exc:  # noqa: BLE001 - log individual malformed assets and finish the audit
        return None, None, f"{type(exc).__name__}: {exc}"


def classify(bvh, smpl):
    if len(bvh) > 1 or len(smpl) > 1:
        return "duplicate"
    if not smpl:
        return "bvh_only"
    if not bvh:
        return "smpl_only"
    a, b = bvh[0]["frames"], smpl[0]["frames"]
    if not a or not b:
        return "invalid"
    x, y = (a - 1) / 120, (b - 1) / 50
    if abs(x - y) > 0.055:
        return "duration_mismatch"
    if min(x, y) < 1:
        return "short"
    return "ok"


def inventory(root, suffix, members):
    import os

    def walk(directory):
        if directory.is_file():
            return [directory.name]
        return [
            str((Path(folder) / name).relative_to(root))
            for folder, _, files in os.walk(directory, onerror=raise_io_error)
            for name in files
        ]

    with ThreadPoolExecutor(32) as pool:
        actual = {name for group in pool.map(walk, root.iterdir()) for name in group}
    if members:
        expected = {}
        with members.open() as stream:
            for line in stream:
                rel, size = json.loads(line)
                if rel in expected:
                    raise ValueError(f"Duplicate output path {rel}")
                expected[rel] = size
        if actual != expected.keys():
            raise ValueError(
                f"Missing {len(expected.keys() - actual)}, unexpected {len(actual - expected.keys())} members in {root}"
            )
    else:
        expected = dict.fromkeys(sorted(actual))
    jobs = []
    extra = Counter()
    for rel, size in expected.items():
        path = root / rel
        if path.suffix == suffix and not path.name.startswith("."):
            jobs.append((path, size))
        else:
            extra[path.suffix] += 1
    if not jobs:
        raise ValueError(f"No {suffix} in {root}")
    return jobs, extra


def raise_io_error(error):
    raise error


def audit(root, output, workers, members=None):
    output.mkdir(exist_ok=False, parents=True)
    report = {}
    metadata = None
    index = {}
    for kind, suffix in [("smpl", ".pkl"), ("bvh", ".bvh")]:
        jobs, extra = inventory(
            root / kind, suffix, members / f"{kind}.members.jsonl" if members else None
        )
        if kind == "smpl":
            for path, size in jobs:
                if path.name == "metadata.pkl":
                    if metadata is not None or (
                        size is not None and path.stat().st_size != size
                    ):
                        raise ValueError("Duplicate or truncated SMPL metadata")
                    metadata = joblib.load(path)
            jobs = [item for item in jobs if item[0].name != "metadata.pkl"]
        files = index[kind] = defaultdict(list)
        errors = total_bytes = 0
        with (
            ProcessPoolExecutor(
                max_workers=workers,
                mp_context=multiprocessing.get_context("spawn"),
            ) as pool,
            (output / f"{kind}.jsonl").open("w") as f,
        ):
            for i, ((path, _), (frames, size, error)) in enumerate(
                zip(jobs, pool.map(inspect_file, jobs, chunksize=16)), 1
            ):
                row = {
                    "path": str(path.relative_to(root)),
                    "frames": frames,
                    "size": size,
                    "error": error,
                }
                files[path.stem].append(row)
                total_bytes += size or 0
                errors += bool(error)
                print(json.dumps(row), file=f)
                if i % 25000 == 0:
                    print(kind, i, len(jobs), flush=True)
        report[kind] = {
            "files": len(jobs),
            "unique_ids": len(files),
            "duplicate_ids": sum(len(x) > 1 for x in files.values()),
            "invalid": errors,
            "bytes_checked": total_bytes,
            "other_extensions": dict(extra),
        }
        print(kind, report[kind], flush=True)

    return summarize(index, report, output, members, metadata)


def summarize(index, report, output, members, metadata):
    bvh, smpl = index["bvh"], index["smpl"]
    if metadata is not None:
        issues = []
        for key in sorted(metadata.keys() | smpl.keys()):
            rows = smpl.get(key, [])
            info = metadata.get(key, {})
            if (
                len(rows) != 1
                or not rows[0]["frames"]
                or info.get("length") != rows[0]["frames"]
                or info.get("fps") != 50
                or abs(info.get("duration", -1) - rows[0]["frames"] / 50) > 1e-5
            ):
                issues.append(key)
        report["metadata"] = {
            "entries": len(metadata),
            "mismatches": len(issues),
            "examples": issues[:10],
        }

    counts = Counter()
    matched = 0
    max_diff = 0
    hours = 0
    with (
        (output / "pairs.csv").open("w") as all_rows,
        (output / "exceptions.csv").open("w") as problems,
        (output / "eligible.jsonl").open("w") as valid,
    ):
        writers = [csv.writer(f) for f in (all_rows, problems)]
        for writer in writers:
            writer.writerow(
                [
                    "id",
                    "status",
                    "bvh_frames",
                    "smpl_frames",
                    "abs_end_difference_ms",
                    "bvh_paths",
                    "smpl_paths",
                    "error",
                ]
            )
        for key in sorted(bvh.keys() | smpl.keys()):
            a, b = bvh.get(key, []), smpl.get(key, [])
            status = classify(a, b)
            counts[status] += 1
            matched += len(a) == len(b) == 1
            x = a[0]["frames"] if len(a) == 1 else None
            y = b[0]["frames"] if len(b) == 1 else None
            diff = None
            if x and y:
                diff = abs((x - 1) / 120 - (y - 1) / 50) * 1000
                max_diff = max(max_diff, diff)
            row = [
                key,
                status,
                x,
                y,
                round(diff, 4) if diff is not None else None,
                "|".join(i["path"] for i in a),
                "|".join(i["path"] for i in b),
                "|".join(i["error"] for i in a + b if i["error"]),
            ]
            writers[0].writerow(row)
            if status == "ok":
                print(json.dumps({"key": key}), file=valid)
                hours += min((x - 1) / 120, (y - 1) / 50) / 3600
            else:
                writers[1].writerow(row)
    report.update(
        shared_ids=len(bvh.keys() & smpl.keys()),
        unique_pairs=matched,
        exact_bijection=matched == len(bvh) == len(smpl),
        members_checked=members is not None,
        max_abs_end_difference_ms=max_diff,
        eligible_hours=hours,
        statuses={
            s: counts[s]
            for s in (
                "bvh_only",
                "smpl_only",
                "duplicate",
                "invalid",
                "duration_mismatch",
                "short",
                "ok",
            )
        },
    )
    print(json.dumps(report, indent=2), flush=True)
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--members", type=Path, help="optional extraction manifests directory"
    )
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    audit(args.raw, args.out, args.workers, args.members)
