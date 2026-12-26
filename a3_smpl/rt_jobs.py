"""Deterministic BONES batches and isolated Newton attempts."""

import csv
import hashlib
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VERIFIED = ROOT / "reports/raw_pairs/verified"
WORK = ROOT / "data/rt_a3u_v1"
SHA = "1158805a35676c84c028e9563087056a5924252e903d3f79519556e639dfaeec"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def initialize():
    source = VERIFIED / "eligible.jsonl"
    if digest(source) != SHA:
        raise ValueError("candidate hash changed")
    ids = [json.loads(s)["key"] for s in source.read_text().splitlines()]
    with (VERIFIED / "pairs.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["status"] == "ok"]
    index = {r["id"]: r for r in rows}
    if not (len(ids) == len(rows) == len(index) == 131384 and set(ids) == index.keys()):
        raise ValueError("candidate/index mismatch")
    order = sorted(ids, key=lambda k: hashlib.sha256(k.encode()).digest())
    pilot = []
    for tag, n in [("squat", 32), ("crouch", 8), ("kneel", 8), ("reach", 8)]:
        pilot.extend([k for k in order if tag in k.lower() and k not in pilot][:n])
    pilot.extend(
        sorted(
            (k for k in order if k not in pilot),
            key=lambda k: -int(index[k]["bvh_frames"]),
        )[:8]
    )
    chosen = set(pilot)
    rest = [k for k in order if k not in chosen]
    batches = [pilot] + [rest[i : i + 2048] for i in range(0, len(rest), 2048)]
    assert len(chosen) == 64 and len(batches) == 66 and len(rest) == 131320
    lists = WORK / "lists"
    lists.mkdir(parents=True, exist_ok=True)
    for i, keys in enumerate(batches):
        file = lists / f"{i:03}.jsonl"
        data = "".join(json.dumps({"key": k}) + "\n" for k in keys)
        if file.exists():
            if file.read_text() != data:
                raise ValueError(f"changed list {file}")
        else:
            with file.open("x") as f:
                f.write(data)
    print("Batches", len(batches), len(pilot), len(batches[-1]), sum(map(len, batches)))
    return [[index[k] for k in batch] for batch in batches]


def paths(row):
    return tuple(ROOT / "data/raw" / row[k + "_paths"] for k in ("bvh", "smpl"))


def solve(rows, out, devices, size, pilot):
    out.mkdir(parents=True, exist_ok=False)
    start = time.time()
    tasks = [[] for _ in devices]

    def present(row):
        a, b = paths(row)
        return a.is_file() and b.is_file()

    with ThreadPoolExecutor(16) as pool:
        existing = {r["id"] for r, ok in zip(rows, pool.map(present, rows)) if ok}
    for j, row in enumerate(
        sorted(
            rows,
            key=lambda r: (
                pilot and "squat" not in r["id"].lower(),
                -int(r["bvh_frames"]),
                r["id"],
            ),
        )
    ):
        a, b = paths(row)
        if a.stem != row["id"] or b.stem != row["id"] or row["id"] not in existing:
            (out / (row["id"] + ".error")).write_text("source missing or ID mismatch")
            continue
        tasks[j % len(tasks)].append(
            dict(id=row["id"], path=str(a), bvh_frames=int(row["bvh_frames"]))
        )
    soma = ROOT / "third_party/soma-retargeter"
    py = os.getenv(
        "SOMA_PYTHON", "python3"
    )

    def launch(item):
        device, shard = item
        if not shard:
            return 0
        path = out / f"shard_{device}.json"
        path.write_text(
            json.dumps(dict(rows=shard, out=str(out), size=size, pilot=pilot))
        )
        env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES=device,
            OMP_NUM_THREADS="1",
            PYTHONPATH=f"{ROOT}/third_party/soma_deps:{soma}",
        )
        with path.with_suffix(".log").open("x") as log:
            return subprocess.call(
                [py, ROOT / "a3_smpl/rt_worker.py", path],
                env=env,
                cwd=soma,
                stdout=log,
                stderr=subprocess.STDOUT,
            )

    # Sample only during solve. A parent interruption cannot leave a looping nvidia-smi.
    from threading import Event, Thread

    done = Event()
    with (out / "memory.log").open("x") as log:

        def sample():
            while not done.is_set():
                subprocess.run(
                    [
                        "nvidia-smi",
                        "-i",
                        ",".join(devices),
                        "--query-gpu=timestamp,index,memory.used",
                        "--format=csv,noheader,nounits",
                    ],
                    stdout=log,
                    check=False,
                    timeout=15,
                )
                done.wait(5)

        probe = Thread(target=sample, daemon=True)
        probe.start()
        try:
            with ThreadPoolExecutor(len(devices)) as pool:
                codes = list(pool.map(launch, zip(devices, tasks)))
        finally:
            done.set()
            probe.join()
    result = dict(
        start=start,
        end=time.time(),
        devices=devices,
        codes=codes,
        size=size,
        frames=sum(int(r["bvh_frames"]) for r in rows),
        csv=len({p.stem for p in out.glob("*.csv")} & existing),
    )
    (out / "timing.json").write_text(json.dumps(result))
    print(out, result)
