"""Evaluate an immutable snapshot on a separate 32-env simulator for this run."""

import fcntl
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from squat_summary import summarize


def group_metrics(rows):
    result = {}
    for split, motion, size in [
        ("train", "stationary", 18),
        ("train", "jog", 6),
        ("val", "stationary", 6),
        ("val", "jog", 2),
    ]:
        group = [r for r in rows if r["split"] == split and r["motion"] == motion]
        assert len(group) == size
        result[f"{split}_{motion}"] = dict(
            count=len(group),
            finished=sum(r["finished"] for r in group),
            paired_low=sum(r["paired_low"] for r in group),
            paired_up=sum(int(r["paired_up"] or 0) for r in group),
            seen_low=sum(r["ref_low_seen"] for r in group),
            **{
                key: round(float(np.mean([r[key] for r in group])), 4)
                for key in ("depth_pct", "height_mae_cm", "seconds", "body_error_cm")
            },
        )
    return result


def tail_step(log):
    with log.open("rb") as f:
        f.seek(max(0, log.stat().st_size - 131072))
        steps = re.findall(rb"Learning iteration (\d+)", f.read())
    return int(steps[-1]) if steps else 0


def room(run):
    mem = int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0])
    cg = Path("/sys/fs/cgroup/memory")
    free = int((cg / "memory.limit_in_bytes").read_text()) - int(
        (cg / "memory.usage_in_bytes").read_text()
    )
    if min(mem * 1024, free) < 64 * 2**30 or shutil.disk_usage(run).free < 6 * 2**30:
        return False
    gpu = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            "0",
            "--query-gpu=memory.free",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=15,
    )
    return int(gpu.strip()) >= 14336


def setup(base, lib):
    keys = np.load(base / "squat_heights.npz").files
    assert len(keys) == 32
    for branch in ("robot", "smpl"):
        folder = base / branch
        folder.mkdir(exist_ok=True)
        for key in keys:
            split = "val" if "__A359" in key or "__A492" in key else "train"
            src = lib / split / branch / (key + ".pkl")
            dst = folder / src.name
            if not dst.exists():
                dst.symlink_to(src)
            assert src.is_file() and dst.samefile(src)
        assert len(list(folder.glob("*.pkl"))) == 32


def snapshot(run, base, step):
    saved = base / "first_003300.pt"
    if not saved.exists() and 3300 <= step < 3400 and (run / "last.pt").is_file():
        # last.pt is atomically replaced at each save. Verify the number before publishing.
        link = base / ".latest"
        link.unlink(missing_ok=True)
        os.link(run / "last.pt", link)
        import torch

        ckpt = torch.load(link, map_location="cpu", mmap=True, weights_only=False)
        actual = ckpt["state"].global_step
        if actual == 3300:
            assert ckpt["lr_scheduler_state_dict"]["last_epoch"] == actual
            assert all(
                torch.isfinite(w).all()
                for part in ("policy_state_dict", "value_state_dict")
                for w in ckpt[part].values()
                if torch.is_tensor(w)
            )
            link.rename(saved)
            print("verified", saved, actual, flush=True)
        else:
            link.unlink()
    if saved.exists():
        yield 3300, saved
    for cp in sorted(run.glob("model_step_*.pt")):
        num = int(cp.stem.split("_")[-1])
        if num >= 4000 and num % 1000 == 0:
            yield num, cp


def evaluate(run, base, step, cp, dest):
    dest.mkdir()
    for name in ("robot", "smpl"):
        (dest / name).symlink_to(base / name)
    # Keep the original evaluation contract, independent of new training rewards.
    shutil.copyfile(run / "source/config.yaml", dest / "config.yaml")
    (dest / f"model_step_{step:06d}.pt").symlink_to(cp)
    scripts = Path(__file__).resolve().parent
    env = dict(
        os.environ,
        E=str(dest),
        CUDA_VISIBLE_DEVICES="0",
        A3_TRACE_ONLY="1",
        EVAL_SEED="0",
        PYTHONPATH=str(scripts) + ":" + os.environ["PYTHONPATH"],
    )
    with (dest / "eval.log").open("x") as stream:
        subprocess.run(
            ["bash", str(scripts / "squat_eval_launch.sh"), "smpl", "replay", str(step)],
            env=env,
            stdout=stream,
            stderr=subprocess.STDOUT,
            check=True,
            timeout=1200,
        )
    _, _, rows = summarize(base, dest / "replay", step)
    record = {
        "step": step,
        "seed": 0,
        "branch": "smpl",
        "path": dest.name,
        **group_metrics(rows),
    }
    with (base / "history.jsonl").open("a") as stream:
        print(json.dumps(record, allow_nan=False), file=stream)
    print(record, flush=True)


def watch(run):
    base = run / "squat_eval"
    lock = (base / "watch.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    pid = int((run / "monitor/launcher.pid").read_text())
    proc = Path(f"/proc/{pid}/stat")
    start = proc.read_text().split()[21]
    lib = Path((run / "dataset.txt").read_text().strip())
    setup(base, lib)
    print("ready", run.name, "SMPL seed 0 at 3300 and every 1000 from 4000", flush=True)
    while True:
        alive = proc.exists() and proc.read_text().split()[21] == start
        try:
            done = {
                json.loads(r)["step"]
                for r in (base / "history.jsonl").read_text().splitlines()
            }
            current = tail_step(run / "train.rank0.log")
            for step, cp in snapshot(run, base, current):
                if step in done:
                    continue
                tries = len(list(base.glob(f"step_{step:06d}_*")))
                if tries >= 3:
                    continue
                if (alive and current % 250 >= 215) or not room(run):
                    break
                dest = base / f"step_{step:06d}_{tries + 1}"
                evaluate(run, base, step, cp, dest)
                break
        except Exception as exc:  # noqa: BLE001
            print(time.time(), "evaluation deferred or failed", repr(exc), flush=True)
        if not alive:
            break
        time.sleep(30)


if __name__ == "__main__":
    watch(Path(sys.argv[1]).resolve())
