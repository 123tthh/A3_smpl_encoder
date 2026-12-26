"""Run-local A3 motion loader, reset distribution and pelvis tracking term."""

import ctypes
import fcntl
import functools
import gc
import json
import os
import time
from pathlib import Path

import torch


def stratify(lib, count):
    if not hasattr(lib, "squat_dataset"):
        keys = lib._motion_data_keys
        ids = [i for i, key in enumerate(keys) if "squat" in key.lower()]
        if (len(keys), len(ids), count) != (113852, 24, 1024) or any(
            "__A359" in key or "__A492" in key for key in keys
        ):
            raise ValueError("unexpected A3 train split")
        lib.squat_dataset = torch.zeros_like(lib._sampling_prob, dtype=torch.bool)
        lib.squat_dataset[ids] = True
        lib.squat_ids = torch.tensor(ids, device=lib._device)
    background = lib._sampling_prob.masked_fill(lib.squat_dataset, 0)
    draw = torch.multinomial(background, count - len(lib.squat_ids), replacement=True)
    pool = torch.cat((draw, lib.squat_ids))
    pool = pool[torch.randperm(count, device=lib._device)]
    lib.squat_pool = lib.squat_dataset[pool]
    return pool


def mix(prob, mask, share):
    # Keep relative adaptive weights within each stratum.
    positive = prob * mask
    other = prob.masked_fill(mask, 0)
    return positive * (share / positive.sum()) + other * ((1 - share) / other.sum())


def apply_strata(lib):
    if hasattr(lib, "squat_dataset"):
        orig = lib.adp_samp_bin_motion_ids[lib.adp_samp_active_motion_bins].long()
        lib.squat_bins = lib.squat_dataset[orig]
        lib.adp_sampling_active_prob = mix(
            lib.adp_sampling_active_prob, lib.squat_bins, lib.m_cfg.squat_share
        )


def squat_tracking(env, command_name, std, start, full):
    cmd = env.command_manager.get_term(command_name)
    ref = cmd.anchor_pos_w[:, 2]
    err = ref - cmd.robot_anchor_pos_w[:, 2]
    depth = ((start - (ref - env.scene.env_origins[:, 2])) / (start - full)).clamp(0, 1)
    mask = cmd.motion_lib.squat_pool[cmd.motion_ids]
    return mask * depth * torch.exp(-torch.square(err / std))


def headroom():
    cg = Path("/sys/fs/cgroup/memory")
    avail = (
        int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0])
        * 1024
    )
    if (cg / "memory.limit_in_bytes").exists():
        limit = int((cg / "memory.limit_in_bytes").read_text())
        usage = int((cg / "memory.usage_in_bytes").read_text())
        avail = min(avail, limit - usage)
    return round(avail / 2**30, 2)


def limited_load(func):
    @functools.wraps(func)
    def run(lib, *args, **kwargs):
        if not lib.m_cfg.get("squat_share"):
            return func(lib, *args, **kwargs)
        rank = int(os.environ["LOCAL_RANK"])
        folder = Path(os.environ["EXPERIMENT_DIR"]) / "monitor"
        slot = rank % 2

        def log(event, **fields):
            rss = int(
                Path("/proc/self/status").read_text().split("VmRSS:")[1].split()[0]
            )
            row = dict(
                time=time.time(),
                rank=rank,
                slot=slot,
                event=event,
                rss_gib=round(rss / 2**20, 2),
                free_gib=headroom(),
                **fields,
            )
            with (folder / f"loader.{rank}.jsonl").open("a") as f:
                print(json.dumps(row), file=f)
            print("[a3-loader]", json.dumps(row), flush=True)

        with (Path(os.environ["TMPDIR"]) / f"motion.{slot}.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            t = time.monotonic()
            while headroom() < 24:
                if time.monotonic() - t > 900:
                    raise RuntimeError("insufficient host memory for motion reload")
                log("waiting")
                time.sleep(15)
            log("begin")
            result = func(lib, *args, **kwargs)
            gc.collect()
            ctypes.CDLL(None).malloc_trim(0)
            share = lib.adp_sampling_active_prob[lib.squat_bins].sum().item()
            if abs(share - lib.m_cfg.squat_share) > 1e-5:
                raise RuntimeError("incorrect squat reset share")
            log(
                "end",
                frames=int(lib.body_pos_w.shape[0]),
                share=share,
                squat=int(lib.squat_pool.sum()),
                duration=round(time.monotonic() - t, 2),
            )
            return result

    return run
