"""Bounded four-GPU jobs. Never start training. Run with python -m a3_smpl.rt_run."""

import argparse
import csv
import fcntl
import json
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts.audit_pairs import audit

from .rt_jobs import WORK, digest, initialize, solve
from .rt_quality import package, split_for


def write(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def lines(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as f:
        for r in rows:
            print(json.dumps(r, allow_nan=False), file=f)
    tmp.replace(path)


def read(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def layout(lib):
    for split in ("train", "val"):
        for branch in ("robot", "smpl"):
            (lib / split / branch).mkdir(parents=True, exist_ok=True)


def summary(rows):
    good = [r for r in rows if "split" in r]
    report = dict(
        input=len(rows),
        packed=len(good),
        failed=len(rows) - len(good),
        clean=sum(not r["flags"] for r in good),
        train=sum(r["split"] == "train" for r in good),
        val=sum(r["split"] == "val" for r in good),
    )
    for name in (
        "height_r",
        "raw_penetration_m",
        "penetration_m",
        "slip_p95",
        "slip_fraction",
        "floor_median_m",
        "step_rad",
        "step_m",
        "clamp_rad",
        "csv_limit_rad",
        "ultra_rad",
        "wrist_rmse_m",
        "wrist_swapped_m",
        "lag_frames",
        "lift_step_m",
        "knee_z_r",
    ):
        data = [r[name] for r in good if r.get(name) is not None]
        if data:
            report[name] = dict(
                zip(
                    ("min", "median", "p95", "max"),
                    np.percentile(data, [0, 50, 95, 100]).tolist(),
                )
            )
    return report


def package_batch(batch, rows, devices, size, workers, retries):
    job = WORK / "batches" / f"{batch:03}"
    lib = job / "lib"
    layout(lib)
    keys = [r["id"] for r in rows]
    fingerprint = digest(WORK / "lists" / f"{batch:03}.jsonl")
    ready = lib / "READY.json"
    manifest = lib / "manifest.jsonl"
    if ready.exists():
        info = json.loads(ready.read_text())
        if (
            info["hash"] != fingerprint
            or info["manifest"] != digest(manifest)
            or [r["key"] for r in read(manifest)] != keys
        ):
            raise ValueError(f"changed batch {job}")
        if not info["failed"] and intact(lib, read(manifest)):
            return read(manifest)
    start = time.time()
    attempts = sorted(job.glob("retry_*/csv"), reverse=True) + [job / "csv"]
    records = {}
    if manifest.exists():
        for r in read(manifest):
            if "split" in r and all(
                (lib / r["split"] / b / (r["key"] + ".pkl")).is_file()
                for b in ("smpl", "robot")
            ):
                records[r["key"]] = r
    if ready.exists():
        ready.rename(job / f"prior_ready_{start:.6f}.json")
    errors = []
    for retry in range(retries + 1):
        todo = [row for row in rows if "split" not in records.get(row["id"], {})]
        if not todo:
            break
        files = {}
        available = {
            folder: {p.stem for p in folder.glob("*.csv")} for folder in attempts
        }
        for row in todo:
            k = row["id"]
            for folder in attempts:
                p = folder / (k + ".csv")
                if k in available[folder] and (
                    not retry or records[k]["stage"] != "csv"
                ):
                    files[k] = p
                    break
        missing = [r for r in todo if r["id"] not in files]
        if missing:
            out = job / "csv"
            if out.exists():
                out = job / f"retry_{len(attempts):03}" / "csv"
                attempts.insert(0, out)
            solve(
                missing,
                out,
                devices,
                (1 if len(missing) <= 32 or retry >= 2 else 8) if retry else size,
                batch == 0,
            )
            files.update({r["id"]: out / (r["id"] + ".csv") for r in missing})
        tasks = [(r, files[r["id"]], lib) for r in todo]
        with ProcessPoolExecutor(workers) as pool:
            for r in pool.map(package, tasks, chunksize=2):
                k = r["key"]
                if "error" in r:
                    e = files[k].with_suffix(".error")
                    if e.exists():
                        r["error"] += " " + e.read_text()
                    errors.append(dict(**r, attempt=str(files[k].parent), retry=retry))
                records[k] = r
                if len(records) % 256 == 0 and len(records) < len(keys):
                    lines(manifest, [records[k] for k in keys if k in records])
        ordered = [records[k] for k in keys]
        lines(manifest, ordered)
        if errors:
            lines(job / f"errors_{start:.6f}.jsonl", errors)
        print(
            batch,
            "packed",
            len(keys) - sum("error" in r for r in ordered),
            "of",
            len(keys),
        )
    ordered = [records[k] for k in keys]
    for r in ordered:
        if "error" in r:
            for b in ("robot", "smpl"):
                f = lib / split_for(r["key"])[1] / b / (r["key"] + ".pkl")
                if f.exists():
                    f.rename(job / (b + "_" + f.name + ".partial"))
    lines(manifest, ordered)
    lines(job / "failures.jsonl", [r for r in ordered if "error" in r])
    lines(job / "review.jsonl", [r for r in ordered if r.get("flags")])
    write(job / "pair_audit.json", audit(lib, workers))
    info = dict(
        **summary(ordered),
        hash=fingerprint,
        manifest=digest(manifest),
        pack_job_start=start,
        end=time.time(),
        devices=devices,
    )
    write(ready, info)
    return ordered


def gate(batch, rows):
    stats = summary(rows)
    if not stats["packed"] or stats["failed"] > (0.0 if batch == 0 else 0.05) * len(
        rows
    ):
        raise RuntimeError(f"batch {batch} conversion failure rate")
    if (
        stats["csv_limit_rad"]["max"] > 1e-5
        or stats["penetration_m"]["max"] > 1e-5
        or stats.get("height_r", {}).get("median", 0) < 0.95
        or stats["wrist_rmse_m"]["median"] >= stats["wrist_swapped_m"]["median"]
        or stats["clean"] < 0.7 * len(rows)
    ):
        raise RuntimeError(f"batch {batch} requires inspection")
    if batch == 0:
        squat = [r for r in rows if "squat" in r["key"].lower()]
        if (
            len(rows) != 64
            or len(squat) != 32
            or any(
                r["flags"] or r["height_r"] < 0.98 or r["ultra_rad"] > 1e-5
                for r in squat
            )
            or sum(r["split"] == "val" for r in squat) != 8
        ):
            raise RuntimeError("pilot squat check failed")
    print(
        "Accepted offline conversion",
        batch,
        "packed",
        stats["packed"],
        "clean",
        stats["clean"],
    )


def intact(lib, rows):
    for split in ("train", "val"):
        expected = {r["key"] for r in rows if r.get("split") == split}
        for branch in ("smpl", "robot"):
            if expected != {p.stem for p in (lib / split / branch).glob("*.pkl")}:
                return False
    return True


def collect_one(i, batch):
    lib = WORK / "batches" / f"{i:03}" / "lib"
    info = json.loads((lib / "READY.json").read_text())
    manifest = lib / "manifest.jsonl"
    if info["hash"] != digest(WORK / "lists" / f"{i:03}.jsonl") or info[
        "manifest"
    ] != digest(manifest):
        raise ValueError(f"unverified output {lib}")
    rows = read(manifest)
    if [r["key"] for r in rows] != [r["id"] for r in batch]:
        raise ValueError(f"batch set {lib}")
    for r in rows:
        if "split" in r and (r["actor"], r["split"]) != split_for(r["key"]):
            raise ValueError(f"actor assignment {r['key']}")
        r["batch"] = i
    return rows


def report(rows, dest):
    from collections import Counter

    dest.mkdir(parents=True, exist_ok=True)
    good = [r for r in rows if "split" in r]
    bad = [r for r in rows if "error" in r]
    if len(good) + len(bad) != len(rows) or len({r["key"] for r in rows}) != len(rows):
        raise ValueError("unaccounted or duplicate motion")
    review = [r for r in good if r["flags"]]
    ultra = [r for r in good if max(r["csv_ultra_rad"], r["ultra_rad"]) > 1e-5]
    squat = [r for r in good if "squat" in r["key"].lower()]
    clean = [
        {"key": r["key"]}
        for r in good
        if not r["flags"] and max(r["csv_ultra_rad"], r["ultra_rad"]) <= 1e-5
    ]
    for name, data in [
        ("failures", bad),
        ("review", review),
        ("ultra_limits", ultra),
        ("squat", squat),
        ("clean", clean),
    ]:
        lines(dest / (name + ".jsonl"), data)
    for name, records, fields in [
        ("failures", bad, ["key", "batch", "stage", "error"]),
        (
            "quality",
            good,
            [
                "key",
                "batch",
                "actor",
                "split",
                "frames",
                "flags",
                "height_r",
                "lag_frames",
                "csv_limit_rad",
                "limit_rad",
                "csv_ultra_rad",
                "ultra_rad",
                "clamp_rad",
                "clamp_frames",
                "raw_penetration_m",
                "penetration_m",
                "lift_step_m",
                "floor_median_m",
                "support_intervals",
                "slip_p95",
                "slip_fraction",
                "step_rad",
                "step_m",
                "turn_rad",
                "wrist_rmse_m",
                "wrist_swapped_m",
                "knee_z_r",
                "ankle_z_r",
                "min_height",
                "drop_m",
                "rise_m",
                "low_s",
                "csv",
            ],
        ),
    ]:
        with (dest / (name + ".csv")).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(records)
    counts = Counter(f for r in review for f in r["flags"])
    stats = dict(
        **summary(rows),
        csv_valid=len(good) + sum(r["stage"] in ("pack", "quality") for r in bad),
        review=len(review),
        ultra_review=len(ultra),
        flags=counts,
        clean_both=len(clean),
        actors=len({r["actor"] for r in good}),
        hours=sum(r["frames"] for r in good) / 180000,
        squat=summary(squat),
        squat_rise=sum(r["rise_m"] > 0.3 and r["drop_m"] > 0.3 for r in squat),
    )
    write(dest / "quality.json", stats)
    title = (
        "全量" if len(rows) == 131384 else f"前 {len(set(r['batch'] for r in rows))} 批"
    )
    text = [
        f"# A3 089 刚性脚离线质量报告 · {title}",
        "",
        f"已核对 {len(rows):,} 个候选，CSV 有效 {stats['csv_valid']:,}，50 Hz 配对成功 {len(good):,}，失败 {len(bad):,}。"
        f"训练 {stats['train']:,} 段，验证 {stats['val']:,} 段，含镜像共 {stats['hours']:.3f} 小时。",
        f"089 自动筛查通过 {stats['clean']:,} 段，需复核 {len(review):,} 段。另有 {len(ultra):,} 段超出候选 Ultra 限位，两类会重叠。两项均通过 {len(clean):,} 段。",
        f"文件名含 squat 的动作共 {len(squat)} 段，训练 {stats['squat']['train']} 段，验证 {stats['squat']['val']} 段。"
        f"最低点前下降和随后回升均超过 30 cm 的有 {stats['squat_rise']} 段。A359 和 A492 全演员留出，其他演员沿用种子 28。",
        "",
        "|逐段指标|最小|中位数|P95|最大|",
        "|---|---:|---:|---:|---:|",
    ]
    for field, label in [
        ("height_r", "根高度相关系数"),
        ("lag_frames", "最佳时差（帧）"),
        ("raw_penetration_m", "修正前穿地（m）"),
        ("penetration_m", "修正后穿地（m）"),
        ("slip_p95", "支撑脚滑速度 P95（m/s）"),
        ("slip_fraction", "滑速超过 0.2 m/s 的比例"),
        ("step_rad", "最大关节步长（rad）"),
        ("clamp_rad", "Newton 最终投影幅度（rad）"),
        ("csv_limit_rad", "089 CSV 超限（rad）"),
        ("ultra_rad", "Ultra 成品超限（rad）"),
        ("wrist_rmse_m", "同侧腕相对根 RMSE（m）"),
        ("wrist_swapped_m", "交换腕 RMSE（m）"),
    ]:
        if field in stats:
            text.append(
                "|"
                + label
                + "|"
                + "|".join(f"{v:.5g}" for v in stats[field].values())
                + "|"
            )
    text.extend(
        ["", "## 复核原因（可重叠）", ""]
        + [f"- {k}　{v:,} 段" for k, v in counts.most_common()]
        + [
            "",
            "## 口径与边界",
            "",
            "CSV 为上游投影后的原始结果。成品在 50 Hz 时间轴按 089 双足碰撞几何向上修正根高度，保留腾空和原关节角。"
            "脚底由踝侧摆连杆的盒体顶点和胶囊端球计算。连续两帧距地不超过 2 cm、垂直变化小于 4 mm 视为支撑，跟踪同一足底点。"
            "脚滑比例超过 15% 或未检出支撑均列为复核。跪姿可能由膝盖支撑。未验证非脚部穿地、自碰撞、负载或动态平衡。",
            "",
            "人体 transl 为 Y 向上，根相对 smpl_joints 与机器人均为 Z 向上。高度相关性只计人体跨度至少 15 cm、机器人至少 5 cm 的段，"
            "最佳时差在 ±5 帧内搜索，正值表示人体取更晚的帧。低于 0.9 或腕、膝、踝中至少两项交换左右更吻合时复核。",
            "",
            "其他复核条件为 089 超限或修正后穿地超过 1e-5（rad 或 m），原穿地超过 10 cm，单步抬升变化超过 4 cm，"
            "Newton 末次关节投影超过 0.1 rad，关节、根位置或朝向单步变化超过 0.6 rad、0.15 m 或 0.4 rad。"
            "Ultra 按交接文档替换双髋侧摆、膝部限位，单独统计。阈值仅用于离线初筛。",
            "",
            "详见 quality.csv、failures.csv、review.jsonl、ultra_limits.jsonl、squat.jsonl。clean.jsonl 仅列两项均通过的 ID。",
        ]
    )
    (dest / "README.md").write_text("\n".join(text) + "\n")
    return stats


def merge(batches, workers):
    rows = [r for i, b in enumerate(batches) for r in collect_one(i, b)]
    if len(rows) != 131384:
        raise RuntimeError("incomplete batch set")
    publish(rows, workers)


def publish(rows, workers):
    from concurrent.futures import ThreadPoolExecutor

    lib = WORK / "library"
    if (lib / "READY.json").exists():
        raise RuntimeError("sealed library")
    layout(lib)

    def link(r):
        if "split" not in r:
            return
        for branch in ("robot", "smpl"):
            rel = Path(r["split"]) / branch / (r["key"] + ".pkl")
            src = WORK / "batches" / f"{r['batch']:03}" / "lib" / rel
            target = lib / rel
            expected = os.path.relpath(src, target.parent)
            if target.is_symlink():
                if os.readlink(target) != expected:
                    raise RuntimeError(f"conflicting symlink {target}")
            else:
                target.symlink_to(expected)

    with ThreadPoolExecutor(workers) as pool:
        for _ in pool.map(link, rows):
            pass
    lines(lib / "manifest.jsonl", rows)
    stats = report(rows, WORK / "report")
    write(WORK / "report/pair_audit.json", audit(lib, workers))
    write(
        lib / "READY.json",
        dict(stats, manifest=digest(lib / "manifest.jsonl"), rejected=stats["failed"]),
    )
    print(
        "Complete",
        stats["packed"],
        "failed",
        stats["failed"],
        "review",
        stats["review"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--through", type=int, choices=range(66), default=0)
    parser.add_argument("--devices", default="4,5,6,7")
    parser.add_argument("--size", type=int, default=96)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--resume-failed", action="store_true")
    args = parser.parse_args()
    devices = args.devices.split(",")
    if len(set(devices)) != 4 or len(devices) != 4 or args.size < 1 or args.retries < 0:
        parser.error("expected four different devices and positive group size")
    WORK.mkdir(exist_ok=True)
    with (WORK / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        batches = initialize()
        if (WORK / "library/READY.json").exists():
            raise RuntimeError("library already sealed")
        processed = 0
        packed = 0
        clean = 0
        for i in range(args.through + 1):
            if shutil.disk_usage(WORK).free < 40 * 1024**3:
                raise RuntimeError("check storage before resuming")
            job = WORK / "batches" / f"{i:03}"
            rows = None
            if (job / "lib/READY.json").exists() and not args.resume_failed:
                rows = collect_one(i, batches[i])
            if rows is None or not intact(job / "lib", rows):
                rows = package_batch(
                    i, batches[i], devices, args.size, args.workers, args.retries
                )
            gate(i, rows)
            write(
                job / "ACCEPTED.json", dict(accepted=time.time(), summary=summary(rows))
            )
            processed += len(rows)
            packed += sum("split" in r for r in rows)
            clean += sum("split" in r and not r["flags"] for r in rows)
            write(
                WORK / "progress.json",
                dict(
                    last_accepted=i,
                    processed=processed,
                    packed=packed,
                    failed=processed - packed,
                    clean_089=clean,
                    pending=131384 - processed,
                    updated=time.time(),
                ),
            )
            if i <= 1:
                report(
                    [r for j in range(i + 1) for r in collect_one(j, batches[j])],
                    WORK / f"through_{i:03}",
                )
        if args.through == 65:
            merge(batches, args.workers)


if __name__ == "__main__":
    main()
