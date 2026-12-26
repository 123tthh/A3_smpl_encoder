"""Compare valid Isaac Lab frames against the original 50 Hz reference, never post-reset poses."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def summarize(base, directory, step=None):
    data = np.load(directory / "traces.npz")
    keys = data["keys"].tolist()
    reference = np.load(base / "squat_heights.npz")
    if step is None:
        step = 1000 if directory.name == "early" else 3200
    sampled = (
        json.loads((base / f"sampling_{step}.json").read_text())["squat"]
        if (base / f"sampling_{step}.json").exists()
        else {}
    )
    metrics = json.loads((directory / "metrics_eval.json").read_text())[
        "eval/all_metrics_dict"
    ]
    assert len(set(keys)) == len(keys) == 32 and set(keys) == set(reference.files)
    assert list(metrics["motion_keys"]) == keys
    rows = []
    for i, k in enumerate(keys):
        full = reference[k].astype(float)
        a = data["frames"][:, i]
        mask = a[:, 2].astype(bool)
        valid = int(mask.sum())
        assert valid > 0 and mask[:valid].all()
        y = a[mask, 1]
        ref = a[mask, 0]
        assert np.isfinite(a[mask]).all()
        # Every parallel terrain tile has its own vertical origin. Validate
        # frame alignment instead of assuming that all origins are zero.
        offset = ref[0] - full[1]
        full = full + offset
        np.testing.assert_allclose(ref, full[1 : valid + 1], atol=1e-5, rtol=0)
        fail = bool(metrics["terminated"][i])
        event = np.flatnonzero(a[:, 3])
        reason = ""
        if fail:
            assert len(event) and event[0] == valid
            reason = "+".join(
                data["terms"][data["reasons"][valid, i].astype(bool)].tolist()
            )
        drop = full[0] - full.min()
        # Landmark times are measured on the full reference, not on the surviving prefix.
        low = full[0] - 0.8 * drop
        high = full[0] - 0.2 * drop
        low_i = int(np.nonzero(full <= low)[0][0])
        up = np.flatnonzero((np.arange(len(full)) > low_i) & (full >= high))
        got_low = (ref <= low) & (y <= y[0] - 0.8 * drop)
        got_up = (
            (ref >= high) & (y >= y[0] - 0.2 * drop) & np.maximum.accumulate(got_low)
        )
        rows.append(
            {
                "key": k,
                "tile_z_m": float(offset),
                "target_drop_cm": float(drop * 100),
                "actual_drop_cm": float((y[0] - y.min()) * 100),
                "depth_pct": float((y[0] - y.min()) / drop * 100),
                "bottom_gap_cm": float((y[ref.argmin()] - ref.min()) * 100)
                if (ref <= low).any()
                else "",
                "split": "val" if "__A359" in k or "__A492" in k else "train",
                "motion": "stationary" if k.startswith("squat_") else "jog",
                "updated_bins": sampled[k]["updated"] if k in sampled else "",
                "valid_frames": valid,
                "frames": len(full),
                "seconds": round(valid / 50, 2),
                "progress": float(metrics["progress"][i]),
                "finished": int(not fail),
                "stop_reason": reason,
                "first_low_ref_s": round(low_i / 50, 2),
                "first_up_ref_s": round(up[0] / 50, 2) if len(up) else "",
                "ref_low_seen": int((ref <= low).any()),
                "paired_low": int(got_low.any()),
                "paired_up": int(got_up.any()) if len(up) else "",
                "ref_min_m": float(full.min()),
                "valid_ref_min_m": float(ref.min()),
                "robot_min_m": float(y.min()),
                "height_mae_cm": float(abs(y - ref).mean() * 100),
                "last_height_delta_cm": float((y[-1] - ref[-1]) * 100),
                "body_error_cm": float(a[mask, 4].mean() * 100),
            }
        )
    with (directory / "squat_results.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return data, reference, rows


def draw(directory, data, ref, rows):
    from node33_curves import BLUE, NAVY, RED, TEAL, panel, plt, style

    style()
    fig, axes = plt.subplots(4, 2, figsize=(13.2, 11.6), sharey=True)
    fig.subplots_adjust(
        top=0.868, bottom=0.084, left=0.068, right=0.965, hspace=0.68, wspace=0.17
    )
    fig.text(
        0.04,
        0.946,
        "下蹲留出集   /   骨盆高度跟踪",
        fontsize=21,
        weight="bold",
        color=NAVY,
    )
    fig.text(
        0.04,
        0.908,
        "第 3,200 轮   ·   SMPL 输入   ·   每行左侧为原动作，右侧为镜像。蓝线为参考，绿色为仿真，红点为提前终止前的最后有效帧。",
        fontsize=11,
    )
    keys = [r["key"] for r in rows]
    for ax, k in zip(
        axes.flat,
        sorted(
            [r["key"] for r in rows if r["split"] == "val"],
            key=lambda k: (k.startswith("jog"), k),
        ),
        strict=True,
    ):
        i = keys.index(k)
        r = rows[i]
        a = data["frames"][:, i]
        y = a[a[:, 2].astype(bool), 1]
        gt = ref[k] + r["tile_z_m"]
        panel(
            ax,
            (
                "跑动后下蹲  A492"
                if k.startswith("jog")
                else "原地下蹲  A359 · " + k[6:9]
            )
            + ("   镜像" if k.endswith("_M") else ""),
        )
        ax.plot(np.arange(len(gt)) / 50, gt, c=BLUE, alpha=0.75, lw=1.6)
        ax.plot(np.arange(1, len(y) + 1) / 50, y, c=TEAL, lw=2.2)
        if not r["finished"]:
            ax.scatter([len(y) / 50], [y[-1]], s=23, c=RED, zorder=4)
        ax.text(
            0.98,
            0.05,
            f"有效 {len(y) / 50:.2f} / {len(gt) / 50:.2f} 秒",
            transform=ax.transAxes,
            ha="right",
            color=NAVY,
            fontsize=10,
            bbox={"fc": "white", "ec": "none", "alpha": 0.86},
        )
        ax.set_xlim(0, len(gt) / 50)
        ax.set_ylim(0.22, 1.25)
    fig.text(
        0.04,
        0.023,
        "横轴为时间（秒），纵轴为骨盆高度（米）。仅展示首次有效回合。参考曲线延伸至动作结束，不使用重置后的仿真数据。",
        color="#496077",
    )
    fig.savefig(directory / "squat.png", dpi=135)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("name")
    a = p.parse_args()
    directory = a.base / a.name
    traces, heights, records = summarize(a.base, directory)
    if a.name.startswith("smpl"):
        draw(directory, traces, heights, records)
