"""Measure paired deep-pose deficits and decompose the first triggering ankle residual."""

import csv
import json
import sys
from pathlib import Path

import numpy as np
from node33_curves import BLUE, GOLD, NAVY, TEAL, panel, plt, style
from squat_summary import summarize
from squat_watch import group_metrics


def csvout(file, rows):
    with file.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def mechanics(path, rows, ref):
    d = np.load(path / "mechanics.npz")
    assert d["keys"].tolist() == [r["key"] for r in rows]
    limits = np.rad2deg(d["limits"])
    soft = limits.mean(axis=1, keepdims=True) + 0.9 * (
        limits - limits.mean(axis=1, keepdims=True)
    )
    if "soft_limits" in d.files:
        np.testing.assert_allclose(
            np.degrees(d["soft_limits"]),
            np.broadcast_to(soft, d["soft_limits"].shape),
            atol=1e-4,
        )
    out = []
    trigger = []
    for i, r in enumerate(rows):
        k = r["key"]
        v = r["valid_frames"]
        s = d["samples"][:, i, :]
        active = s[:v]
        assert np.isfinite(active).all()
        assert not active[:, 30].any()
        ix = active[:, -1].astype(int)
        np.testing.assert_allclose(active[:, 28], ref[k][ix], atol=1e-5)
        if r["motion"] == "stationary":
            low = active[:, 28] <= 0.5
            if low.any():
                q = np.rad2deg(active[low, :18].reshape(-1, 3, 2, 3))
                legs = q[:, :2].reshape(-1, 2, 6)
                over = np.maximum(0, legs - soft[:, 1]) + np.maximum(
                    0, soft[:, 0] - legs
                )
                penalties = 10 * np.deg2rad(over).sum(axis=-1).mean(axis=0)
                out.append(
                    dict(
                        key=k,
                        split=r["split"],
                        frames=int(low.sum()),
                        ref_height_cm=float(active[low, 28].mean() * 100),
                        actual_height_cm=float(active[low, 29].mean() * 100),
                        gap_cm=float((active[low, 29] - active[low, 28]).mean() * 100),
                        ref_soft_cost=float(penalties[0]),
                        actual_soft_cost=float(penalties[1]),
                        ref_knee_soft_pct=float(
                            (q[:, 0, :, 1] > soft[[1, 4], 1]).mean() * 100
                        ),
                        actual_knee_soft_pct=float(
                            (q[:, 1, :, 1] > soft[[1, 4], 1]).mean() * 100
                        ),
                        ref_hip_soft_pct=float(
                            (q[:, 0, :, 0] < soft[[0, 3], 0]).mean() * 100
                        ),
                        knee_over_pct=float(
                            (q[:, 0, :, 1] > limits[[1, 4], 1] + 0.05).mean() * 100
                        ),
                        knee_near_pct=float(
                            (q[:, 1, :, 1] >= limits[[1, 4], 1] - 2).mean() * 100
                        ),
                        ankle_near_pct=float(
                            (q[:, 1, :, 2] <= limits[[2, 5], 0] + 2).mean() * 100
                        ),
                        **{
                            term + "_" + label: float(q[:, j, :, z].mean())
                            for j, term in enumerate(["ref", "actual", "target"])
                            for z, label in enumerate(["hip", "knee", "ankle"])
                        },
                        knee_peak=float(q[:, 1, :, 1].max()),
                        ref_knee_peak=float(q[:, 0, :, 1].max()),
                    )
                )
        if r["finished"]:
            continue
        event = s[v]
        assert np.isfinite(event).all()
        feet = event[18:24].reshape(2, 3)
        errors = np.linalg.norm(feet, axis=1)
        j = int(errors.argmax())
        assert (
            bool(event[30])
            == ("foot_pos_xyz" in r["stop_reason"])
            == bool(errors[j] > 0.25)
        )
        trigger.append(
            {
                "key": k,
                "split": r["split"],
                "motion": r["motion"],
                "cause": r["stop_reason"],
                "valid_s": r["seconds"],
                "low_s": r["first_low_ref_s"],
                "side": ["L", "R"][j],
                "norm_cm": float(errors[j] * 100),
                "xy_cm": float(np.linalg.norm(feet[j, :2]) * 100),
                "dz_cm": float(feet[j, 2] * 100),
                "ref_foot_cm": float(event[24 + j] * 100),
                "actual_foot_cm": float(event[26 + j] * 100),
                "knee_ref_deg": float(np.degrees(event[1 + 3 * j])),
                "knee_actual_deg": float(np.degrees(event[7 + 3 * j])),
                "ref_lift_100ms_cm": float((event[24 + j] - s[v - 5, 24 + j]) * 100),
                "actual_lift_100ms_cm": float((event[26 + j] - s[v - 5, 26 + j]) * 100),
                "knee_deficit_deg": float(
                    np.degrees(event[1 + 3 * j] - event[7 + 3 * j])
                ),
                "prev_error_cm": float(
                    np.linalg.norm(s[v - 1, 18:24].reshape(2, 3)[j]) * 100
                ),
                "error_100ms_before_cm": float(
                    np.linalg.norm(s[max(v - 5, 0), 18:24].reshape(2, 3)[j]) * 100
                ),
            }
        )
    csvout(path / "deep.csv", out)
    if trigger:
        csvout(path / "failures.csv", trigger)
    val = [r for r in out if r["split"] == "val"]
    jog = [r for r in trigger if r["motion"] == "jog" and "foot_pos_xyz" in r["cause"]]
    return {
        "knee_limit_deg": float(limits[1, 1]),
        "low_val_n": len(val),
        "val_low": {
            k: round(float(np.mean([r[k] for r in val])), 3)
            for k in val[0]
            if k not in ("key", "split")
        }
        if val
        else {},
        "jog_foot_fail": len(jog),
        "xy_gt_z": sum(r["xy_cm"] > abs(r["dz_cm"]) for r in jog),
        "z_high": sum(r["dz_cm"] > 0 for r in jog),
        "median_jog": {
            k: round(float(np.median([r[k] for r in jog])), 2)
            for k in [
                "norm_cm",
                "xy_cm",
                "dz_cm",
                "error_100ms_before_cm",
                "ref_lift_100ms_cm",
                "actual_lift_100ms_cm",
                "knee_deficit_deg",
            ]
        }
        if jog
        else {},
    }


def draw(root, groups, ref):
    style()
    keys = sorted(
        [k for k in ref.files if "__A359" in k or "__A492" in k],
        key=lambda k: (k.startswith("jog"), k),
    )
    fig, axs = plt.subplots(4, 2, figsize=(12.4, 10.6), sharey=True)
    fig.subplots_adjust(
        left=0.07, right=0.975, wspace=0.12, hspace=0.59, bottom=0.087, top=0.862
    )
    fig.text(
        0.045,
        0.945,
        "SMPL 留出回放   /   骨盆高度",
        fontsize=20,
        color=NAVY,
        weight="bold",
    )
    fig.text(
        0.045,
        0.907,
        "横轴为时间（秒），纵轴为离地高度（米）。仅保留首回合有效帧，圆点表示提前终止前的最后有效帧。",
        fontsize=11,
    )
    for k, ax in zip(keys, axs.flat, strict=True):
        panel(
            ax,
            ("A492  跑动后下蹲" if k.startswith("jog") else "A359  原地下蹲 " + k[6:9])
            + ("   镜像" if k.endswith("_M") else ""),
        )
        ax.plot(np.arange(len(ref[k])) / 50, ref[k], lw=1.7, c=NAVY, label="参考")
        for (step, d), color in zip(groups.items(), [GOLD, BLUE, TEAL], strict=True):
            a = d["frames"][:, d["keys"].tolist().index(k)]
            y = a[a[:, 2].astype(bool), 1] - (a[0, 0] - ref[k][1])
            ax.plot(np.arange(1, len(y) + 1) / 50, y, lw=1.85, c=color, label=step)
            if a[len(y) :, 3].any():
                ax.scatter(len(y) / 50, y[-1], color=color, s=28, zorder=6)
        ax.set_xlim(0, len(ref[k]) / 50)
        ax.set_ylim(0.235, 1.16)
    fig.legend(
        *axs[0, 0].get_legend_handles_labels(),
        loc="lower center",
        bbox_to_anchor=(0.5, 0.015),
        ncol=4,
        frameon=False,
    )
    fig.savefig(root / "squats.png", dpi=140)
    plt.close(fig)


def run(root):
    old = root.parent / "node33_check_20261221"
    groups = {}
    result = {}
    for p in sorted(root.glob("*/replay")):
        label = p.parent.name
        step = int(label.split("_")[-1])
        trace, ref, rows = summarize(old, p, step)
        result[label] = group_metrics(rows)
        if (p / "mechanics.npz").exists():
            result[label]["mechanics"] = mechanics(p, rows, ref)
        if label.startswith("smpl_"):
            groups[step] = trace
    if len(groups) >= 3:
        draw(root, {k: groups[k] for k in [3200, 3300, max(groups)]}, ref)
    (root / "comparison.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    for k, v in result.items():
        print(k, v["val_stationary"], v.get("mechanics", ""))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
