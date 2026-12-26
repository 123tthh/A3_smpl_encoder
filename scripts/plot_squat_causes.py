"""Compare the motion targets with pre-reset simulation data from the same step."""

import csv
import sys
from pathlib import Path

import numpy as np
from node33_curves import BLUE, GOLD, NAVY, RED, TEAL, panel, plt, style


def plot(root, step):
    base = root / f"smpl_{step}" / "replay"
    d = np.load(base / "mechanics.npz")
    keys = d["keys"].tolist()
    with (base / "squat_results.csv").open() as f:
        rows = {r["key"]: r for r in csv.DictReader(f)}
    style()
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.8))
    fig.subplots_adjust(
        left=0.08, right=0.97, top=0.80, bottom=0.135, wspace=0.24, hspace=0.56
    )
    fig.text(
        0.045,
        0.925,
        f"第 {step:,} 轮    /    深蹲高度与跑动时的踝部误差",
        fontsize=20,
        weight="bold",
        color=NAVY,
    )
    fig.text(
        0.045,
        0.866,
        "上排展示 A359 原地下蹲 001 的首个周期。下排对齐每段跑动首次触发足部位置终止的时刻。",
        fontsize=11,
    )
    k = "squat_001__A359"
    n = min(int(rows[k]["valid_frames"]), 140)
    a = d["samples"][:n, keys.index(k)]
    soft = np.degrees(d["soft_limits"][0, 1, 1])
    t = np.arange(n) / 50
    for ax, title, targets, actual in [
        (axes[0, 0], "骨盆高度  /  cm", a[:, 28] * 100, a[:, 29] * 100),
        (
            axes[0, 1],
            "双膝平均屈曲  /  度",
            np.degrees(a[:, [1, 4]].mean(1)),
            np.degrees(a[:, [7, 10]].mean(1)),
        ),
    ]:
        panel(ax, title)
        ax.plot(t, targets, c=BLUE, lw=2.2, label="参考")
        ax.plot(t, actual, c=TEAL, lw=2.2, label="仿真")
        ax.set_xlabel("时间（秒）")
        ax.set_xlim(0, t[-1])
    axes[0, 0].legend(loc="lower left", frameon=False)
    axes[0, 1].axhline(soft, ls="--", color=RED, lw=1.4, label=f"软限位 {soft:.1f}°")
    axes[0, 1].legend(loc="lower center", frameon=False)
    segments = []
    for k, r in rows.items():
        if r["motion"] != "jog" or "foot_pos_xyz" not in r["stop_reason"]:
            continue
        v = int(r["valid_frames"])
        a = d["samples"][v - 15 : v + 1, keys.index(k)]
        res = a[:, 18:24].reshape(-1, 2, 3)
        j = np.argmax(np.linalg.norm(res[-1], axis=-1))
        segments.append(
            np.stack(
                [
                    a[:, 24 + j],
                    a[:, 26 + j],
                    np.abs(res[:, j, 2]),
                    np.linalg.norm(res[:, j, :2], axis=1),
                    np.linalg.norm(res[:, j], axis=1),
                ]
            )
            * 100
        )
    t = np.arange(-15, 1) * 20
    for ax, title, lines in [
        (
            axes[1, 0],
            f"触发侧踝部高度  /  cm   ·   {len(segments)} 段",
            [(0, BLUE, "参考"), (1, TEAL, "仿真")],
        ),
        (
            axes[1, 1],
            "触发侧踝部误差  /  cm",
            [(2, GOLD, "垂直"), (3, TEAL, "水平"), (4, NAVY, "三维")],
        ),
    ]:
        panel(ax, title)
        for index, c, label in lines:
            data = np.array(segments)[:, index]
            ax.plot(t, np.median(data, axis=0), color=c, lw=2.3, label=label)
            ax.fill_between(
                t, *np.percentile(data, [25, 75], axis=0), color=c, alpha=0.1
            )
        ax.set_xlim(-300, 0)
        ax.set_xlabel("距终止时刻（毫秒）")
        ax.legend(loc="upper left", frameon=False, ncol=len(lines))
        ax.set_ylim(0, 50 if ax == axes[1, 0] else 35)
    axes[1, 1].axhline(25, color=RED, ls="--", lw=1.4)
    fig.text(
        0.05,
        0.032,
        "下排为各时刻的中位数，阴影为四分位区间。右下红色虚线表示 25 cm 三维误差阈值，终止帧在仿真重置前读取。",
        fontsize=10,
    )
    fig.savefig(root / "causes.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    plot(Path(sys.argv[1]), int(sys.argv[2]))
