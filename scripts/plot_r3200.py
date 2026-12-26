"""First post-resume reload and held-out SMPL replays against the step 3200 baseline."""

import csv
import json
import sys
from pathlib import Path

import numpy as np
from node33_curves import BLUE, GOLD, NAVY, TEAL, panel, plt, style


def memory(base):
    with (base / "monitor/resources.csv").open() as f:
        rows = list(csv.DictReader(f))
    events = []
    for p in sorted((base / "monitor").glob("loader.*.jsonl")):
        entries = [json.loads(line) for line in p.read_text().splitlines()]
        events.extend(entries[4:6])
    assert len(events) == 16
    start = min(r["time"] for r in events)
    end = max(r["time"] for r in events)
    dur = end - start
    x = np.array([float(row["unix"]) - start for row in rows])
    mem = np.array([float(row["available_gib"]) for row in rows])
    gpu = np.array(
        [np.mean([float(v) for v in row["busy_pct"].split()]) for row in rows]
    )
    mask = (x >= 0) & (x <= dur)
    fig, axes = plt.subplots(
        3,
        1,
        figsize=(11.5, 8.3),
        sharex=True,
        gridspec_kw={"height_ratios": [1, 1, 0.9]},
    )
    fig.subplots_adjust(left=0.088, right=0.96, bottom=0.102, top=0.83, hspace=0.47)
    fig.text(
        0.052,
        0.933,
        "节点 33  /  第 3,249 轮结束后换批",
        weight="bold",
        color=NAVY,
        fontsize=19,
    )
    fig.text(
        0.052,
        0.883,
        f"8 张卡分两组加载   ·   换批耗时 {dur:.1f} 秒   ·   主机可用内存最低 {mem[mask].min():.2f} GiB   ·   阴影为加载时段",
        fontsize=11,
    )
    for ax, name in zip(
        axes,
        [
            "主机可用内存  /  GiB",
            "八卡平均 GPU 忙碌率  /  %",
            "两组加载进程  /  数字为卡号",
        ],
        strict=True,
    ):
        panel(ax, name)
        ax.axvspan(0, dur, color="#eaf1fa", zorder=-3)
        ax.set_xlim(-75, dur + 85)
    axes[0].plot(x, mem, c=BLUE, lw=2.2)
    axes[0].set_ylim(mem[mask].min() - 1, mem[mask].max() + 1)
    axes[1].plot(x, gpu, c=TEAL, lw=1.7)
    axes[1].set_ylim(-5, 105)
    for a, b in zip(events[::2], events[1::2], strict=True):
        y = a["slot"]
        axes[2].barh(
            y,
            b["time"] - a["time"],
            left=a["time"] - start,
            color=[BLUE, TEAL][y],
            edgecolor="white",
            height=0.72,
        )
        axes[2].text(
            (a["time"] + b["time"]) / 2 - start,
            y,
            str(a["rank"]),
            color="white",
            ha="center",
            va="center",
            weight="bold",
        )
    axes[2].grid(False, axis="y")
    axes[2].set_yticks([0, 1], ["偶数卡", "奇数卡"])
    axes[2].set_xlabel("相对首次开始加载的时间（秒）", labelpad=9)
    fig.savefig(base / "reload.png", dpi=150)
    plt.close(fig)


def replay(base, dest):
    old = base.parent / "node33_check_20261221"
    full = np.load(old / "squat_heights.npz")
    trace = [np.load(d / "traces.npz") for d in [old / "smpl1", dest]]
    keys = sorted(
        [k for k in full.files if "__A359" in k or "__A492" in k],
        key=lambda k: (k.startswith("jog"), k),
    )
    assert len(keys) == 8
    fig, axes = plt.subplots(4, 2, figsize=(12, 10.5), sharey=True)
    fig.subplots_adjust(
        left=0.075, right=0.97, bottom=0.08, top=0.86, hspace=0.67, wspace=0.14
    )
    fig.text(
        0.042, 0.945, "留出演员  /  下蹲与起身", weight="bold", color=NAVY, fontsize=20
    )
    fig.text(
        0.042,
        0.904,
        "SMPL 输入，固定种子 0。横轴为秒，纵轴为相对地形的骨盆高度（米）。每条曲线截止于首次回合结束。",
        fontsize=11,
    )
    for ax, k in zip(axes.flat, keys, strict=True):
        name = "A492  跑动后下蹲" if k.startswith("jog") else f"A359  原地下蹲 {k[6:9]}"
        panel(ax, name + ("   镜像" if k.endswith("_M") else ""))
        ax.plot(
            np.arange(len(full[k])) / 50, full[k], color=BLUE, lw=1.6, label="参考动作"
        )
        for t, c, label in zip(
            trace, [GOLD, TEAL], ["第 3,200 轮", "第 3,300 轮"], strict=True
        ):
            a = t["frames"][:, t["keys"].tolist().index(k)]
            y = a[a[:, 2].astype(bool), 1] - (a[0, 0] - full[k][1])
            ax.plot(np.arange(1, len(y) + 1) / 50, y, color=c, lw=1.9, label=label)
        ax.set_xlim(0, len(full[k]) / 50)
        ax.set_ylim(0.24, 1.2)
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="lower center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, 0.012),
    )
    fig.savefig(base / "squat_3300.png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    style()
    folder = Path(sys.argv[1])
    memory(folder)
    if len(sys.argv) > 2:
        replay(folder, Path(sys.argv[2]))
