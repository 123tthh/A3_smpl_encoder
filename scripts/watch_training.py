"""Export a consistent prefix of the resumed run and audit recurring motion loads."""

import csv
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from check_r3200 import check
from node33_curves import BLUE, GOLD, NAVY, RED, TEAL, panel, plt, style
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def training(root):
    stats = check(root)
    tb = EventAccumulator(
        str(root / "tensorboard"), size_guidance={"scalars": 0}
    ).Reload()
    steps = np.arange(3201, stats["last"] + 1)
    series = {
        tag: np.array([x.value for x in tb.Scalars(tag)[: len(steps)]])
        for tag in tb.Tags()["scalars"]
    }
    times = [x.wall_time for x in tb.Scalars("Train/fps")[: len(steps)]]
    with (root / "metrics.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(["step", "unix", *series])
        w.writerows(zip(steps, times, *series.values(), strict=True))
    cfg = [
        ("Objective/rewards", "平均回合奖励", 1),
        ("Objective/length", "平均回合时长  /  秒", 0.02),
        ("Env/Metrics/motion/error_body_pos", "刚体位置误差  /  cm", 100),
        ("Terminations/foot_pos_xyz", "各环境最近回合的足部位置终止比例", 1),
        ("Loss/aux_g1_smpl_latent_avg", "SMPL 编码直接对齐损失 ×1000", 1000),
        ("Loss/aux_reencoded_smpl_g1_latent_avg", "重编码对齐损失 ×1000", 1000),
        ("Rewards/deep_squat_height", "深蹲高度奖励  /  全体回合均值 ×1000", 1000),
        ("Train/fps", "采集与学习吞吐  /  万步每秒", 0.0001),
    ]
    style()
    fig, axes = plt.subplots(4, 2, figsize=(13, 11))
    fig.subplots_adjust(
        left=0.075, right=0.976, top=0.846, bottom=0.08, wspace=0.21, hspace=0.59
    )
    fig.text(
        0.04,
        0.943,
        "A3 Ultra     /     八卡恢复训练",
        fontsize=19,
        weight="bold",
        color=NAVY,
    )
    fig.text(
        0.04,
        0.904,
        f"第 3,201–{steps[-1]:,} 轮    ·    浅线为逐轮值，深线为近 10 轮均值，虚线标出换批后的第一轮。",
        fontsize=11,
    )
    stats["windows"] = {}
    for ax, (key, title, fac), c in zip(
        axes.flat, cfg, [TEAL, TEAL, BLUE, BLUE, GOLD, GOLD, TEAL, BLUE], strict=True
    ):
        panel(ax, title)
        y = series[key] * fac
        stats["windows"][key] = [
            float(a.mean()) for a in [series[key][:40], series[key][-40:]]
        ]
        ax.plot(steps, y, color=c, alpha=0.29, lw=0.96)
        ax.plot(
            steps[9:], np.convolve(y, np.ones(10) / 10, mode="valid"), color=c, lw=2
        )
        for x in range(3250, int(steps[-1]) + 1, 250):
            ax.axvline(x, color=RED, ls="--", lw=1)
        ax.set_xlim(3200, steps[-1])
    fig.text(
        0.04,
        0.023,
        "横轴为训练轮次。回合统计混合所有动作和两条输入分支。吞吐不含换批等待，首轮包含跨卡同步。",
        fontsize=10,
    )
    fig.savefig(root / "training.png", dpi=145)
    plt.close(fig)
    stats["utc"] = datetime.fromtimestamp(times[-1], UTC).isoformat()
    stats["sim_steps"] = int(steps[-1]) * 2359296
    return stats


def resources(root, stats):
    m = root / "monitor"
    records = list(csv.DictReader((m / "resources.csv").open()))
    t = np.array([float(r["unix"]) for r in records])
    h = np.array([float(r["available_gib"]) for r in records])
    g = np.array([list(map(float, r["gpu_mib"].split())) for r in records])
    assert g.shape == (len(t), 8)
    logs = [
        [json.loads(x) for x in f.read_text().splitlines() if x]
        for f in sorted(m.glob("loader.*.jsonl"))
    ]
    assert len(logs) == 8
    events = [[r for r in rows if r["event"] == "end"] for rows in logs]
    sections = []
    for i, block in enumerate(zip(*events)):
        start = min(r["time"] - r["duration"] for r in block)
        end = max(r["time"] for r in block)
        assert sorted(r["rank"] for r in block) == list(range(8))
        label = (
            ["初始化", "恢复采样"][i] if i < 2 else f"第 {3249 + 250 * (i - 2):,} 轮后"
        )
        if i >= 2:
            stats["complete_batches"][i].update(
                before=float(h[t < start][-1]),
                after=float(np.median(h[(t > end + 10) & (t <= end + 30)])),
                begin_utc=datetime.fromtimestamp(start, UTC).isoformat(),
                max_share_error=max(abs(r["share"] - 0.05) for r in block),
            )
        sections.append((start, end, label))
    style()
    fig, axes = plt.subplots(
        3, 1, figsize=(12, 8.6), gridspec_kw={"height_ratios": [1.1, 1, 1]}
    )
    fig.subplots_adjust(left=0.08, right=0.97, top=0.83, bottom=0.08, hspace=0.58)
    fig.text(
        0.04,
        0.935,
        "节点 33    /    主机内存与换批",
        fontsize=20,
        weight="bold",
        color=NAVY,
    )
    fig.text(
        0.04,
        0.887,
        "蓝色阴影标出动作加载。上图包含初始化。下图将训练中的两次定期换批按开始时刻对齐。",
        fontsize=11,
    )
    for ax, y, title, c in zip(
        axes[:2],
        [h, g.mean(1) / 1024],
        ["主机可用内存  /  GiB", "八卡平均显存占用  /  GiB"],
        [BLUE, TEAL],
        strict=True,
    ):
        panel(ax, title)
        ax.plot((t - t[0]) / 60, y, color=c, lw=1.75)
        ax.set_xlim(0, (t[-1] - t[0]) / 60)
        for a, b, _ in sections:
            ax.axvspan((a - t[0]) / 60, (b - t[0]) / 60, color="#dce9f8", alpha=0.76)
        ax.set_xlabel("监控开始后的分钟数")
    ax = axes[2]
    panel(ax, "训练中换批时的主机可用内存  /  GiB")
    for (a, b, name), c in zip(sections[2:], [BLUE, GOLD]):
        use = (t >= a - 30) & (t <= b + 32)
        ax.plot(t[use] - a, h[use], color=c, lw=1.95, label=name)
        ax.axvline(b - a, ls=":", color=c, lw=1.3)
    ax.legend(loc="lower center", bbox_to_anchor=(0.8, 1.01), ncol=2, frameon=False)
    ax.set_xlabel("相对加载起点的秒数，点线为加载结束")
    fig.savefig(root / "memory.png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    results = training(folder)
    resources(folder, results)
    (folder / "summary.json").write_text(json.dumps(results, indent=2))
    print(results["last"], results["complete_batches"], results["windows"])
