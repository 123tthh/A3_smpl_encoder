"""Read the event files without touching a running A3 job, export CSV, stats and a chart."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def load_events(folder, through):
    tb = EventAccumulator(str(folder), size_guidance={"scalars": 0}).Reload()
    series = {
        tag: {event.step: event.value for event in tb.Scalars(tag)}
        for tag in tb.Tags()["scalars"]
    }
    last = min(max(s) for s in series.values())
    if through and last < through:
        raise ValueError(f"only {last} complete iterations logged")
    t = np.arange(1, (through or last) + 1)
    values = {k: np.array([v[int(i)] for i in t]) for k, v in series.items()}
    return t, values


def summarize(t, v, out):
    with (out / "metrics.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["step", *v])
        writer.writerows(zip(t, *v.values()))
    stats = {}
    for name, values in v.items():
        stats[name] = {
            k: float(x)
            for k, x in {
                "first20": values[:20].mean(),
                "last20": values[-20:].mean(),
                "last": values[-1],
                "min": values.min(),
                "max": values.max(),
            }.items()
        }
    ratio = v["Value/ratio"]
    summary = {
        "through": int(t[-1]),
        "tags": len(v),
        "nonfinite": sum(int((~np.isfinite(x)).sum()) for x in v.values()),
        "ratio_deviation_over_0.01": [
            [int(i), float(x)] for i, x in zip(t, ratio) if abs(x - 1) > 0.01
        ],
        "metrics": stats,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))


def draw(t, v, out, node=None, train_clips=None, steps_per_iteration=None):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import font_manager
    from matplotlib import pyplot as plt
    from matplotlib.font_manager import FontProperties
    from matplotlib.ticker import MaxNLocator

    for kind in ["Regular", "Bold"]:
        p = Path(f"/usr/share/fonts/opentype/noto/NotoSansCJK-{kind}.ttc")
        if p.exists():
            font_manager.fontManager.addfont(str(p))
            plt.rcParams["font.family"] = FontProperties(fname=str(p)).get_name()
    navy = "#172f4a"
    teal = "#007e79"
    blue = "#2762be"
    amber = "#c05619"
    grey = "#536b81"
    plt.rcParams.update(
        {
            "axes.unicode_minus": False,
            "font.size": 10,
            "text.color": navy,
            "axes.labelcolor": navy,
            "axes.titlecolor": navy,
            "xtick.color": grey,
            "ytick.color": grey,
        }
    )
    fig, axes = plt.subplots(3, 2, figsize=(13.6, 10.6), dpi=145)
    fig.subplots_adjust(
        left=0.078, right=0.965, top=0.856, bottom=0.091, hspace=0.73, wspace=0.22
    )
    fig.text(0.04, 0.95, "A3 Ultra   /   八卡联合训练", fontsize=21, weight="bold")
    caption = [f"第 1–{t[-1]} 轮"]
    if node:
        caption.insert(0, f"节点 {node}")
    if steps_per_iteration:
        caption.append(f"每轮 {steps_per_iteration:,} 个仿真步")
    if train_clips:
        caption.append(f"训练集 {train_clips:,} 段动作")
    fig.text(
        0.04,
        0.91,
        "    ·    ".join(caption),
        fontsize=12,
        color=grey,
    )
    for ax in axes.flat:
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.grid(axis="y", color="#e3ebf2", lw=0.85)
        ax.tick_params(length=0, pad=5)
        ax.set_axisbelow(True)
        ax.set_xlim(1, t[-1])
        ax.xaxis.set_major_locator(MaxNLocator(5, integer=True))

    def title(ax, s):
        ax.set_title(s, loc="left", pad=10, fontsize=12, weight="bold")

    def smooth(ax, y, c):
        ax.plot(t, y, color=c, lw=0.95, alpha=0.26)
        ax.plot(t[9:], np.convolve(y, np.ones(10) / 10, "valid"), color=c, lw=2)

    ax = axes[0, 0]
    title(ax, "加权 PPO 损失与熵项")
    ax.plot(t, v["Loss/weighted_ppo_loss_avg"], lw=2, color=blue, label="加权 PPO")
    ax.plot(
        t, -0.01 * v["Loss/entropy_avg"], ls="--", lw=1.5, color=amber, label="熵项贡献"
    )
    ax.legend(loc="upper right", frameon=False)
    ax = axes[0, 1]
    title(ax, "价值网络损失")
    smooth(ax, v["Loss/value_avg"], teal)
    ax.set_ylim(bottom=0)
    ax = axes[1, 0]
    title(ax, "人体与机器人编码的对齐损失")
    ax.plot(t, v["Loss/aux_g1_smpl_latent_avg"], lw=1.8, color=blue, label="直接对齐")
    ax.plot(
        t,
        v["Loss/aux_reencoded_smpl_g1_latent_avg"],
        lw=1.5,
        ls="--",
        color=amber,
        label="循环一致性",
    )
    ax.set_yscale("log")
    ax.legend(loc="lower right", frameon=False)
    ax = axes[1, 1]
    title(ax, "策略概率比的批次均值")
    ax.axhline(1, color=teal, ls="--")
    ax.plot(t, v["Value/ratio"], color=blue, lw=1.3)
    peak = np.argmax(v["Value/ratio"])
    ax.scatter(t[peak], v["Value/ratio"][peak], color=amber, zorder=5, s=24)
    ax.annotate(
        f"第 {t[peak]} 轮   {v['Value/ratio'][peak]:.3f}",
        (t[peak], v["Value/ratio"][peak]),
        xytext=(8, -4),
        textcoords="offset points",
        color=amber,
    )
    ax.margins(y=0.13)
    ax = axes[2, 0]
    title(ax, "平均回合时长（秒）")
    smooth(ax, v["Objective/length"] * 0.02, teal)
    ax.set_ylim(0, max(0.30, v["Objective/length"].max() * 0.022))
    ax = axes[2, 1]
    title(ax, "刚体位置跟踪误差（厘米）")
    smooth(ax, v["Env/Metrics/motion/error_body_pos"] * 100, blue)
    ax.set_ylim(0, max(14, v["Env/Metrics/motion/error_body_pos"].max() * 110))
    fig.text(
        0.04,
        0.025,
        "横轴为 PPO 轮次。浅色细线为单轮值，同色粗线为最近 10 轮均值。对齐损失使用对数轴。图中为训练期统计。",
        fontsize=10,
        color=grey,
    )
    fig.savefig(out / "training.png")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("events", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--through", type=int)
    parser.add_argument("--node")
    parser.add_argument("--train-clips", type=int)
    parser.add_argument("--steps-per-iteration", type=int)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    steps, metrics = load_events(args.events, args.through)
    summarize(steps, metrics, args.output)
    draw(steps, metrics, args.output, args.node, args.train_clips, args.steps_per_iteration)
