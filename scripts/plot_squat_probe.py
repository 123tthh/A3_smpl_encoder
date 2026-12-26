"""Visualize fixed-window diagnostics and the SMPL vs robot squat control."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from node33_curves import BLUE, GOLD, NAVY, TEAL, panel, plt, style


def plot(base):
    style()
    d = [
        v
        for v in json.loads((base / "smpl1/latent_probe.json").read_text())
        if v["group"] == "all"
    ]
    x = [v["step"] for v in d]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.2))
    fig.subplots_adjust(
        left=0.083, right=0.962, bottom=0.13, top=0.82, wspace=0.25, hspace=0.67
    )
    fig.text(
        0.04,
        0.931,
        "A3 Ultra   /   下蹲编码诊断",
        color=NAVY,
        fontsize=21,
        weight="bold",
    )
    fig.text(
        0.04,
        0.88,
        f"五个检查点复用同一组输入    ·    {d[-1]['n']:,} 个有效观测    ·    32 段下蹲动作    ·    每次观察未来 10 帧",
        color="#496077",
        fontsize=11,
    )
    for ax, title, curves in [
        (axes[0, 0], "量化前编码的均方误差", [("mse", "直接对齐", BLUE)]),
        (
            axes[0, 1],
            "编码各维方差均值的平方根",
            [("smpl_std", "SMPL", TEAL), ("g1_std", "机器人", GOLD)],
        ),
        (
            axes[1, 0],
            "按两侧编码方差之和归一化的误差",
            [("normalized_mse", "相对误差", BLUE)],
        ),
        (axes[1, 1], "两侧编码去均值后的相关性", [("centered_corr", "相关性", TEAL)]),
    ]:
        panel(ax, title)
        ax.set_xticks([100, 1000, 2000, 3200])
        ax.set_xlim(-15, 3400)
        for k, name, col in curves:
            y = np.array([a[k] for a in d])
            ax.plot(x, y, "o-", color=col, lw=1.85, ms=5, label=name)
            if len(curves) == 1:
                for j in (0, -1):
                    ax.annotate(
                        f"{y[j]:.3g}",
                        (x[j], y[j]),
                        xytext=(0 if j == 0 else -12, 14 if j == 0 else 10),
                        textcoords="offset points",
                        ha="left" if j == 0 else "right",
                        color=col,
                    )
        if len(curves) > 1:
            ax.legend(loc="lower right", frameon=False)
        if ax == axes[1, 1]:
            ax.set_ylim(0.68, 1.051)
        else:
            ax.set_ylim(0, ax.get_ylim()[1] * 1.18)
    fig.text(
        0.04,
        0.042,
        "横轴为检查点轮次。输入来自第 3,200 轮策略在仿真中的有效帧，各帧等权。图中没有第 32 轮检查点，无法直接检验当轮表示。",
        fontsize=10,
        color="#496077",
    )
    fig.savefig(base / "alignment.png", dpi=135)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.9), sharey=True)
    fig.subplots_adjust(left=0.08, right=0.968, bottom=0.19, top=0.735, wspace=0.15)
    fig.text(
        0.04, 0.905, "下蹲深度   /   目标与实际下降幅度", fontsize=20, weight="bold"
    )
    fig.text(
        0.04,
        0.83,
        "第 3,200 轮    ·    每个点代表一段原地下蹲，包含镜像。虚线表示完全达到目标深度，浅色区域为达到目标的 80% 及以上。",
        color="#496077",
    )
    for ax, name, title in zip(
        axes, ("smpl1", "g1"), ("SMPL 编码器", "机器人编码器"), strict=True
    ):
        panel(ax, title)
        with (base / name / "squat_results.csv").open() as f:
            rows = [r for r in csv.DictReader(f) if r["motion"] == "stationary"]
        xx = np.arange(43, 77)
        ax.fill_between(xx, 0.8 * xx, xx, color="#e2f3ef")
        ax.plot(xx, xx, "--", color="#778795", lw=1.1)
        for split, c, label in [
            ("train", BLUE, "训练 18 段"),
            ("val", GOLD, "留出 6 段"),
        ]:
            a = [r for r in rows if r["split"] == split]
            ax.scatter(
                [float(r["target_drop_cm"]) for r in a],
                [float(r["actual_drop_cm"]) for r in a],
                color=c,
                s=44,
                edgecolor="white",
                linewidth=0.6,
                alpha=0.88,
                label=label,
            )
        ax.set_xlim(44, 75)
        ax.set_ylim(32, 76)
        ax.set_xlabel("目标下降幅度（厘米）")
        ax.legend(frameon=False, loc="upper left")
    axes[0].set_ylabel("有效帧内实际下降幅度（厘米）")
    fig.text(
        0.04,
        0.041,
        "目标取完整参考轨迹的起始高度减最低高度。实际幅度截止首次终止，不包含重置后动作。深度达到 80% 是本次诊断参考线。",
        color="#496077",
        fontsize=10,
    )
    fig.savefig(base / "depth.png", dpi=135)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    plot(p.parse_args().folder)
