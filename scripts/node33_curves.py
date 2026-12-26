"""Plot SONIC raw scalar histories and the paired-latent loss around resampling."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.ticker import MaxNLocator

NAVY, BLUE, TEAL, GOLD, RED = "#183248", "#2857b7", "#00766a", "#bc600e", "#bc3a42"


def style():
    p = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    if p.exists():
        font_manager.fontManager.addfont(str(p))
        plt.rcParams["font.family"] = font_manager.FontProperties(
            fname=str(p)
        ).get_name()
    plt.rcParams.update(
        {
            "axes.unicode_minus": False,
            "text.color": NAVY,
            "axes.labelcolor": NAVY,
            "xtick.color": "#496077",
            "ytick.color": "#496077",
            "font.size": 10,
        }
    )


def panel(ax, title):
    ax.set_title(title, loc="left", pad=11, fontsize=13, fontweight="bold")
    ax.grid(axis="y", color="#dee6eb", lw=0.8)
    ax.tick_params(length=0, pad=6)
    ax.spines[:].set_visible(False)
    ax.xaxis.set_major_locator(MaxNLocator(6, integer=True))


def draw(folder):
    style()
    with (folder / "metrics.csv").open() as stream:
        data = list(csv.DictReader(stream))

    def get(k):
        return np.array([float(r[k]) for r in data])

    t = get("step").astype(int)
    z = get("Loss/aux_g1_smpl_latent_avg")
    cycle = get("Loss/aux_reencoded_smpl_g1_latent_avg")
    val = get("Loss/value_avg")
    ix = np.arange(249, len(t), 250)
    fig, axs = plt.subplots(3, 2, figsize=(14, 11.5))
    fig.subplots_adjust(
        top=0.865, bottom=0.091, left=0.075, right=0.968, hspace=0.67, wspace=0.21
    )
    fig.text(0.04, 0.946, "A3 Ultra   /   八卡联合训练记录", fontsize=22, weight="bold")
    fig.text(
        0.04,
        0.909,
        f"节点 33    ·    第 1–{t[-1]:,} 轮    ·    98,304 个仿真环境    ·    末次检查点为第 3,200 轮",
        fontsize=12,
        color="#496077",
    )
    for ax in axs.flat:
        ax.set_xlim(1, t[-1])
        for x in t[ix]:
            ax.axvline(x, c="#e1e8f0", lw=0.7, zorder=-5)
    ax = axs[0, 0]
    panel(ax, "直接对齐与循环一致性损失   /   全程")
    ax.plot(t, z, c=BLUE, lw=1.25, label="直接对齐")
    ax.plot(t, cycle, c=GOLD, lw=1.05, label="循环一致性")
    ax.scatter(t[ix], z[ix], s=14, c=BLUE, zorder=4)
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, loc="lower right", ncol=2)
    ax = axs[0, 1]
    panel(ax, "首次换批前   /   对数纵轴")
    ax.set_xlim(1, 249)
    ax.semilogy(t[:249], z[:249], c=BLUE, lw=1.8)
    ax.semilogy(t[:249], cycle[:249], c=GOLD, lw=1.4, ls="--")
    i = z.argmin()
    ax.scatter(t[i], z[i], c=RED, s=21, zorder=5)
    ax.annotate(
        f"第 {i + 1} 轮   {z[i]:.2e}",
        xy=(t[i], z[i]),
        xytext=(40, 25),
        textcoords="offset points",
        color=RED,
        arrowprops={"arrowstyle": "-", "color": RED},
    )
    for ax, k, scale, title, c in [
        (axs[1, 0], "Objective/rewards", 1, "平均回合奖励", TEAL),
        (axs[1, 1], "Objective/length", 0.02, "平均回合时长   /   秒", BLUE),
        (
            axs[2, 0],
            "Env/Metrics/motion/error_body_pos",
            100,
            "刚体位置跟踪误差   /   厘米",
            TEAL,
        ),
    ]:
        panel(ax, title)
        y = get(k) * scale
        ax.plot(t, y, c=c, alpha=0.28, lw=0.6)
        ax.plot(t[49:], np.convolve(y, np.ones(50) / 50, mode="valid"), c=c, lw=1.9)
        ax.text(
            0.985,
            0.90,
            f"末 100 轮平均   {y[-100:].mean():.2f}",
            ha="right",
            transform=ax.transAxes,
            color=c,
            bbox={"fc": "white", "ec": "none", "alpha": 0.86},
        )
    ax = axs[2, 1]
    panel(ax, "价值损失   /   对数纵轴")
    ax.semilogy(t, val, c=BLUE, alpha=0.85, lw=0.8)
    j = val.argmax()
    ax.scatter(t[j], val[j], c=RED, s=22)
    ax.annotate(
        f"第 {t[j]} 轮   {val[j]:,.0f}",
        (t[j], val[j]),
        xytext=(15, -9),
        textcoords="offset points",
        color=RED,
    )
    fig.text(
        0.04,
        0.025,
        "横轴为 PPO 轮次。竖线标记每 250 轮换批，浅线为逐轮观测，粗线为 50 轮滑动平均。奖励、回合时长和位置误差均为训练集总体指标。",
        color="#496077",
    )
    fig.savefig(folder / "overview.png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    draw(p.parse_args().folder)
