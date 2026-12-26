"""Offline SMPL/089 comparison from a packed pilot. No simulator or control interface."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np

from a3_smpl.rt_quality import fk, paired_paths


def replay(lib, dest):
    dest.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(s) for s in (lib / "manifest.jsonl").read_text().splitlines()]
    for row in rows:
        key = row["key"]
        if key not in [
            "squat_001__A359",
            "squat_002__A362",
            "item_pick_up_crouch_walk_R_003__A412",
            "kneeling_start_R_003__A408",
            "dancecards1_CD_injured_L_leg_001__A006",
            "jog_in_place_increasing_speed_back_up_squat_R_001__A492",
            "reaching_far_001__A034",
        ]:
            continue
        base = lib / row["split"]
        r = joblib.load(base / "robot" / (key + ".pkl"))[key]
        h = joblib.load(base / "smpl" / (key + ".pkl"))
        p, g, v = fk(r)
        support = (
            (g[1:] <= 0.02) & (g[:-1] <= 0.02) & (np.abs(np.diff(g, axis=0)) < 0.004)
        )
        wh, wr = paired_paths(r, h, p, "wrist")
        kh, kr = paired_paths(r, h, p, "knee")
        ah, ar = paired_paths(r, h, p, "ankle")
        np.savez_compressed(
            dest / (key + ".npz"),
            root=r["root_trans_offset"],
            trans=h["transl"],
            ground=g,
            slip=np.where(support, v, np.nan),
            wh=wh,
            wr=wr,
            kh=kh,
            kr=kr,
            ah=ah,
            ar=ar,
        )


def plot(dest):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for path in sorted(dest.glob("*.npz")):
        data = np.load(path)
        z = data["root"][:, 2]
        h = data["trans"][:, 1]
        t = np.arange(len(z)) / 50
        fig, axes = plt.subplots(
            4, 1, figsize=(10, 6.7), sharex=True, layout="constrained"
        )
        for ax in axes:
            ax.spines[["right", "top"]].set_visible(False)
            ax.grid(alpha=0.2)
        axes[0].plot(
            t,
            h - np.median(h - z),
            color="#777777",
            ls="--",
            label="SMPL Y (offset aligned)",
        )
        axes[0].plot(t, z, color="#00445c", label="A3 Z")
        axes[0].set_ylabel("Root (m)")
        axes[0].legend(ncol=2, fontsize=8)
        for i, side, c in [(0, "Left", "#12726d"), (1, "Right", "#c8522c")]:
            axes[1].plot(t, data["wh"][:, i, 2], ls="--", color=c, alpha=0.65)
            axes[1].plot(t, data["wr"][:, i, 2], color=c, label=side)
            axes[2].plot(t, 1000 * data["ground"][:, i], color=c)
            axes[3].plot(t[:-1], data["slip"][:, i], color=c)
        axes[1].legend(ncol=2, fontsize=8)
        axes[1].set_ylabel("Wrist − root (m)")
        axes[2].set_ylabel("Sole (mm)")
        axes[3].set_ylabel("Slip (m/s)")
        axes[3].set_xlabel("Time (s)")
        axes[3].axhline(0.2, color="#767676", lw=0.8, ls=":")
        axes[0].set_title(
            path.stem + "    /    50 Hz    •    Dashed curves show SMPL", loc="left"
        )
        fig.savefig(path.with_suffix(".png"), dpi=120)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dest", type=Path)
    parser.add_argument("--lib", type=Path)
    args = parser.parse_args()
    if args.lib:
        replay(args.lib, args.dest)
    else:
        plot(args.dest)
