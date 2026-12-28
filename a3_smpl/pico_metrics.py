"""Compare recorded reference and simulated motion. No SDK or second policy run."""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from .pico import DT, root, validate
from .pico_sim import runtime

NAMES = (
    "left_wrist_m",
    "right_wrist_m",
    "pelvis_yaw_deg",
    "pelvis_pitch_deg",
    "height_m",
)


def angles(r):
    return np.rad2deg(
        [np.arctan2(r[1, 0], r[0, 0]), np.arcsin(np.clip(-r[2, 0], -1, 1))]
    )


def pairs(path):
    """Compare each current reference with the resulting post-step MuJoCo pose."""
    with np.load(path, allow_pickle=False) as z:
        rows = validate(z["windows"][:, 0])
        poses, segment = z["qpos"], z["segment"]
    model = mj.MjModel.from_xml_path(str(runtime.DEFAULT_LOOP_MJCF))
    data = mj.MjData(model)
    if poses.shape != (len(rows), model.nq) or segment.shape != (len(rows),):
        raise ValueError("Expected a recording made with the A3 089 demo")
    if not np.isfinite(poses).all():
        raise ValueError("Invalid qpos")
    values = np.empty((len(rows), len(NAMES), 2))
    for pair, row, pose in zip(values, rows, poses, strict=True):
        rotation = root(row[72:76]).as_matrix()
        joints = row[:72].reshape(24, 3) @ rotation.T
        data.qpos[:] = pose
        mj.mj_kinematics(model, data)
        pelvis = data.body("pelvis_link")
        for k, side in enumerate(("left", "right")):
            wrist = data.body(f"{side}_wrist_yaw_Link")
            pair[k] = joints[20 + k, 2] - joints[0, 2], wrist.xpos[2] - pelvis.xpos[2]
        pair[2:4, 0] = angles(rotation)
        pair[2:4, 1] = angles(pelvis.xmat.reshape(3, 3))
        pair[4] = joints[0, 2] - min(joints[10, 2], joints[11, 2]), pelvis.xpos[2]
    # A reset changes the origin. Compare each continuous interval independently.
    for block in np.split(values, np.flatnonzero(np.diff(segment)) + 1):
        block[:, 2] = np.unwrap(block[:, 2], axis=0, period=360)
        yield block


def summarize(block):
    result = {"frames": len(block), "seconds": round(len(block) * DT, 3)}
    for name, signals in zip(NAMES, block.transpose(1, 0, 2), strict=True):
        span = np.ptp(signals, axis=0)
        result[name] = {
            "reference_span": round(float(span[0]), 5),
            "robot_span": round(float(span[1]), 5),
            "r": round(float(np.corrcoef(signals.T)[0, 1]), 5)
            if len(block) >= 3 and min(span) > 1e-6
            else None,
        }
    return result


def plot(blocks, path):
    """Separate traces at recalibration boundaries. Do not publish file paths."""
    from matplotlib.figure import Figure

    from .pico_demo import output

    labels = [
        "Left wrist above pelvis (m)",
        "Right wrist above pelvis (m)",
        "Pelvis heading (deg)",
        "Pelvis pitch (deg)",
        "Pelvis height* (m)",
    ]
    fig = Figure(figsize=(11, 9), layout="constrained")
    axes = fig.subplots(len(labels), 1, sharex=True)
    offset = 0
    for block in blocks:
        t = (offset + np.arange(len(block))) * DT
        for i, ax in enumerate(axes):
            if offset:
                ax.axvline(t[0], lw=0.8, color="#819199", linestyle=":")
            ax.plot(t, block[:, i, 0], color="#007f83", lw=1.8, label="SMPL reference")
            ax.plot(t, block[:, i, 1], color="#c3491f", lw=1.2, label="A3 simulation")
        offset += len(block)
    for ax, label in zip(axes, labels, strict=True):
        ax.set_title(label, loc="left", size=11)
        ax.set_axisbelow(True)
        ax.grid(color="#dbe5ed", linewidth=0.6)
        ax.spines[:].set_visible(False)
    axes[0].legend(ncol=2, loc="lower right", bbox_to_anchor=(1, 1), frameon=False)
    axes[-1].set_xlabel(
        "Simulation time (s)    •    *Reference relative to the lower foot, A3 relative to the floor"
    )
    fig.suptitle("A3 Ultra 089   /   Motion tracking", weight="bold", size=16)
    with output(path).open("xb") as f:
        fig.savefig(f, format="png", dpi=145)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument(
        "--plot", type=Path, help="Write a new PNG (requires Matplotlib)"
    )
    args = parser.parse_args()
    blocks = list(pairs(args.recording.expanduser()))
    if args.plot:
        plot(blocks, args.plot)
    print(json.dumps([summarize(b) for b in blocks], indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
