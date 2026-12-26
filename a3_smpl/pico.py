"""50 Hz SONIC references. A row is local SMPL xyz (72), root wxyz (4), wrists (6)."""

import os
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

DT = 0.02
WINDOW = 10
MAX_GAP = 0.1
DATA = Path(os.environ.get("A3_DATA_ROOT", "data/episodes")).expanduser().resolve()
ROOT = Path(__file__).resolve().parents[1]
SONIC = ROOT / "third_party/sonic_for_a3"
SHARE = ROOT / "weights"
COLS = [
    "timestamp",
    "teleop.smpl_joints",
    "teleop.body_quat_w",
    "teleop.left_wrist_joints",
    "teleop.right_wrist_joints",
]


def episode(task):
    paths = sorted((DATA / "data").glob(f"{task}*/*/data/chunk-*/episode_*.parquet"))
    if not paths:
        raise FileNotFoundError(f"No {task} episodes under {DATA}")
    return paths[0]


def parquet(path):
    import pyarrow.parquet as pq

    table = pq.read_table(path, columns=COLS)
    t, j, q, left, right = [np.asarray(table[k].to_pylist(), dtype=float) for k in COLS]
    t = t.reshape(-1)
    if not np.isfinite(t).all() or not np.allclose(np.diff(t), DT, atol=1e-5):
        raise ValueError("Expected uninterrupted 50 Hz episode timestamps")
    wrist = np.stack([left, right], axis=-1).reshape(len(j), 6)
    return validate(np.column_stack([j, q, wrist]))


def validate(rows):
    rows = np.asarray(rows, dtype=np.float64)
    if (
        rows.ndim != 2
        or rows.shape[1] != 82
        or not len(rows)
        or not np.isfinite(rows).all()
    ):
        raise ValueError("Expected finite [N,82] references")
    if np.max(np.abs(np.linalg.norm(rows[:, 72:76], axis=1) - 1)) > 0.05:
        raise ValueError("Invalid root quaternion")
    if np.max(abs(rows[:, :72])) > 2 or np.max(abs(rows[:, 76:])) > 7:
        raise ValueError("Check xyz in metres and wrists in radians")
    return rows


def root(q):
    return Rotation.from_quat(np.roll(q, -1, axis=-1))


def align_heading(rows):
    """Remove only initial world yaw. Local FK positions already include the SMPL offset."""
    out = rows.copy()
    r = root(rows[:, 72:76])
    fwd = r[0].as_matrix()[:, 0]
    aligned = Rotation.from_euler("z", -np.arctan2(fwd[1], fwd[0])) * r
    out[:, 72:76] = np.roll(aligned.as_quat(), 1, axis=1)
    return out


def features(window, pelvis):
    if window.shape != (WINDOW, 82):
        raise ValueError("Need 10 consecutive reference rows")
    rel = root(pelvis).inv().as_matrix() @ root(window[:, 72:76]).as_matrix()
    return np.concatenate(
        [window[:, :72].ravel(), rel[:, :, :2].ravel(), window[:, 76:].ravel()]
    ).astype(np.float32)


def windows(rows):
    rows = align_heading(validate(rows))
    padded = np.pad(rows, ((0, WINDOW - 1), (0, 0)), mode="edge")
    for i in range(len(rows)):
        yield padded[i : i + WINDOW]
