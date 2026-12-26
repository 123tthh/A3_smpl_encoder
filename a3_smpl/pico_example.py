"""Synthetic shoulder raises for an offline closed-loop demo, without user data."""

import numpy as np

from .pico import DT, validate


def example_rows():
    # The simulator adds the pinned SONIC checkout to the module path.
    from gear_sonic.scripts.pico_pose_zmq_minimal import HumanJointsFK

    fk = HumanJointsFK()
    rows = []
    for t in np.arange(0, 6, DT):
        # Three smooth two-second movements: left, right, both. SMPL uses
        # Y up and +X to the person's left. Keep neutral wrists and root.
        lift = np.sin(np.pi * t / 2) ** 2
        left = lift if t < 2 or t >= 4 else 0.0
        right = lift if t >= 2 else 0.0
        pose = np.zeros((21, 3))
        pose[15, 2] = -1.15 + 1.45 * left
        pose[16, 2] = 1.15 - 1.45 * right
        pose[17, 1], pose[18, 1] = -0.35, 0.35
        joints = fk.compute(pose, [np.pi / 2, 0, 0])
        # Inverse of the canonical -90 degree heading, preserving the FK offset.
        local = joints[:, [1, 0, 2]] * [-1, 1, 1]
        rows.append(np.r_[local.ravel(), 1.0, np.zeros(9)])
    return validate(rows)
