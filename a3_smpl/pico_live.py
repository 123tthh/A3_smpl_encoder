"""XRoboToolkit input, calibration and timestamp-driven lookahead. No robot transport."""

import sys
from collections import deque

import numpy as np
from scipy.spatial.transform import Rotation

from .pico import DT, MAX_GAP, SONIC, WINDOW, root, validate

PERIOD_NS = round(DT * 1e9)
GAP_NS = round(MAX_GAP * 1e9)


def body_clock(sdk):
    stamp = sdk.get_body_timestamp_ns()
    if stamp > 0:
        return stamp
    # Never use the headset heartbeat as evidence of fresh body tracking.
    return max(sdk.get_body_joints_timestamp(), default=0)


def read_body(sdk, last_stamp):
    if not sdk.is_body_data_available():
        return None
    # Read body and timestamp under separate SDK locks. Skip torn reads.
    stamp = body_clock(sdk)
    if stamp <= 0 or stamp == last_stamp:
        return None
    pose = np.asarray(sdk.get_body_joints_pose(), dtype=float)
    if stamp != body_clock(sdk):
        return None
    return stamp, pose


def interpolate(a, b, u):
    """Linear xyz/wrists, shortest-arc quaternion interpolation."""
    row = a + (b - a) * u
    r0 = root(a[72:76])
    delta = (r0.inv() * root(b[72:76])).as_rotvec()
    row[72:76] = np.roll((r0 * Rotation.from_rotvec(delta * u)).as_quat(), 1)
    return row


class BodyStream:
    def __init__(self):
        if str(SONIC) not in sys.path:
            sys.path.insert(0, str(SONIC))
        from gear_sonic.scripts import pico_pose_zmq_minimal as sender

        self.sender = sender
        self.fk = sender.HumanJointsFK()
        self.reset()

    def reset(self):
        self.stamp = self.last = self.calibration = self.start = None
        self.buffer = deque(maxlen=WINDOW)
        self.status = "Waiting for Full Body"

    def convert(self, pose):
        if pose.shape != (24, 7) or not np.isfinite(pose).all():
            raise ValueError("Expected finite XR body [24,7]")
        lengths = np.linalg.norm(pose[:, 3:], axis=1)
        if np.any(np.abs(lengths - 1) > 0.1):
            raise ValueError("Invalid XR quaternion")
        if not 0.08 < np.linalg.norm(pose[1, :3] - pose[2, :3]) < 0.55:
            raise ValueError("Check hip positions / units")
        aa, local, q = self.sender._compute_local_smpl_from_xrt(pose, self.fk)
        wrist = self.sender._compute_wrist_joint_pos(aa)[23:29]
        return validate(np.r_[local.ravel(), q, wrist][None])[0]

    def push(self, stamp, pose):
        if self.stamp is not None:
            if stamp == self.stamp:
                return []
            if stamp < self.stamp or stamp - self.stamp > GAP_NS:
                self.reset()
                raise ValueError("Body clock reset or gap >100 ms")
        try:
            row = self.convert(pose)
            rot = root(row[72:76])
            front = rot.as_matrix()[:, 0]
            yaw = np.arctan2(front[1], front[0])
            if self.calibration is None:
                # Require a steady upright start, including after an outage.
                if (
                    pose[15, 1] - pose[[7, 8], 1].mean() < 1.0
                    or rot.as_matrix()[2, 2] < 0.88
                ):
                    self.start = None
                    self.status = "Stand upright to calibrate"
                    return []
                if self.start is None or (self.start[1].inv() * rot).magnitude() > 0.12:
                    self.start = (stamp, rot)
                self.status = "Calibrating - hold still"
                self.stamp = stamp
                if stamp - self.start[0] < 500_000_000:
                    return []
                self.calibration = Rotation.from_euler("z", -yaw)
                self.next_stamp = stamp
                self.status = "Buffering 180 ms"
            aligned = self.calibration * rot
            # SONIC FK rotates about J[0], which is not the origin. Rotate this
            # offset to the training forward axis too, keeping all bone vectors.
            j = row[:72].reshape(24, 3)
            canonical = Rotation.from_euler("z", -np.pi / 2) * aligned
            j += canonical.inv().apply(self.fk.joints_rest[0]) - j[0]
            row[72:76] = np.roll(aligned.as_quat(), 1)
            if self.last is not None:
                jump = np.linalg.norm(j - self.last[:72].reshape(24, 3), axis=1).max()
                if (
                    jump > 0.35
                    or (root(self.last[72:76]).inv() * aligned).magnitude() > 0.6
                ):
                    raise ValueError("Tracking jump")
        except ValueError:
            self.reset()
            raise
        result = []
        while self.next_stamp <= stamp:
            if self.last is None:
                sample = row
            else:
                u = (self.next_stamp - self.stamp) / (stamp - self.stamp)
                sample = interpolate(self.last, row, u)
            self.buffer.append(sample)
            if len(self.buffer) == WINDOW:
                result.append(
                    (self.next_stamp - (WINDOW - 1) * PERIOD_NS, np.stack(self.buffer))
                )
                self.status = "LIVE  |  50 Hz  |  180 ms buffer"
            self.next_stamp += PERIOD_NS
        self.stamp, self.last = stamp, row
        return result
