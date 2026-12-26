"""Offline 089 forward kinematics. Distances in metres, angles in radians."""

import itertools
import json
import xml.etree.ElementTree as ET

import joblib
import numpy as np
from gear_sonic.data_process.convert_soma_csv_to_motion_lib import A3_29D_SPEC
from scipy.spatial.transform import Rotation

from .pack import actor_split, align, bvh_timing, load_a3_flat_csv, validate_smpl
from .rt_jobs import ROOT, paths

URDF = (
    ROOT
    / "third_party/sonic_for_a3/gear_sonic/data/assets/robot_description/urdf/a3/a3_089_rigid_foot.urdf"
)
TREE = ET.parse(URDF)
NAMES = [A3_29D_SPEC["joint_names"][i] for i in A3_29D_SPEC["dof_output_indices"]]
SIDES = ("left", "right")
HOLDOUT = {"A359", "A492"}


def split_for(key):
    actor, split = actor_split(key)
    return actor, "val" if actor in HOLDOUT else split


def vec(x):
    return np.fromstring(x, sep=" ")


def origin(node):
    o = node.find("origin")
    return vec(o.get("xyz")), Rotation.from_euler("xyz", vec(o.get("rpy"))).as_matrix()


def model():
    chain = []
    limits = []
    for name in NAMES:
        j = TREE.find(f"joint[@name='{name}']")
        chain.append(
            (
                j.find("parent").get("link"),
                j.find("child").get("link"),
                *origin(j),
                vec(j.find("axis").get("xyz")),
            )
        )
        limits.append([float(j.find("limit").get(s)) for s in ("lower", "upper")])
    return chain, np.array(limits)


CHAIN, LIMITS = model()
ULTRA = LIMITS.copy()
for side, col, value in [("left", 1, 1.48353), ("right", 0, -1.48353)]:
    ULTRA[NAMES.index(side + "_hip_roll_joint"), col] = value
    ULTRA[NAMES.index(side + "_knee_joint"), 1] = 2.53073


def foot_geometry(side):
    points, radii = [], []
    for c in TREE.findall(f"link[@name='{side}_ankle_roll_Link']/collision"):
        pos, rot = origin(c)
        geo = c.find("geometry")[0]
        if geo.tag == "capsule":
            offsets = np.array([[0, 0, -1], [0, 0, 1]]) * float(geo.get("length")) / 2
            r = float(geo.get("radius"))
        elif geo.tag == "box":
            offsets = (
                np.array(list(itertools.product([-1, 1], repeat=3)))
                * vec(geo.get("size"))
                / 2
            )
            r = 0
        else:
            raise ValueError(geo.tag)
        points.extend(pos + offsets @ rot.T)
        radii.extend([r] * len(offsets))
    return np.array(points), np.array(radii)


FEET = {s: foot_geometry(s) for s in SIDES}


def fk(robot):
    p = {"pelvis_link": robot["root_trans_offset"]}
    rot = {"pelvis_link": Rotation.from_quat(robot["root_rot"]).as_matrix()}
    for i, (parent, child, offset, base, axis) in enumerate(CHAIN):
        p[child] = p[parent] + rot[parent] @ offset
        rot[child] = (
            rot[parent]
            @ base
            @ Rotation.from_rotvec(robot["dof"][:, i, None] * axis).as_matrix()
        )
    ground, speeds = [], []
    for s in SIDES:
        name = s + "_ankle_roll_Link"
        points, radii = FEET[s]
        world = p[name][:, None] + points @ rot[name].transpose(0, 2, 1)
        height = world[:, :, 2] - radii
        z = height.min(1)
        ground.append(z)
        # Track the same material point across the interval, including capsule rotation.
        idx = height[:-1].argmin(1)
        t = np.arange(len(idx))
        v = world[t + 1, idx] - world[t, idx]
        down = -radii[idx, None] * rot[name][:-1, 2]
        v += (rot[name][1:] @ down[:, :, None])[:, :, 0]
        speeds.append(np.linalg.norm(v[:, :2], axis=1) * 50)
    return p, np.stack(ground, 1), np.stack(speeds, 1)


def corr(a, b):
    a = a.ravel() - np.mean(a)
    b = b.ravel() - np.mean(b)
    d = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / d) if d > 1e-8 else None


def excess(q, limits):
    return np.maximum(0, np.maximum(limits[:, 0] - q, q - limits[:, 1]))


def paired_paths(robot, human, p, part):
    indices = {"wrist": [20, 21], "knee": [4, 5], "ankle": [7, 8]}[part]
    link = {"wrist": "wrist_yaw", "knee": "knee", "ankle": "ankle_roll"}[part]
    a = human["smpl_joints"][:, indices] - human["smpl_joints"][:, :1]
    b = (
        np.stack([p[s + "_" + link + "_Link"] for s in SIDES], 1)
        - robot["root_trans_offset"][:, None]
    )
    return a, b


def metrics(robot, human):
    q = robot["dof"]
    root = robot["root_trans_offset"]
    z, h = root[:, 2], human["transl"][:, 1]
    p, ground, speeds = fk(robot)
    support = (
        (ground[1:] <= 0.02)
        & (ground[:-1] <= 0.02)
        & (np.abs(np.diff(ground, axis=0)) < 0.004)
    )
    slip = speeds[support]
    rz = Rotation.from_quat(robot["root_rot"])
    mid = int(z.argmin())
    out = dict(
        min_height=float(z.min()),
        drop_m=float(z[: mid + 1].max() - z[mid]),
        rise_m=float(z[mid:].max() - z[mid]),
        bottom_s=mid / 50,
        low_s=float((z < z.min() + 0.05).sum() / 50),
        height_r=corr(z, h) if np.ptp(h) >= 0.15 and np.ptp(z) >= 0.05 else None,
        human_span=float(np.ptp(h)),
        robot_span=float(np.ptp(z)),
        penetration_m=float(max(0, -ground.min())),
        below_2cm=float((ground.min(1) < -0.02).mean()),
        min_sole_m=float(ground.min()),
        floor_median_m=float(np.median(ground.min(1))),
        support_intervals=int(len(slip)),
        slip_p95=float(np.percentile(slip, 95)) if len(slip) else None,
        slip_fraction=float((slip > 0.2).mean()) if len(slip) else None,
        step_rad=float(np.abs(np.diff(q, axis=0)).max()),
        step_m=float(np.linalg.norm(np.diff(root, axis=0), axis=1).max()),
        turn_rad=float((rz[1:] * rz[:-1].inv()).magnitude().max()),
        limit_rad=float(excess(q, LIMITS).max()),
        ultra_rad=float(excess(q, ULTRA).max()),
    )
    if out["height_r"] is not None:
        out["lag_frames"] = max(
            range(-5, 6), key=lambda i: corr(z[5:-5], h[5 + i : len(h) - 5 + i]) or -1
        )
    for part in ("wrist", "knee", "ankle"):
        a, b = paired_paths(robot, human, p, part)
        out[part + "_rmse_m"] = float(np.sqrt(np.mean(np.sum((a - b) ** 2, axis=2))))
        out[part + "_swapped_m"] = float(
            np.sqrt(np.mean(np.sum((a[:, ::-1] - b) ** 2, axis=2)))
        )
        out[part + "_z_r"] = corr(a[:, :, 2], b[:, :, 2])
    return out


def read_pair(row, csv):
    bvh, smpl = paths(row)
    frames, fps = bvh_timing(bvh)
    if frames != int(row["bvh_frames"]):
        raise ValueError("BVH index mismatch")
    raw = np.loadtxt(csv, delimiter=",", skiprows=1, ndmin=2)
    if (
        raw.shape != (frames, 38)
        or not np.isfinite(raw).all()
        or not np.array_equal(raw[:, 0], np.arange(frames))
    ):
        raise ValueError("invalid CSV dimensions, indices or nonfinite values")
    seq = load_a3_flat_csv(str(csv), robot="a3_29")
    human = joblib.load(smpl)
    n = validate_smpl(human)
    if n != int(row["smpl_frames"]):
        raise ValueError("SMPL index mismatch")
    robot = align(seq, frames, fps, n)
    length = len(robot["dof"])
    human = {
        k: np.asarray(human[k][:length], dtype=np.float32)
        for k in ("pose_aa", "transl", "smpl_joints")
    }
    human["fps"] = 50
    q = seq["joint_pos"][:, A3_29D_SPEC["dof_output_indices"]]
    stats = json.loads(csv.with_suffix(".json").read_text())
    stats.update(
        source_frames=frames,
        frames=length,
        trimmed_smpl=n - length,
        csv_limit_rad=float(excess(q, LIMITS).max()),
        csv_ultra_rad=float(excess(q, ULTRA).max()),
    )
    return robot, human, stats


def ground_reference(robot):
    """Smallest upward shift with a smoothed leading/trailing envelope. Keep flight."""
    from scipy.ndimage import gaussian_filter1d, maximum_filter1d

    _, ground, _ = fk(robot)
    lowest = ground.min(1)
    need = np.maximum(0.0, -lowest)
    lift = np.maximum(need, gaussian_filter1d(maximum_filter1d(need, 5), 1.5))
    robot["root_trans_offset"][:, 2] += lift
    return dict(
        raw_penetration_m=float(need.max()),
        raw_below_2cm=float((need > 0.02).mean()),
        lift_mean_m=float(lift.mean()),
        lift_step_m=float(np.abs(np.diff(lift)).max()),
    )


def flags(m):
    # Screening thresholds for offline review only. Hardware limits are not certified.
    checks = dict(
        limit=max(m["csv_limit_rad"], m["limit_rad"]) > 1e-5,
        floor=m["penetration_m"] > 1e-5,
        large_lift=m["raw_penetration_m"] > 0.10,
        lift_step=m["lift_step_m"] > 0.04,
        projection=m["clamp_rad"] > 0.1,
        slip=m["slip_fraction"] is not None and m["slip_fraction"] > 0.15,
        no_support=m["support_intervals"] == 0,
        jump=m["step_rad"] > 0.6 or m["step_m"] > 0.15 or m["turn_rad"] > 0.4,
        height=m["height_r"] is not None and m["height_r"] < 0.9,
        sides=sum(
            m[p + "_rmse_m"] > m[p + "_swapped_m"] for p in ("wrist", "knee", "ankle")
        )
        >= 2,
    )
    return [k for k, v in checks.items() if v]


def package(task):
    row, csv, out = task
    key = row["id"]
    actor, split = split_for(key)
    stage = "csv"
    try:
        robot, human, stats = read_pair(row, csv)
        stage = "quality"
        stats.update(ground_reference(robot))
        stats.update(metrics(robot, human))
        stats["flags"] = flags(stats)
        stage = "pack"
        for branch, data in [("robot", {key: robot}), ("smpl", human)]:
            file = out / split / branch / (key + ".pkl")
            with file.with_suffix(".tmp").open("wb") as f:
                joblib.dump(data, f, compress=1)
            file.with_suffix(".tmp").rename(file)
        return dict(
            key=key, actor=actor, split=split, csv=str(csv.relative_to(ROOT)), **stats
        )
    except Exception as exc:
        return dict(key=key, stage=stage, error=repr(exc))
