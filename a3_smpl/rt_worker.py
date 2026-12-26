"""One isolated Newton process per GPU. Run in the soma-retargeter directory."""

import json
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import newton
import numpy as np
import warp as wp
from scipy.spatial.transform import Rotation
from soma_retargeter.io import bvh
from soma_retargeter.io.csv import _CSV_EXPORT_ROOT_TITLE
from soma_retargeter.pipelines.soma_retargeting_pipeline import SomaRetargetingPipeline
from soma_retargeter.utils import newton_utils
from soma_retargeter.utils.space_conversion_utils import (
    FacingDirectionType,
    SpaceConverter,
)


def export(out, row, names, buffer, raw):
    key = row["id"]
    q = buffer.data
    if (
        q.shape != (int(row["bvh_frames"]), 7 + len(names))
        or not np.isfinite(raw).all()
    ):
        raise ValueError(f"invalid Newton trajectory {q.shape}")
    delta = np.abs(raw[:, 7:] - q[:, 7:])
    stats = dict(
        clamp_rad=float(delta.max()),
        clamp_frames=int((delta > 1e-5).any(1).sum()),
        clamp_by_joint={n: float(m) for n, m in zip(names, delta.max(0)) if m > 1e-5},
    )
    euler = Rotation.from_quat(q[:, 3:7]).as_euler("xyz", degrees=True)
    arr = np.column_stack(
        (np.arange(len(q)), q[:, :3] * 100, euler, np.rad2deg(q[:, 7:]))
    )
    if not np.isfinite(arr).all():
        raise ValueError("nonfinite CSV")
    tmp = out / (key + ".partial")
    np.savetxt(
        tmp,
        arr,
        delimiter=",",
        fmt="%.10g",
        comments="",
        header=",".join(_CSV_EXPORT_ROOT_TITLE + names),
    )
    (out / (key + ".json")).write_text(json.dumps(stats))
    tmp.rename(out / (key + ".csv"))


def load_uniform(row, skel, verify=False):
    """Columnar parser restricted to SOMA uniform, using the same Warp kernel as upstream."""
    p = Path(row["path"])
    with p.open() as stream:
        names, channels = [], []
        for line in stream:
            fields = line.split()
            if fields and fields[0] in ("ROOT", "JOINT"):
                names.append(fields[1])
            if fields and fields[0] == "CHANNELS":
                channels.append(fields[2:])
            if fields[:2] == ["Frame", "Time:"]:
                break
        xyz = ["Xposition", "Yposition", "Zposition"]
        zyx = ["Zrotation", "Yrotation", "Xrotation"]
        if names != skel.joint_names or channels != [xyz + zyx] * 2 + [zyx] * (
            len(names) - 2
        ):
            return bvh.load_bvh(p, skel)[1]
        data = np.loadtxt(stream, dtype=np.float32, ndmin=2)
    n, j = int(row["bvh_frames"]), len(names)
    if data.shape != (n, 6 + 3 * j) or not np.isfinite(data).all():
        raise ValueError(f"invalid SOMA channels {p} {data.shape}")
    pos = np.zeros((n, j, 3), np.float32)
    pos[:, 0] = data[:, :3]
    pos[:, 1] = data[:, 6:9]
    mask = np.zeros((n, j), bool)
    mask[:, :2] = True
    rot = np.concatenate([data[:, 3:6], data[:, 9:]], 1).reshape(n, j, 3)
    frames = wp.empty((n, j), dtype=wp.transform)
    wp.launch(
        bvh.wp_convert_frame_animation,
        dim=(n, j),
        inputs=[
            wp.array(skel.reference_local_transforms, dtype=wp.transform),
            wp.array2d(mask, dtype=wp.bool),
            wp.array2d(np.ones_like(mask), dtype=wp.bool),
            wp.array3d(pos, dtype=wp.float32),
            wp.array3d(rot, dtype=wp.float32),
            wp.array(np.arange(j), dtype=wp.int32),
            wp.array2d(np.tile([2, 1, 0], (j, 1)), dtype=wp.int32),
        ],
        outputs=[frames],
    )
    result = bvh.AnimationBuffer(skel, n, 120.0, frames.numpy())
    if verify:
        reference = bvh.load_bvh(p, skel)[1]
        np.testing.assert_array_equal(
            reference.local_transforms, result.local_transforms
        )
        print("Uniform reader matches upstream", p.name)
    return result


def run(task):
    rows = task["rows"]
    out = Path(task["out"])
    wp.init()
    wp.set_device("cuda:0")
    tx = SpaceConverter(FacingDirectionType.MUJOCO).transform(wp.transform_identity())
    skel, _ = bvh.BVHImporter().create_skeleton(Path(rows[-1]["path"]))
    if task["size"] > 1:
        load_uniform(rows[-1], skel, True)
    pipeline = SomaRetargetingPipeline(skel, "soma", "agibot-a3t3")
    names = list(
        newton_utils.get_filtered_joint_names(
            pipeline.robot_builder, [newton.JointType.REVOLUTE]
        )
    )
    # Keep the upstream final constraint projection, but expose its size in the audit.
    before = []
    original = pipeline.joint_limit_clamper.apply

    def record(q):
        before.append(q.numpy().copy())
        original(q)

    pipeline.joint_limit_clamper.apply = record
    while rows:
        n = min(task["size"], len(rows))
        if task["pilot"]:
            n = min(
                n,
                2 if int(rows[0]["bvh_frames"]) > 10000 else 8,
                sum(
                    ("squat" in r["id"].lower()) == ("squat" in rows[0]["id"].lower())
                    for r in rows
                ),
            )
        group, rows = rows[:n], rows[n:]
        print("Solving", [r["id"] for r in group], flush=True)
        try:
            before.clear()
            animations = [
                load_uniform(r, skel)
                if task["size"] > 1
                else bvh.load_bvh(Path(r["path"]), skel)[1]
                for r in group
            ]
            pipeline.clear()
            pipeline.add_input_motions(animations, [tx] * n, True)
            buffers = pipeline.execute()
            with ThreadPoolExecutor(6) as pool:
                pending = [
                    pool.submit(export, out, row, names, buf, raw)
                    for row, buf, raw in zip(group, buffers, before, strict=True)
                ]
                for future in pending:
                    future.result()
        except Exception as exc:
            traceback.print_exc()
            for row in group:
                (out / (row["id"] + ".error")).write_text(repr(exc))
            if "cuda" in str(exc).lower():
                raise


if __name__ == "__main__":
    run(json.loads(Path(sys.argv[1]).read_text()))
