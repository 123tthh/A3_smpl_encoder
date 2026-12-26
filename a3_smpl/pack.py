"""Convert paired, trusted BONES-SEED assets into two flat SONIC libraries per split."""
import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re

import joblib
import numpy as np
from scipy.interpolate import interp1d
from scipy.spatial.transform import Rotation, Slerp

from gear_sonic.data_process.convert_soma_csv_to_motion_lib import (
    convert_sequence, load_a3_flat_csv,
)


def bvh_timing(path):
    with path.open() as stream:
        for line in stream:
            if line.strip().startswith("Frames:"):
                frames = int(line.split(":")[1])
                dt = float(next(stream).split(":")[1])
                if abs(dt - 1 / 120) > 1e-6:
                    raise ValueError(f"unexpected BVH frame time {dt}")
                return frames, 120
    raise ValueError("missing BVH frame count")


def validate_smpl(data):
    n = len(data["pose_aa"])
    if float(data["fps"]) != 50 or n < 51:
        raise ValueError(f"expected 50 Hz and at least 51 samples, got {data['fps']} Hz n={n}")
    for key, shape in dict(pose_aa=(n, 72), smpl_joints=(n, 24, 3), transl=(n, 3)).items():
        arr = np.asarray(data[key])
        if arr.shape != shape or not np.isfinite(arr).all():
            raise ValueError(f"invalid SMPL {key} {arr.shape}")
    if not np.any(data["smpl_joints"]):
        raise ValueError("empty human skeleton")
    return n


def align(seq, frames, fps, n):
    """Time zero is the first original frame. Never stretch or extrapolate a motion."""
    if len(seq["joint_pos"]) != frames:
        raise ValueError(f"CSV and BVH differ: {len(seq['joint_pos'])} vs {frames}")
    source = np.arange(frames) / fps
    target = np.arange(n) / 50
    if abs(target[-1] - source[-1]) > 0.055:
        raise ValueError(f"duration mismatch {source[-1]:.4f} vs {target[-1]:.4f}")
    target = target[target <= source[-1]]
    if len(target) < 51:
        raise ValueError("less than one second in common")
    seq = dict(seq)
    for key in ("joint_pos", "body_pos_w"):
        seq[key] = interp1d(source, seq[key], axis=0)(target).astype(np.float32)
    root = Rotation.from_quat(seq["body_quat_w"][:, 0, [1, 2, 3, 0]])
    quat = Slerp(source, root)(target).as_quat()
    seq["body_quat_w"] = quat[:, None, [3, 0, 1, 2]].astype(np.float32)
    robot = convert_sequence(seq, 50)
    if robot["dof"].shape != (len(target), 29) or robot["pose_aa"].shape != (len(target), 32, 3):
        raise ValueError("unexpected robot profile")
    if not all(np.isfinite(robot[k]).all() for k in ("dof", "root_trans_offset", "pose_aa", "root_rot")):
        raise ValueError("nonfinite robot trajectory")
    return robot


def actor_split(name):
    # Mirror clips keep the same subject. Hashing also keeps splits stable as new data arrives.
    actor = re.search(r"__(A[0-9]+)(?:_M)?$", name)
    if not actor:
        raise ValueError("unknown BONES actor ID")
    actor = actor.group(1)
    # The fixed split seed keeps crouch, kneel and reach examples in the pilot holdout.
    digest = hashlib.sha256(f"28/{actor}".encode()).digest()
    return actor, "val" if int.from_bytes(digest[:4], "big") % 10 == 0 else "train"


def pack_one(csv, human_path, bvh_path, out):
    key = csv.stem
    actor, split = actor_split(key)
    human = joblib.load(human_path)
    n = validate_smpl(human)
    frames, fps = bvh_timing(bvh_path)
    robot = align(load_a3_flat_csv(str(csv), robot="a3_29"), frames, fps, n)
    length = len(robot["dof"])
    # SONIC reads a raw SMPL dict, but a one-key dict for the robot.
    human = {k: np.asarray(human[k][:length], dtype=np.float32)
             for k in ("pose_aa", "transl", "smpl_joints")}
    human["fps"] = 50
    joblib.dump({key: robot}, out / split / "robot" / (key + ".pkl"), compress=1)
    joblib.dump(human, out / split / "smpl" / (key + ".pkl"), compress=1)
    return dict(key=key, actor=actor, split=split, frames=length, source_frames=frames,
                trimmed_smpl=n - length, min_height=float(robot["root_trans_offset"][:, 2].min()))


def build(src, csv_dir, out, workers):
    # Input layout: src/bvh/<id>.bvh and src/human/<id>.pkl. No implicit cross-pairing.
    keys = sorted(p.stem for p in (src / "bvh").glob("*.bvh"))
    if not keys:
        raise ValueError("no paired BVH candidates")
    out.mkdir(parents=True, exist_ok=False)
    for split in ("train", "val"):
        for branch in ("smpl", "robot"):
            (out / split / branch).mkdir(parents=True)

    def convert(key):
        try:
            return pack_one(csv_dir / f"{key}.csv", src / "human" / f"{key}.pkl",
                            src / "bvh" / f"{key}.bvh", out)
        except (ValueError, KeyError, FileNotFoundError, EOFError) as error:
            return {"key": key, "error": str(error)}

    counts = dict(train=0, val=0, rejected=0)
    with ThreadPoolExecutor(workers) as pool, (out / "manifest.jsonl").open("w") as stream:
        for record in pool.map(convert, keys):
            print(json.dumps(record), file=stream)
            counts[record.get("split", "rejected")] += 1
    print(counts)
    if not counts["train"] or counts["rejected"] > 0.05 * len(keys):
        raise ValueError("check manifest.jsonl before training")
    (out / "READY.json").write_text(json.dumps(counts, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for item in ("src", "csv", "out"):
        parser.add_argument("--" + item, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    build(args.src, args.csv, args.out, args.workers)


if __name__ == "__main__":
    main()
