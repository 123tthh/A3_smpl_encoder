"""Create a flat, matched subset from extracted BONES-SEED BVH and NVIDIA SMPL assets."""
import argparse
import hashlib
import json
from pathlib import Path
import re


def index(folder, suffix):
    files = {}
    for path in folder.rglob("*" + suffix):
        if not path.is_file() or path.name.startswith("."):
            continue
        if path.stem in files:
            raise ValueError(f"ambiguous sequence ID {path.stem}: {files[path.stem]} and {path}")
        files[path.stem] = path.resolve()
    if not files:
        raise ValueError(f"No {suffix} assets in {folder}")
    return files


def select(bvh, smpl, output, limit=0, priority=None, seed=34, manifest=None):
    if limit < 0:
        raise ValueError("limit must be non-negative")
    robot_src, human = index(bvh, ".bvh"), index(smpl, ".pkl")
    keys = robot_src.keys() & human.keys()
    if not keys:
        raise ValueError("no matching IDs")
    if manifest:
        if priority or limit:
            raise ValueError("manifest selection cannot be combined with priority or limit")
        wanted = {json.loads(line)["key"] for line in manifest.read_text().splitlines()}
        if not wanted or not wanted <= keys:
            raise ValueError(f"missing {len(wanted - keys)} manifest IDs or empty manifest")
        keys = wanted
    regex = re.compile(priority, re.I) if priority else None
    order = sorted(keys, key=lambda key: (
        int(bool(regex and not regex.search(key))), hashlib.sha256(f"{seed}/{key}".encode()).digest()))
    selected = order[:limit] if limit else order
    output.mkdir(parents=True, exist_ok=False)
    for name, source in [("bvh", robot_src), ("human", human)]:
        (output / name).mkdir()
        for key in selected:
            p = source[key]
            (output / name / p.name).symlink_to(p)
    print(f"BVH {len(robot_src)}, SMPL {len(human)}, matched {len(keys)}, selected {len(selected)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("bvh", "smpl", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--priority", help="regex matched against clip IDs before random sampling")
    parser.add_argument("--seed", type=int, default=34)
    parser.add_argument("--manifest", type=Path, help="rebuild a specific cohort by key")
    args = parser.parse_args()
    select(args.bvh, args.smpl, args.out, args.limit, args.priority, args.seed, args.manifest)
