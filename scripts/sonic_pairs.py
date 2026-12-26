"""Check both flat train directories once and optionally write SONIC's lazy SMPL map."""

import argparse
import hashlib
import json
import pickle
from pathlib import Path


def verify_pairs(lib, destination=None):
    lib = lib.resolve()
    ready = json.loads((lib / "READY.json").read_text())
    robot, human = (
        {p.stem for p in (lib / "train" / branch).glob("*.pkl")}
        for branch in ("robot", "smpl")
    )
    if not robot or robot != human or len(robot) != ready["train"]:
        raise ValueError(f"mismatched keys, robot={len(robot)} SMPL={len(human)}")
    manifest = lib / "manifest.jsonl"
    if (
        "manifest" in ready
        and isinstance(ready["manifest"], str)
        and len(ready["manifest"]) == 64
    ):
        digest = hashlib.sha256()
        expected = set()
        with manifest.open("rb") as f:
            for line in f:
                digest.update(line)
                item = json.loads(line)
                if item["split"] == "train":
                    if item["key"] in expected:
                        raise ValueError("duplicate training key")
                    expected.add(item["key"])
        if digest.hexdigest() != ready["manifest"] or robot != expected:
            raise ValueError("train keys or manifest changed")
    print(f"Verified {len(robot)} training keys, robot and SMPL")
    if destination is not None:
        # MotionLibBase accepts a joblib-loadable dictionary. Preserve lazy I/O,
        # path spelling and robot ordering, including keys with multiple dots.
        entries = {
            k: {"seq": k, "path": str(lib / "train" / "smpl" / (k + ".pkl"))}
            for k in sorted(robot)
        }
        with destination.open("xb") as stream:
            pickle.dump(entries, stream, protocol=4)
        print(
            "SMPL lazy index",
            destination,
            hashlib.sha256(destination.read_bytes()).hexdigest(),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("--write", type=Path)
    args = parser.parse_args()
    verify_pairs(args.library, args.write)
