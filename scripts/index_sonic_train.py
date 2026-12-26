"""Build the SONIC loader's optional, checksummed frame index for one sealed train split."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path


def build(lib):
    ready = json.loads((lib / "READY.json").read_text())
    folder = lib / "train"
    manifest = folder / "semantic_manifest.jsonl"
    marker = folder / "COMPLETE.json"
    frames = {}
    digest = hashlib.sha256()
    with (lib / "manifest.jsonl").open("rb") as f:
        for line in f:
            digest.update(line)
            r = json.loads(line)
            if r.get("split") != "train":
                continue
            k = r["key"]
            if k in frames or Path(k).name != k or int(r["frames"]) < 51:
                raise ValueError(f"invalid training clip {k}")
            frames[k] = int(r["frames"])
    if digest.hexdigest() != ready["manifest"] or len(frames) != ready["train"]:
        raise ValueError("unverified library manifest")
    for branch in ("robot", "smpl"):
        if {p.stem for p in (folder / branch).glob("*.pkl")} != frames.keys():
            raise ValueError(f"invalid training split {branch}")
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        path = Path(tmp) / manifest.name
        with path.open("w") as f:
            for k in sorted(frames):
                variant = dict(
                    output_key=k, output_file=f"robot/{k}.pkl", frames=frames[k], fps=50
                )
                print(json.dumps({"variants": [variant]}), file=f)
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        record = dict(
            status="complete",
            output_motions=len(frames),
            manifest_sha256=sha,
            source_sha256=digest.hexdigest(),
            train_frames=sum(frames.values()),
        )
        if marker.exists() or manifest.exists():
            if (
                json.loads(marker.read_text()) != record
                or hashlib.sha256(manifest.read_bytes()).hexdigest() != sha
            ):
                raise FileExistsError("conflicting SONIC index")
        else:
            path.rename(manifest)
            with marker.open("x") as f:
                print(json.dumps(record, indent=2), file=f)
        print(record)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    build(parser.parse_args().library)
