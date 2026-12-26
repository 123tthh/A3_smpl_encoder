"""Download the step-32000 release and verify every file against this checkout."""

import argparse
import hashlib
import shutil
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
URL = "https://github.com/123tthh/A3_smpl_encoder/releases/download/step-032000/"


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "format", nargs="?", choices=["all", "onnx", "pt"], default="all"
    )
    args = parser.parse_args()
    models = ROOT / "models"
    models.mkdir(exist_ok=True)
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split()
        if args.format != "all" and not name.endswith("." + args.format):
            continue
        path = models / name
        if not path.exists():
            print("Downloading", name, flush=True)
            with tempfile.TemporaryDirectory(dir=models) as temp:
                staging = Path(temp) / name
                with (
                    urllib.request.urlopen(URL + name, timeout=120) as src,
                    staging.open("xb") as out,
                ):
                    shutil.copyfileobj(src, out)
                if digest(staging) != expected:
                    raise ValueError(f"Checksum mismatch for {name}")
                staging.rename(path)
        if digest(path) != expected:
            raise ValueError(f"Inspect or remove invalid file {path} before retrying")
        print("OK", name)


if __name__ == "__main__":
    main()
