#!/usr/bin/env python3
"""Download only the pinned BONES-SEED BVH and NVIDIA SMPL archives. No training."""

import argparse
import concurrent.futures
import fcntl
import hashlib
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import urlsplit

import requests

ROOT = Path(__file__).resolve().parents[1]
CHUNK = 16 * 1024**2
BVH = "soma_uniform.tar.gz"
PART = "bones_seed_smpl.tar.part_a"
SIZES = {
    BVH: 45188088297,
    **{PART + c: 5368709120 for c in "abcdef"},
    PART + "g": 88299520,
}


def archives(only):
    result = []
    for line in (ROOT / "configs/archives.sha256").read_text().splitlines():
        digest, rel = line.split()
        path = ROOT / rel
        if path.name not in SIZES or len(digest) != 64:
            raise ValueError("Invalid archive manifest")
        if only in ("all", "bvh" if path.name == BVH else "smpl"):
            result.append((path, digest))
    if len({path.name for path, _ in result}) != {"all": 8, "bvh": 1, "smpl": 7}[only]:
        raise ValueError("Incomplete archive manifest")
    return result


def read_token():
    """Use the active HF login without installing the training or Hub package."""
    if token := os.environ.get("HF_TOKEN", "").strip():
        return token
    cache = Path(os.environ.get("XDG_CACHE_HOME", "~/.cache")) / "huggingface"
    home = Path(os.environ.get("HF_HOME", cache))
    token_file = Path(os.environ.get("HF_TOKEN_PATH", home / "token")).expanduser()
    try:
        return token_file.read_text().strip()
    except FileNotFoundError:
        return ""


def signed_url(name):
    # Only the authenticating machine contacts the Hugging Face API with the token.
    token = read_token()
    source = (
        "datasets/bones-studio/seed/resolve/main/"
        if name == BVH
        else "nvidia/GEAR-SONIC/resolve/main/bones_seed_smpl/"
    )
    headers = {"Authorization": "Bearer " + token} if token else {}
    try:
        with requests.get(
            "https://huggingface.co/" + source + name,
            headers=headers,
            allow_redirects=False,
            stream=True,
            timeout=(15, 30),
        ) as resp:
            if not resp.is_redirect:
                raise RuntimeError(
                    f"{name}: HF HTTP {resp.status_code}. Check login and dataset access."
                )
            url = resp.headers["Location"]
    except requests.RequestException as exc:
        raise RuntimeError(
            f"{name}: HF connection failed ({type(exc).__name__}). Try --ssh from an authorized host."
        ) from None
    parsed = urlsplit(url)
    if parsed.scheme != "https" or not (parsed.hostname or "").endswith(
        (".huggingface.co", ".hf.co")
    ):
        raise RuntimeError("Expected a signed Hugging Face CDN URL")
    return url


def chunk_path(path, start):
    # Also accepts partial files from the pilot.
    if path.name == BVH:
        return path.parent / "bvh_parts" / f"{start:011d}"
    return path.with_name(f"{path.name}.{start:010d}")


def segments(path):
    size = SIZES[path.name]
    for start in range(0, size, CHUNK):
        yield start, min(size - start, CHUNK), chunk_path(path, start)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch_chunk(url, total, job):
    start, length, part = job
    end = start + length - 1
    temp = part.with_name(part.name + ".partial")
    for attempt in range(6):
        try:
            with requests.get(
                url,
                headers={
                    "Range": f"bytes={start}-{end}",
                    "Accept-Encoding": "identity",
                },
                timeout=(15, 90),
                stream=True,
            ) as resp:
                if resp.status_code in (401, 403, 404):
                    raise RuntimeError(
                        f"CDN HTTP {resp.status_code}. Run again for a fresh link. Completed chunks are preserved."
                    )
                if (
                    resp.status_code != 206
                    or resp.headers.get("Content-Range")
                    != f"bytes {start}-{end}/{total}"
                ):
                    raise ValueError("invalid HTTP range response")
                with temp.open("wb") as out:
                    for block in resp.iter_content(1024**2):
                        out.write(block)
            if temp.stat().st_size != length:
                raise ValueError("truncated range")
            os.replace(temp, part)
            return
        except (requests.RequestException, ValueError) as exc:
            if attempt == 5:
                raise RuntimeError(
                    f"Failed at offset {start}: {type(exc).__name__}. Re-run to resume."
                ) from None
            time.sleep(min(2**attempt, 15))
        finally:
            temp.unlink(missing_ok=True)


def download(path, expected, workers, links):
    size = SIZES[path.name]
    if path.exists():
        if path.stat().st_size != size or sha256(path) != expected:
            raise RuntimeError(
                f"{path}: existing archive failed validation. Move it aside before retrying."
            )
        print("verified existing", path.name, flush=True)
        return
    path.parent.mkdir(exist_ok=True, parents=True)
    chunks = list(segments(path))
    chunks[0][2].parent.mkdir(exist_ok=True, parents=True)
    existing = {
        p.name: p.stat().st_size
        for p in chunks[0][2].parent.iterdir()
        if p.name.isdigit() or p.name.startswith(path.name + ".")
    }
    missing = [j for j in chunks if existing.get(j[2].name) != j[1]]
    print(
        f"{path.name}: {len(chunks) - len(missing)}/{len(chunks)} chunks available",
        flush=True,
    )
    if missing:
        url = links[path.name] if links is not None else signed_url(path.name)
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            jobs = [pool.submit(fetch_chunk, url, size, j) for j in missing]
            try:
                for n, f in enumerate(concurrent.futures.as_completed(jobs), 1):
                    f.result()
                    if n % 32 == 0 or n == len(jobs):
                        print(path.name, "new chunks", n, "of", len(jobs), flush=True)
            finally:
                for f in jobs:
                    f.cancel()
    stage = path.with_name(path.name + ".assembling")
    digest = hashlib.sha256()
    with stage.open("wb") as out:
        for _, length, part in chunks:
            data = part.read_bytes()
            if len(data) != length:
                raise RuntimeError(f"Bad chunk {part.name}")
            out.write(data)
            digest.update(data)
    if digest.hexdigest() != expected:
        stage.unlink()
        raise RuntimeError(
            f"{path.name}: SHA-256 mismatch. No archive published. Quarantine bad chunks before retrying."
        )
    os.replace(stage, path)
    print("verified", path.name, digest.hexdigest(), flush=True)
    for _, _, part in chunks:
        part.unlink()


def worker(args, links):
    items = archives(args.only)
    if args.status:
        for path, _ in items:
            if path.exists():
                print(
                    path.name,
                    "archive bytes",
                    path.stat().st_size,
                    "expected",
                    SIZES[path.name],
                )
            else:
                folder = chunk_path(path, 0).parent
                have = {p.name for p in folder.iterdir()} if folder.is_dir() else set()
                chunks = list(segments(path))
                print(
                    path.name,
                    "chunk files",
                    sum(p.name in have for _, _, p in chunks),
                    "of",
                    len(chunks),
                )
        return
    (ROOT / "data").mkdir(exist_ok=True)
    with (ROOT / "data/.bones.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(
                "Another download or verification is already active."
            ) from None
        for path, digest in items:
            if args.verify_only and not path.exists():
                raise RuntimeError(f"Missing {path}")
            download(path, digest, args.workers, links)
    print("DONE", args.only, flush=True)


def options(args):
    return ["--only", args.only, "--workers", str(args.workers)]


def launch(args):
    if args.ssh:
        if (
            not args.remote_dir
            or not args.remote_dir.startswith("/")
            or args.ssh.startswith("-")
        ):
            raise ValueError("Supply --ssh user@host and an absolute --remote-dir")
        cmd = [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=15",
            "-p",
            str(args.port),
        ]
        if args.identity:
            cmd += ["-i", str(args.identity.expanduser())]
        remote = [
            "python3",
            "scripts/download_bones.py",
            "--signed-stdin",
            *options(args),
        ]
        if args.detach:
            remote.append("--detach")
        cmd += [
            args.ssh,
            "cd " + shlex.quote(args.remote_dir) + " && " + shlex.join(remote),
        ]
        links = {p.name: signed_url(p.name) for p, _ in archives(args.only)}
        return subprocess.run(
            cmd, input=json.dumps(links).encode(), check=False
        ).returncode
    links = json.load(sys.stdin) if args.signed_stdin else None
    if args.detach:
        (ROOT / "logs").mkdir(exist_ok=True)
        logfile = ROOT / "logs" / f"download_{args.only}_{time.time_ns()}.log"
        cmd = [sys.executable, "-u", str(Path(__file__).resolve()), *options(args)]
        if links is not None:
            cmd.append("--signed-stdin")
        with logfile.open("xb") as logfile_handle:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE if links is not None else subprocess.DEVNULL,
                stdout=logfile_handle,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                cwd=ROOT,
            )
            if links is not None:
                with proc.stdin as stream:
                    stream.write(json.dumps(links).encode())
        print(f"One-shot worker PID {proc.pid}, log {logfile}")
        return 0
    worker(args, links)
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only", choices=("all", "bvh", "smpl"), default="all")
    ap.add_argument(
        "--workers", type=int, default=12, choices=range(1, 33), metavar="1..32"
    )
    ap.add_argument(
        "--detach", action="store_true", help="start one independent download and exit"
    )
    ap.add_argument(
        "--ssh",
        metavar="USER@HOST",
        help="resolve signed links here, download directly on the server",
    )
    ap.add_argument("--remote-dir")
    ap.add_argument("--port", type=int, default=22)
    ap.add_argument("--identity", type=Path)
    ap.add_argument("--signed-stdin", action="store_true", help=argparse.SUPPRESS)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--verify-only", action="store_true")
    mode.add_argument(
        "--status",
        action="store_true",
        help="show local file counts once without hashing",
    )
    args = ap.parse_args()
    if (args.status or args.verify_only) and (
        args.detach or args.ssh or args.signed_stdin
    ):
        ap.error("Run status/verification in the server project itself.")
    return launch(args)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, RuntimeError, ValueError, KeyError) as error:
        print("Download failed:", error, file=sys.stderr)
        sys.exit(1)
