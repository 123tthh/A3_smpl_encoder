"""Local PICO diagnostics. Reading status never creates an XR subscriber."""

import argparse
import fcntl
import getpass
import ipaddress
import json
import os
import socket
import sys
import time
from contextlib import ExitStack, contextmanager, redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import NamedTemporaryFile


def cache():
    return Path.home() / ".cache" / "a3-pico"


def publish(state, body, frames, errors):
    """Publish only an allowlist of counters. Atomic replacement avoids partial reads."""
    info = {
        "state": state,
        "body": body,
        "frames": frames,
        "errors": errors,
        "tick": time.monotonic(),
    }
    with NamedTemporaryFile("w", dir=cache(), delete=False) as stream:
        json.dump(info, stream)
    os.replace(stream.name, cache() / "status.json")


@contextmanager
def receiver():
    cache().mkdir(mode=0o700, parents=True, exist_ok=True)
    with (cache() / "receiver.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(
                "PICO receiver already running. Use ./scripts/pico_live.sh --status."
            )
        publish("STARTING", 0, 0, 0)
        try:
            yield
        finally:
            (cache() / "status.json").unlink(missing_ok=True)


def status():
    try:
        with (cache() / "receiver.lock").open() as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                info = json.loads((cache() / "status.json").read_text())
                age = time.monotonic() - info.pop("tick")
                if 0 <= age < 5:
                    return info
                return {"state": "STALE"}
    except FileNotFoundError:
        pass
    return {"state": "STOPPED"}


@contextmanager
def quiet_native_sdk():
    """SDK writes IP and serial numbers to native file descriptors, even on close."""
    # Keep Python messages visible. Scope this to the dedicated live CLI process.
    with ExitStack() as stack:
        sink = stack.enter_context(open(os.devnull, "w"))
        for fd, redirect in [(1, redirect_stdout), (2, redirect_stderr)]:
            stream = stack.enter_context(os.fdopen(os.dup(fd), "w", buffering=1))
            stack.enter_context(redirect(stream))
            os.dup2(sink.fileno(), fd)
            stack.callback(os.dup2, stream.fileno(), fd)
        yield


def pc_address():
    # Deliberately use the controlling terminal instead of shell args or redirected logs.
    try:
        with open("/dev/tty", "w") as tty:
            if not sys.stdin.isatty():
                raise SystemExit("Run --pc-address interactively.")
            host = ipaddress.IPv4Address(
                getpass.getpass(
                    "Headset LAN IPv4 (local lookup only): ", stream=tty
                ).strip()
            )
            if host.is_multicast or host.is_unspecified or host.is_loopback:
                raise ValueError
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
                # No packet is sent. This asks the kernel to select a source address.
                sock.connect((str(host), 60061))
                address = sock.getsockname()[0]
            if address == str(host):
                raise ValueError
            tty.write(f"PC Service (private, do not share): {address}\n")
    except (EOFError, OSError, ValueError):
        raise SystemExit(
            "Check the headset IPv4 address and the local network route."
        ) from None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--status", action="store_true")
    group.add_argument("--pc-address", action="store_true")
    if parser.parse_args().status:
        print(json.dumps(status()))
    else:
        pc_address()
