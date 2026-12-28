"""Check Git blobs before publishing without printing detected identifiers."""

import argparse
import ipaddress
import re
import subprocess
from pathlib import Path

IP = re.compile(
    r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?!\d|\.\d)|(?<![\da-f:])[\da-f:]*:[\da-f:]*:[\da-f:]+(?![\da-f:])",
    re.IGNORECASE,
)
RULES = {
    "MAC": re.compile(r"\b(?:[\da-f]{2}[:-]){5}[\da-f]{2}\b", re.IGNORECASE),
    "home directory": re.compile(r"/(?:home|Users)/[\w.-]+/"),
    "device serial": re.compile(r"\bP[AC][A-Z0-9]{12,20}\b"),
    "token": re.compile(r"(?:gh[pousr]_|github_pat_|hf_)[a-zA-Z0-9_]{20,}"),
}


def findings(text):
    result = {name for name, pattern in RULES.items() if pattern.search(text)}
    for match in IP.finditer(text):
        # A Python slice such as items[::2] can also parse as a short IPv6 address.
        start, end = match.span()
        if (
            text[start - 1 : start] == "["
            and text[end : end + 1] == "]"
            and start >= 2
            and text[start - 2].isalnum()
            and match.group().count(":") == 2
        ):
            continue
        try:
            ipaddress.ip_address(match.group())
        except ValueError:
            continue
        result.add("IP address")
    return result


def git(*args):
    return subprocess.check_output(["git", *args])


def blobs(history):
    if history:
        for line in git("rev-list", "--objects", "--all").decode().splitlines():
            sha, _, name = line.partition(" ")
            if git("cat-file", "-t", sha).strip() in (b"blob", b"commit", b"tag"):
                yield sha, name
    else:
        for line in git("ls-files", "-s", "-z").decode().split("\0"):
            if line:
                entry, name = line.split("\t", 1)
                yield entry.split()[1], name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--history",
        action="store_true",
        help="Include all local refs instead of the index",
    )
    args = parser.parse_args()
    failures = 0
    count = 0
    for sha, name in blobs(args.history):
        count += 1
        data = git("cat-file", "-p", sha)
        hits = findings(name)
        if b"\0" not in data:
            hits.update(findings(data.decode(errors="replace")))
        elif (
            Path(name).suffix.lower() != ".gif"
            and name != "weights/validation/samples.npz"
        ):
            hits.add("unexpected binary")
        if hits:
            failures += 1
            print(sha[:12], name if not findings(name) else "<redacted>", sorted(hits))
    print(
        f"Checked {count} Git objects. Flagged {failures}. Review allowed media separately."
    )
    raise SystemExit(int(bool(failures)))


if __name__ == "__main__":
    main()
