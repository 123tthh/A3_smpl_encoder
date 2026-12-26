"""Exercise the server download boundary without HF, SSH, GPUs or real data."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import scripts.download_bones as dl


@pytest.fixture
def archive(tmp_path, monkeypatch):
    contents = b"abcdefghij"
    monkeypatch.setattr(dl, "ROOT", tmp_path)
    monkeypatch.setattr(dl, "CHUNK", 4)
    monkeypatch.setitem(dl.SIZES, dl.BVH, len(contents))
    digest = hashlib.sha256(contents).hexdigest()
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/archives.sha256").write_text(f"{digest}  data/{dl.BVH}\n")
    return tmp_path / "data" / dl.BVH, contents, digest


class Response:
    def __init__(self, status, content=b"", content_range=""):
        self.status_code = status
        self.headers = {"Content-Range": content_range}
        self.content = content

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def iter_content(self, _):
        yield self.content


def test_resume_from_partial_and_verify_offline(archive, monkeypatch):
    path, content, digest = archive
    first = dl.chunk_path(path, 0)
    first.parent.mkdir(parents=True)
    first.write_bytes(content[:4])
    dl.chunk_path(path, 4).write_bytes(b"bad")
    requested = []

    def get(url, *, headers, **kwargs):
        assert url == "temporary"
        start, end = map(int, headers["Range"].split("=")[1].split("-"))
        requested.append((start, end))
        return Response(206, content[start : end + 1], f"bytes {start}-{end}/10")

    monkeypatch.setattr(dl.requests, "get", get)
    dl.download(path, digest, 2, {path.name: "temporary"})
    assert sorted(requested) == [(4, 7), (8, 9)]
    assert path.read_bytes() == content
    assert not list(first.parent.iterdir())
    dl.worker(
        SimpleNamespace(only="bvh", status=False, verify_only=True, workers=1), None
    )
    assert len(requested) == 2


def test_failed_hash_does_not_publish_or_overwrite(archive):
    path, content, digest = archive
    dl.chunk_path(path, 0).parent.mkdir(parents=True)
    for _, size, part in dl.segments(path):
        part.write_bytes(b"x" * size)
    with pytest.raises(RuntimeError, match="SHA-256"):
        dl.download(path, digest, 1, None)
    assert not path.exists()
    assert dl.chunk_path(path, 0).exists()
    path.write_bytes(content[::-1])
    with pytest.raises(RuntimeError, match="existing archive"):
        dl.download(path, digest, 1, None)
    assert path.read_bytes() == content[::-1]


@pytest.mark.parametrize("status,tries", [(403, 1), (200, 6), (206, 6)])
def test_rejects_expired_link_ignored_range_and_truncation(
    archive, monkeypatch, status, tries
):
    path, _, _ = archive
    job = next(dl.segments(path))
    job[2].parent.mkdir(parents=True)
    calls = []

    def get(*args, **kwargs):
        calls.append(1)
        return Response(status, b"a", "bytes 0-3/10")

    monkeypatch.setattr(dl.requests, "get", get)
    monkeypatch.setattr(dl.time, "sleep", lambda _: None)
    with pytest.raises(RuntimeError) as exc:
        dl.fetch_chunk("private-link", 10, job)
    assert "private-link" not in str(exc.value)
    assert len(calls) == tries
    assert not list(job[2].parent.iterdir())


def test_verify_missing_does_not_download(archive, monkeypatch):
    monkeypatch.setattr(
        dl, "signed_url", lambda _: pytest.fail("unexpected network access")
    )
    with pytest.raises(RuntimeError, match="Missing"):
        dl.worker(
            SimpleNamespace(only="bvh", status=False, verify_only=True, workers=1), None
        )


def test_ssh_only_passes_links_via_stdin(archive, monkeypatch):
    monkeypatch.setattr(dl, "signed_url", lambda _: "private-link")

    def run(cmd, *, input, check):
        assert cmd[0] == "ssh" and "--detach" in cmd[-1]
        assert "private-link" not in " ".join(cmd)
        assert json.loads(input) == {dl.BVH: "private-link"}
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(dl.subprocess, "run", run)
    opts = SimpleNamespace(
        ssh="user@node",
        remote_dir="/mnt/project",
        port=34,
        identity=Path("/key"),
        detach=True,
        workers=1,
        only="bvh",
    )
    assert dl.launch(opts) == 0


def test_real_manifest():
    assert len(dl.archives("smpl")) == 7
    assert len(dl.archives("bvh")) == 1
    assert {path.name for path, _ in dl.archives("all")} == set(dl.SIZES)
