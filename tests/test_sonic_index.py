import hashlib
import json

import pytest

from scripts.index_sonic_train import build


def test_training_index(tmp_path):
    rows = [
        {"key": key, "split": split, "frames": 100}
        for key, split in [("z", "train"), ("a", "train"), ("v", "val")]
    ]
    data = "".join(json.dumps(row) + "\n" for row in rows).encode()
    (tmp_path / "manifest.jsonl").write_bytes(data)
    (tmp_path / "READY.json").write_text(
        json.dumps({"train": 2, "manifest": hashlib.sha256(data).hexdigest()})
    )
    for row in rows:
        for branch in ("smpl", "robot"):
            path = tmp_path / row["split"] / branch
            path.mkdir(parents=True, exist_ok=True)
            (path / (row["key"] + ".pkl")).touch()
    build(tmp_path)
    build(tmp_path)
    path = tmp_path / "train/semantic_manifest.jsonl"
    clips = [json.loads(line)["variants"][0] for line in path.read_text().splitlines()]
    assert [r["output_key"] for r in clips] == ["a", "z"]
    assert all(r["fps"] == 50 and r["frames"] == 100 for r in clips)
    path.write_text("bad")
    with pytest.raises(FileExistsError):
        build(tmp_path)
    (tmp_path / "train/smpl/a.pkl").unlink()
    with pytest.raises(ValueError):
        build(tmp_path)


def test_lazy_pairs(tmp_path):
    import pickle

    from scripts.sonic_pairs import verify_pairs

    data = b'{"key":"A.foo","split":"train"}\n{"key":"B","split":"val"}\n'
    (tmp_path / "manifest.jsonl").write_bytes(data)
    (tmp_path / "READY.json").write_text(
        json.dumps({"train": 1, "manifest": hashlib.sha256(data).hexdigest()})
    )
    for branch in ("smpl", "robot"):
        path = tmp_path / "train" / branch
        path.mkdir(parents=True)
        (path / "A.foo.pkl").touch()
    index = tmp_path / "smpl_paths.pkl"
    verify_pairs(tmp_path, index)
    assert pickle.loads(index.read_bytes()) == {
        "A.foo": {"seq": "A.foo", "path": str(tmp_path / "train/smpl/A.foo.pkl")}
    }
    with pytest.raises(FileExistsError):
        verify_pairs(tmp_path, index)
    for branch in ("smpl", "robot"):
        path = tmp_path / "train" / branch
        (path / "A.foo.pkl").rename(path / "B.pkl")
    with pytest.raises(ValueError):
        verify_pairs(tmp_path)
