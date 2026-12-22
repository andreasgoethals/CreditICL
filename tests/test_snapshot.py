"""Lossless archive boundary and rollback tests using synthetic, non-private data."""

import hashlib
import json
from pathlib import Path

import pytest

from src.utils import snapshot
from src.utils.result_manifest import analysis_manifest


def fixture(root: Path) -> Path:
    source = root / "legacy"
    for name in [
        "experiment_2/benchmark/lgd/final.csv",
        "experiment_2/benchmark/ood/final.csv",
        "experiment_3/runs/seed1/progress.csv",
        "experiment_1/logs/failed.log",
        "experiment_0/report/validation.json",
        "reference/benchmark/receipts/base.json",
    ]:
        path = source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(
            b'fold,r2,label\r\n1,-0.00000000000000001,""\r\n2,,NA\r\n'
            if name.endswith(".csv")
            else b'{"ok":false}\n'
        )
    return source


def test_round_trip_and_repeatable_content(tmp_path):
    source = fixture(tmp_path)
    batch = tmp_path / "v1"
    snapshot.publish(source, batch, revision="test")
    expected = snapshot.inventory(source)
    restored = tmp_path / "restored"
    assert snapshot.verify(batch, restored) == snapshot.inventory(restored) == expected
    with pytest.raises(FileExistsError):
        snapshot.publish(source, batch, revision="test")
    with pytest.raises(FileExistsError):
        snapshot.verify(batch, restored)
    second = tmp_path / "v2"
    snapshot.publish(restored, second, revision="test")
    for path in batch.iterdir():
        assert path.read_bytes() == (second / path.name).read_bytes()


def test_interrupted_writer_keeps_readers_on_complete_version(tmp_path, monkeypatch):
    source = fixture(tmp_path)
    old = tmp_path / "v1"
    new = tmp_path / "v2"
    snapshot.publish(source, old, revision="one")
    expected = snapshot.verify(old)
    original = snapshot.shutil.copyfileobj

    def stop(*args, **kwargs):
        original(*args, **kwargs)
        assert not new.exists()
        assert snapshot.verify(old) == expected
        raise OSError("interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(snapshot.shutil, "copyfileobj", stop)
        with pytest.raises(OSError, match="interrupted"):
            snapshot.publish(source, new, revision="two")
    assert not new.exists()
    snapshot.publish(source, new, revision="two")
    assert snapshot.verify(old) == snapshot.verify(new) == expected


def test_tampering_and_exclusions(tmp_path):
    source = fixture(tmp_path)
    batch = tmp_path / "v1"
    snapshot.publish(source, batch, revision="test")
    part = batch / "tables.zip"
    part.write_bytes(part.read_bytes()[:-1])
    with pytest.raises(ValueError, match="hash"):
        snapshot.verify(batch)
    index = batch / "index.json"
    data = json.loads(index.read_text())
    data["members"].append(data["members"][0])
    index.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="duplicate"):
        snapshot.verify(batch)
    (source / "experiment_2" / "model.ckpt").write_bytes(b"fixture")
    with pytest.raises(ValueError, match="excluded"):
        snapshot.publish(source, tmp_path / "v2", revision="test")


def test_file_directory_collision_and_private_paths():
    def row(path):
        return {"path": path, "bytes": 0, "sha256": hashlib.sha256(b"").hexdigest()}

    for path in [
        "experiment_2/.private-data/site.json",
        "experiment_2/weights/model.json",
        "experiment_2/.backup/copy.json",
    ]:
        assert not analysis_manifest({"members": [row(path)]})["files"]
    pair = [row("logs/task.log"), row("logs/TASK.log/part.csv")]
    for order in (pair, pair[::-1]):
        with pytest.raises(ValueError, match="Conflicting"):
            analysis_manifest({"members": order})
