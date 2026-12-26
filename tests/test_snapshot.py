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


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    monkeypatch.setattr(snapshot, "work_dir", lambda **kwargs: tmp_path / "work")
    monkeypatch.delenv("CREDITICL_ANALYSIS_VIEW", raising=False)
    batch = tmp_path / "batch"
    snapshot.publish(fixture(tmp_path), batch, revision="test")
    return batch, snapshot.prepare(batch, "v1")


def test_discard_and_regenerate_view(prepared, monkeypatch):
    batch, root = prepared
    with monkeypatch.context() as patch:
        patch.setenv("CREDITICL_ANALYSIS_VIEW", "v1")
        with pytest.raises(ValueError, match="Deselect"):
            snapshot.discard(batch, "v1")
    before = {p.name: snapshot.digest(p) for p in batch.iterdir()}
    contents = {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    snapshot.discard(batch, "v1")
    assert not root.exists()
    assert {p.name: snapshot.digest(p) for p in batch.iterdir()} == before
    assert snapshot.prepare(batch, "v1") == root
    assert contents == {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}


@pytest.mark.parametrize("damage", ["extra", "empty", "marker", "modified", "missing", "archive", "link"])
def test_discard_checks_everything_before_deletion(prepared, damage):
    batch, root = prepared
    log = root / "experiment_1/logs/failed.log"
    if damage == "extra":
        (log.parent / "notes.txt").write_text("keep")
    elif damage == "empty":
        (root / "extra").mkdir()
    elif damage == "marker":
        (root / ".verified.json").write_text("{}")
    elif damage == "modified":
        log.write_bytes(b"x" * log.stat().st_size)
    elif damage == "missing":
        log.unlink()
    elif damage == "archive":
        (batch / "evidence.zip").write_bytes(b"broken")
    elif damage == "link":
        (root.parent / "other").hardlink_to(log)
    before = list(root.rglob("*"))
    with pytest.raises((ValueError, FileNotFoundError)):
        snapshot.discard(batch, "v1")
    assert sorted(root.rglob("*")) == sorted(before)


@pytest.mark.parametrize("collision", [False, True])
def test_restore_retries_sharing_locks_without_overwriting(tmp_path, monkeypatch, collision):
    batch, target = tmp_path / "batch", tmp_path / "restore"
    snapshot.publish(fixture(tmp_path), batch, revision="test")
    rename = Path.rename
    calls = []

    def interrupted(stage, destination):
        calls.append(destination)
        if len(calls) == 1:
            if collision:
                destination.mkdir()
            error = PermissionError("locked")
            error.winerror = 5
            raise error
        return rename(stage, destination)

    monkeypatch.setattr(Path, "rename", interrupted)
    if collision:
        with pytest.raises(FileExistsError):
            snapshot.verify(batch, target)
        assert not list(target.iterdir())
        assert calls == [target]
    else:
        assert snapshot.verify(batch, target) == snapshot.inventory(target)
        assert calls == [target, target]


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
