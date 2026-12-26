"""Immutable analysis batches. Original file bytes preserve types, precision and order."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
import time
import zipfile
from pathlib import Path

from src.utils.paths import checked_child, reject_links, work_dir
from src.utils.result_manifest import analysis_manifest

PARTS = ("tables.zip", "evidence.zip")
INDEX = "index.json"


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def partition(name: str) -> str:
    return "tables.zip" if name.endswith((".csv", ".jsonl")) else "evidence.zip"


def check_members(rows: list[dict]) -> None:
    # Only published Exp0 check reports can have data/weights in a directory name.
    plan = analysis_manifest({"members": rows})
    if not rows or plan["files"] != len(rows):
        raise ValueError("Empty, duplicate or excluded analysis member")
    names = {row["path"].casefold() for row in rows}
    for name in names:
        if any(p.as_posix() in names for p in Path(name).parents):
            raise ValueError("File and folder destinations conflict")


def inventory(root: Path) -> list[dict]:
    reject_links(root)
    rows = []
    for path in sorted(root.rglob("*"), key=lambda p: p.as_posix()):
        reject_links(path)
        if path.is_file():
            rows.append(
                {
                    "path": path.relative_to(root).as_posix(),
                    "bytes": path.stat().st_size,
                    "sha256": digest(path),
                }
            )
    check_members(rows)
    return rows


def verify(batch: Path, destination: Path | None = None) -> list[dict]:
    """Independently stream every member and optionally restore to a fresh directory."""
    return _restore(batch, destination, mark=False)


def _finish_stage(stage: Path, destination: Path) -> None:
    """Retry brief Windows sharing locks while preserving the fresh-target rule."""
    for attempt in range(5):
        if destination.exists():
            raise FileExistsError(destination)
        try:
            stage.rename(destination)
            return
        except PermissionError as exc:
            if getattr(exc, "winerror", None) not in (5, 32, 33) or attempt == 4:
                raise
            time.sleep(0.05 * 2**attempt)


def _restore(batch: Path, destination: Path | None, *, mark: bool) -> list[dict]:
    reject_links(batch)
    if destination is None:
        return _verify(batch, None)
    reject_links(destination)
    if destination.resolve().is_relative_to(batch.resolve()):
        raise ValueError("Restore outside the immutable batch")
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Failed restores retain their own staging evidence and never claim the final name.
    stage = Path(tempfile.mkdtemp(prefix=".restoring-", dir=destination.parent))
    reject_links(batch / INDEX)
    before = digest(batch / INDEX)
    rows = _verify(batch, stage)
    if digest(batch / INDEX) != before:
        raise ValueError("Index changed during restore")
    if mark:
        marker = {"index_sha256": before, "files": len(rows)}
        with (stage / ".verified.json").open("x", encoding="utf-8") as handle:
            json.dump(marker, handle)
    _finish_stage(stage, destination)
    return rows


def _verify(batch: Path, destination: Path | None) -> list[dict]:
    if {p.name for p in batch.iterdir()} != {*PARTS, INDEX}:
        raise ValueError("Unexpected or missing snapshot files")
    for p in batch.iterdir():
        reject_links(p)
    index = json.loads((batch / INDEX).read_text("utf-8"))
    rows = index["members"]
    if index["schema"] != 1 or set(index["archives"]) != set(PARTS):
        raise ValueError("Unknown snapshot format")
    check_members(rows)
    for part in PARTS:
        path = batch / part
        if digest(path) != index["archives"][part]:
            raise ValueError("Archive hash mismatch")
        with zipfile.ZipFile(path) as archive:
            selected = [r for r in rows if partition(r["path"]) == part]
            if archive.namelist() != [r["path"] for r in selected]:
                raise ValueError("Unexpected members or order")
            for row in selected:
                name = row["path"]
                if archive.getinfo(name).file_size != row["bytes"]:
                    raise ValueError("Member length mismatch")
                with archive.open(name) as stream:
                    if destination is None:
                        actual = hashlib.file_digest(stream, "sha256").hexdigest()
                    else:
                        target = destination / name
                        reject_links(target)
                        target.parent.mkdir(parents=True, exist_ok=True)
                        with target.open("xb") as out:
                            shutil.copyfileobj(stream, out, length=1024 * 1024)
                        actual = digest(target)
                if actual != row["sha256"]:
                    raise ValueError("Member hash mismatch")
    return rows


def publish(source: Path, batch: Path, *, revision: str) -> None:
    """One writer, new version only. Readers never see a partially written batch."""
    reject_links(batch)
    if batch.resolve().is_relative_to(source.resolve()):
        raise ValueError("Publish outside the input tree")
    if batch.exists():
        raise FileExistsError(batch)
    rows = inventory(source)

    def read(row):
        return (source / row["path"]).open("rb")

    def confirm():
        if inventory(source) != rows:
            raise ValueError("Source changed during publication")

    _publish(rows, read, batch, revision, confirm)


def _publish(rows, read, batch, revision, confirm):
    """Stream from a frozen source, then recheck it before the directory rename."""
    check_members(rows)
    reject_links(batch)
    if batch.exists():
        raise FileExistsError(batch)
    batch.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".building-", dir=batch.parent))
    archives = {}
    for part in PARTS:
        with zipfile.ZipFile(stage / part, "x") as archive:
            for row in rows:
                if partition(row["path"]) != part:
                    continue
                info = zipfile.ZipInfo(row["path"])
                info.create_system = 3
                info.compress_type = zipfile.ZIP_DEFLATED
                with read(row) as stream, archive.open(info, "w", force_zip64=True) as out:
                    shutil.copyfileobj(stream, out, length=1024 * 1024)
        archives[part] = digest(stage / part)
    index = {"schema": 1, "revision": revision, "archives": archives, "members": rows}
    (stage / INDEX).write_text(json.dumps(index, sort_keys=True) + "\n", "utf-8", newline="\n")
    confirm()
    if verify(stage) != rows:
        raise ValueError("Source changed during publication")
    _finish_stage(stage, batch)


def prepare(batch: Path, version: str) -> Path:
    """Materialize an isolated, replaceable view for Path-based analysis consumers."""
    if "/" in version:
        raise ValueError("Use a single version identifier")
    destination = checked_child(work_dir(claim=True), "analysis", version)
    _restore(batch, destination, mark=True)
    return destination


def discard(batch: Path, version: str) -> None:
    """Remove only an idle, unchanged local view with a fully verified source."""
    if "/" in version:
        raise ValueError("Use a single version identifier")
    root = checked_child(work_dir(), "analysis", version)
    active = os.environ.get("CREDITICL_ANALYSIS_VIEW")
    if active and root == root.parent / active:
        raise ValueError("Deselect the analysis view before cleanup")
    marker = root / ".verified.json"
    reject_links(marker)
    index = batch / INDEX
    reject_links(index)
    expected = digest(index)
    rows = verify(batch)
    if json.loads(marker.read_text("utf-8")) != {"index_sha256": expected, "files": len(rows)}:
        raise ValueError("Analysis view does not match this snapshot")

    # Never recursively delete an analysis tree. Validate the entire inventory
    # before unlinking anything, and leave anything added during cleanup alone.
    files = {root / row["path"]: row["sha256"] for row in rows}
    folders = {parent for path in files for parent in path.parents if parent.is_relative_to(root)}
    pending = [root]
    while pending:
        for path in pending.pop().iterdir():
            reject_links(path)
            if path in folders and path.is_dir():
                pending.append(path)
            elif path != marker and path not in files:
                raise ValueError(f"Unexpected analysis entry: {path}")
            elif not path.is_file() or path.stat().st_nlink != 1:
                raise ValueError(f"Unsafe analysis file: {path}")
    for path, checksum in files.items():
        if digest(path) != checksum:
            raise ValueError(f"Modified analysis file: {path}")
    if digest(index) != expected:
        raise ValueError("Index changed during cleanup")
    marker.unlink()
    for path in files:
        path.unlink()
    for folder in sorted(folders, key=lambda p: len(p.parts), reverse=True):
        folder.rmdir()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="action", required=True)
    pack = modes.add_parser("publish")
    pack.add_argument("source", type=Path)
    pack.add_argument("--revision", required=True)
    for command in (pack, modes.add_parser("verify"), modes.add_parser("restore")):
        command.add_argument("batch", type=Path)
    modes.choices["restore"].add_argument("destination", type=Path)
    for action in ("prepare", "discard"):
        view = modes.add_parser(action)
        view.add_argument("batch", type=Path)
        view.add_argument("version")
    args = parser.parse_args()
    if args.action == "discard":
        discard(args.batch, args.version)
        print(f"Removed verified analysis view {args.version}")
        return
    if args.action == "prepare":
        print(prepare(args.batch, args.version))
        return
    if args.action == "publish":
        publish(args.source, args.batch, revision=args.revision)
    else:
        rows = verify(args.batch, getattr(args, "destination", None))
        print(f"Verified {len(rows)} files, {sum(row['bytes'] for row in rows)} bytes")


if __name__ == "__main__":
    main()
