"""Regression tests for publication and deployment failure paths."""

import json
import sys

import pytest

from src.utils import deploy, paths
from src.utils import run_notebooks as runner


def test_failed_notebook_preserves_accepted_copy(tmp_path, monkeypatch):
    source = tmp_path / "report.ipynb"
    source.write_bytes(b"accepted")
    monkeypatch.setattr(runner, "notebook_path", lambda name: source)
    monkeypatch.setattr(runner, "figures_dir", lambda name: tmp_path / "fig")
    monkeypatch.setattr(runner, "_execute", lambda *args: ({}, "", "failed cell"))
    assert not runner.run_one("report").ok
    assert source.read_bytes() == b"accepted"


@pytest.mark.parametrize("name", ["..", ".", "../other", "x/y", "x\\y", "C:invalid", ""])
def test_figure_folder_cannot_escape(name):
    with pytest.raises(ValueError):
        paths.figures_dir(name)


def test_manually_supplied_pdf_survives(isolated_output):
    from src.visualize.figures import FigureSaver

    folder = FigureSaver("report").folder
    paper = folder / "paper.pdf"
    paper.write_bytes(b"author")
    FigureSaver("report")
    assert paper.read_bytes() == b"author"


def test_deploy_claims_receipt_once_for_exact_commit(tmp_path, monkeypatch):
    receipt = tmp_path / "record.json"
    monkeypatch.setattr(sys, "argv", ["deploy", "--run", "--record", str(receipt)])
    monkeypatch.setattr(deploy.subprocess, "check_output", lambda *a, **k: "a" * 40)
    monkeypatch.setenv("CREDITICL_EXPECTED_COMMIT", "b" * 40)
    calls = []

    def pipeline(record, save):
        assert json.loads(receipt.read_text()) == record
        calls.append(True)
        record["status"] = "COMPLETE"
        save(record)

    monkeypatch.setattr(deploy, "pipeline", pipeline)
    with pytest.raises(SystemExit):
        deploy.main()
    assert not receipt.exists()
    monkeypatch.setenv("CREDITICL_EXPECTED_COMMIT", "a" * 40)
    deploy.main()
    with pytest.raises(FileExistsError):
        deploy.main()
    assert calls == [True]
    assert json.loads(receipt.read_text())["status"] == "COMPLETE"


def test_reset_does_not_remove_snapshot(isolated_output):
    from src.utils import clean_run

    batch = paths.outputs_dir() / "snapshots" / "v1"
    batch.mkdir(parents=True)
    artifact = batch / "tables.zip"
    artifact.write_bytes(b"evidence")
    clean_run.wipe(paths.outputs_dir())
    assert artifact.read_bytes() == b"evidence"
    with pytest.raises(RuntimeError, match="snapshots"):
        clean_run.reset_output(clean=True)
    assert artifact.read_bytes() == b"evidence"
