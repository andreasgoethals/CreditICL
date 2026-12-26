"""Local environment ownership, scratch isolation and ignored secrets."""

import hashlib
import os
import subprocess
from pathlib import Path

import pytest

from src.utils import dev, paths


@pytest.fixture
def project(tmp_path, monkeypatch):
    home = tmp_path.resolve()
    repo = home / "src" / "CreditICL"
    repo.mkdir(parents=True)
    (repo / ".git").mkdir()
    # The real managed test directory already has an owner above this fake home.
    # Hide only that outer registration. Markers in the fixture still apply.
    exists = Path.exists
    outer = {parent / ".project-root" for parent in home.parents}
    monkeypatch.setattr(Path, "exists", lambda path: path not in outer and exists(path))
    monkeypatch.setattr(Path, "home", lambda: home)
    monkeypatch.setattr(paths, "REPO_ROOT", repo)
    for var in ("VSC_DATA", "PROJECT_WORK_DIR", "PROJECT_RUN_DIR", "PROJECT_REPO_ROOT", "UV_CACHE_DIR"):
        monkeypatch.delenv(var, raising=False)
    work = paths.work_dir(claim=True)
    assert work == home / "Project Work" / "CreditICL"
    return repo, work


def test_local_env_files_stay_private_and_examples_trackable(tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    (tmp_path / ".gitignore").write_bytes((paths.REPO_ROOT / ".gitignore").read_bytes())
    for name in (".env", ".env.local", ".env.production", "src/.env.development.local",
                 ".env.example", ".env.sample", ".env.production.example", "src/.env.template"):
        result = subprocess.run(["git", "-c", "core.excludesFile=", "check-ignore", "--no-index", "-q", name],
                                cwd=tmp_path)
        assert result.returncode == int(name.endswith((".example", ".sample", ".template"))), name


@pytest.mark.parametrize("linked", [True, False])
def test_nested_environments_match_checkout_key(project, monkeypatch, linked):
    main, work = project
    repo = (main.parent if linked else work / "builds") / "new"
    repo.mkdir(parents=True)
    if linked:
        (repo / ".git").write_text("gitdir: placeholder")
        monkeypatch.setattr(subprocess, "check_output", lambda *a, **k: str(main / ".git"))
    monkeypatch.setattr(paths, "REPO_ROOT", repo)
    key = hashlib.sha256(os.path.normcase(str(repo)).encode()).hexdigest()[:12]
    nested = work / "checkouts" / key
    assert paths.work_dir() == nested and not nested.exists()
    env = dev.environment()
    assert Path(env["UV_PROJECT_ENVIRONMENT"]) == nested / ".venv"
    assert Path(env["PAPER_BUILD_DIR"]) == nested / "build/paper"
    assert Path(env["UV_CACHE_DIR"]) == work.parent / "_Shared" / "Package Cache" / "uv"
    assert env["UV_LINK_MODE"] == "copy"
    assert Path((nested / ".project-root").read_text().strip()) == repo
    monkeypatch.setenv("PROJECT_WORK_DIR", str(work))
    with pytest.raises(ValueError, match="nested"):
        paths.work_dir(claim=True)


def test_parent_and_checkout_markers_must_match(project, monkeypatch):
    main, work = project
    child = main.parent / "linked"
    child.mkdir()
    (child / ".git").touch()
    monkeypatch.setattr(paths, "REPO_ROOT", child)
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **k: str(main / ".git"))
    nested = paths.work_dir(claim=True)
    (nested / ".project-root").write_text(str(main))
    with pytest.raises(ValueError, match="another checkout"):
        paths.work_dir()
    (work / ".project-root").write_text(str(main.parent))
    with pytest.raises(ValueError, match="another project"):
        paths.work_dir()


def test_managed_run_owns_temp_but_never_the_environment(project, monkeypatch):
    main, work = project
    scratch = work / "agents" / "codex" / "run-unit" / "scratch"
    scratch.mkdir(parents=True)
    monkeypatch.setenv("PROJECT_REPO_ROOT", str(main))
    monkeypatch.setenv("PROJECT_RUN_DIR", str(scratch))
    env = dev.environment()
    for name in ("TEMP", "TMP", "TMPDIR"):
        assert Path(env[name]) == scratch
    assert Path(env["JUPYTER_RUNTIME_DIR"]) == scratch / "jupyter"
    assert Path(env["PAPER_BUILD_DIR"]) == scratch / "build/paper"
    assert Path(env["UV_PROJECT_ENVIRONMENT"]) == work / ".venv"
    monkeypatch.setenv("PROJECT_RUN_DIR", str(work / "recovery"))
    with pytest.raises(ValueError, match="scratch"):
        dev.environment()
