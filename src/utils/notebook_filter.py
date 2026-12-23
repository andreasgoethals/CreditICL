"""Git clean filter for this checkout's reviewed, text-only notebook publication."""

import json
import shlex
import subprocess
import sys
from pathlib import Path


def publication_notebook(notebook: dict) -> dict:
    """Keep local plots and diagnostics out of the index. Preserve sources and counts."""
    cells = []
    for cell in notebook["cells"]:
        if "outputs" in cell:
            outputs = [
                record for record in cell["outputs"]
                if record.get("name") != "stderr" and record.get("output_type") != "error"
                and not any(mime.startswith("image/") or mime == "application/pdf"
                            for mime in record.get("data", {}))
            ]
            cell = {**cell, "outputs": outputs}
        cells.append(cell)
    return {**notebook, "cells": cells}


def install() -> None:
    """Install a fixed copy so changing branches cannot change the active filter code."""
    root = Path(__file__).resolve().parents[2]
    git = ["git", "-C", str(root)]
    git_dir = Path(subprocess.check_output([*git, "rev-parse", "--absolute-git-dir"], text=True).strip())
    script = git_dir / "crediticl_notebook.py"
    if script.is_symlink():
        raise ValueError("Refusing to overwrite a linked notebook filter")
    script.write_bytes(Path(__file__).read_bytes())
    command = shlex.join([Path(sys.executable).as_posix(), "-IB", script.as_posix()])
    for key, value in (("clean", command), ("smudge", "cat"), ("required", "true")):
        subprocess.run([*git, "config", "--local", f"filter.crediticl-notebook.{key}", value], check=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["--install"]:
        install()
    elif len(sys.argv) == 1:
        public = publication_notebook(json.load(sys.stdin.buffer))
        sys.stdout.buffer.write((json.dumps(public, ensure_ascii=False, indent=1) + "\n").encode())
    else:
        raise SystemExit("Expected --install or notebook JSON on stdin")
