# Came with the template, and worth keeping: these pin the two documented contracts — notebooks
# discovered alphabetically, and `All_Results.md` sorted alphabetically with each block verbatim.
# This project's runner deviates from the template's in one way: it executes each notebook in a
# Jupyter kernel and saves the outputs into the notebook, instead of running a flattened copy.
"""`src/utils/run_notebooks.py` — the runner and the two summary documents.

The end-to-end test executes a real one-cell notebook in a subprocess. It is marked `slow`
because it is, and it is here anyway: the runner's whole job is that a notebook produces
the same files whether a person or a script runs it, and only an actual execution shows that.
"""

from __future__ import annotations

import json

import pytest

from src.utils import run_notebooks as rn


def make_notebook(path, cells: list[str]) -> None:
    """Write a minimal but valid .ipynb."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "cells": [
                    {"cell_type": "code", "source": [c], "metadata": {}, "outputs": [],
                     "execution_count": None}
                    for c in cells
                ],
                "metadata": {},
                "nbformat": 4,
                "nbformat_minor": 5,
            }
        ),
        encoding="utf-8",
    )


def test_discovery_is_alphabetical(tmp_path, monkeypatch) -> None:
    """Alphabetical order is also the order both summary documents use, so it has to be
    stable — and discovered rather than listed, because a hard-coded list stops covering a
    notebook someone added."""
    monkeypatch.setattr(rn, "notebooks_dir", lambda: tmp_path)
    for name in ("zeta", "alpha", "mid"):
        make_notebook(tmp_path / f"{name}.ipynb", ["print(1)"])
    assert rn.discover() == ("alpha", "mid", "zeta")


def test_discovery_can_be_overridden_for_a_partial_rerun(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(rn, "notebooks_dir", lambda: tmp_path)
    assert rn.discover(("only_this",)) == ("only_this",)


# -- the project's chapter folders (a deviation from the template's flat notebooks/) ----------


def test_discovery_recurses_into_chapter_folders(tmp_path, monkeypatch) -> None:
    """Notebooks live in `0. General/`, `1. Experiment 1/`, ... — a flat glob finds none of them.
    Checkpoint copies are skipped, and the order stays alphabetical by stem across folders."""
    monkeypatch.setattr(rn, "notebooks_dir", lambda: tmp_path)
    make_notebook(tmp_path / "1. Experiment 1" / "1.1_train.ipynb", ["print(1)"])
    make_notebook(tmp_path / "0. General" / "0.1_data.ipynb", ["print(1)"])
    make_notebook(tmp_path / "0. General" / ".ipynb_checkpoints" / "0.1_data-checkpoint.ipynb",
                  ["print(1)"])
    assert rn.discover() == ("0.1_data", "1.1_train")
    assert rn.notebook_path("1.1_train") == tmp_path / "1. Experiment 1" / "1.1_train.ipynb"
    assert rn.notebook_path("nope") is None
    assert rn.chapter_of("0.1_data") == "0. General"


def test_a_duplicated_stem_across_folders_is_refused(tmp_path, monkeypatch) -> None:
    """Two notebooks named `x` would share `output/figures/x/`, and each clears the other's
    figures on construction — silently. Refuse it at discovery instead."""
    monkeypatch.setattr(rn, "notebooks_dir", lambda: tmp_path)
    make_notebook(tmp_path / "a" / "x.ipynb", ["print(1)"])
    make_notebook(tmp_path / "b" / "x.ipynb", ["print(1)"])
    with pytest.raises(ValueError, match="unique"):
        rn.discover()


def test_summaries_carry_a_chapter_divider_per_folder(isolated_output, monkeypatch, tmp_path) -> None:
    """Both documents read in chapters, while each notebook keeps its own `##` block."""
    from src.utils.paths import figures_dir

    nb_dir = tmp_path / "nbs"
    monkeypatch.setattr(rn, "notebooks_dir", lambda: nb_dir)
    for chapter, name in (("0. General", "0.1_a"), ("1. Experiment 1", "1.1_b")):
        make_notebook(nb_dir / chapter / f"{name}.ipynb", ["print(1)"])
        folder = figures_dir(name)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / rn.STDOUT_FILE).write_text(f"SUMMARY {name}", encoding="utf-8")
        (folder / "_figures.json").write_text("[]", encoding="utf-8")
    results = rn.write_all_results(("1.1_b", "0.1_a")).read_text(encoding="utf-8")
    assert results.index("# 0. General") < results.index("## 0.1_a") < results.index("# 1. Experiment 1")
    captions = rn.write_captions(("0.1_a", "1.1_b")).read_text(encoding="utf-8")
    assert captions.index("# 0. General") < captions.index("## 0.1_a") < captions.index("## 1.1_b")


@pytest.mark.slow
def test_a_notebook_runs_in_a_kernel_and_keeps_its_outputs(tmp_path) -> None:
    """THE point of running in a kernel: the notebook FILE ends up holding its outputs — printed
    text and inline figures — so opening it shows the run. Magics work, as in Jupyter, and a
    markdown cell is left alone."""
    nb_path = tmp_path / "nb.ipynb"
    make_notebook(nb_path, ["%time x = 21", "print(x * 2)",
                            "import matplotlib.pyplot as plt\nplt.plot([0, 1], [0, 1]);"])
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    nb["cells"].insert(1, {"cell_type": "markdown", "metadata": {}, "source": ["# a heading"]})
    nb_path.write_text(json.dumps(nb), encoding="utf-8")

    executed, printed, error = rn._execute(nb_path, timeout=120)
    assert error == ""
    code = [c for c in executed["cells"] if c["cell_type"] == "code"]
    assert [c["execution_count"] for c in code] == [1, 2, 3]
    assert code[1]["outputs"] == [{"output_type": "stream", "name": "stdout", "text": "42\n"}]
    assert any("image/png" in o.get("data", {}) for o in code[2]["outputs"]), "no inline figure"
    assert "42" in printed
    assert executed["cells"][1] == {"cell_type": "markdown", "metadata": {}, "source": ["# a heading"]}


@pytest.mark.slow
def test_a_failing_cell_stops_the_run_and_the_error_is_kept(tmp_path) -> None:
    """Like *Run All*: nothing runs after the failing cell, and the saved notebook shows the
    error where it happened."""
    nb_path = tmp_path / "nb.ipynb"
    make_notebook(nb_path, ["print('before')", "1 / 0", "print('never')"])
    executed, printed, error = rn._execute(nb_path, timeout=120)
    assert "ZeroDivisionError" in error
    code = executed["cells"]
    assert code[1]["outputs"][0]["output_type"] == "error"
    assert code[2]["outputs"] == [] and code[2]["execution_count"] is None
    assert printed == "before\n"


def test_only_accepts_a_stem_or_its_start(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(rn, "notebooks_dir", lambda: tmp_path)
    for name in ("0.1_explore", "1.1_train", "1.3_results", "2.1_tune"):
        make_notebook(tmp_path / f"{name}.ipynb", ["print(1)"])
    assert rn.select(("1.",)) == ("1.1_train", "1.3_results")
    assert rn.select(("1.3", "0.1_explore")) == ("1.3_results", "0.1_explore")
    assert rn.select(("nope",)) == ("nope",), "an unmatched name is kept, so the run reports it"


def test_a_partial_run_keeps_the_other_notebooks_summaries(isolated_output) -> None:
    """`--only 1.3` used to rebuild All_Results.md from the executed notebook alone, deleting
    every other block; a notebook not run keeps the block it had."""
    from src.utils.paths import figures_dir

    for name, text in (("a", "OLD A"), ("b", "OLD B")):
        folder = figures_dir(name)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / rn.STDOUT_FILE).write_text(text, encoding="utf-8")
    rn.write_all_results(("a", "b"))
    rn._cleanup(("a", "b"))
    assert rn.previous_blocks() == {"a": "OLD A", "b": "OLD B"}

    (figures_dir("b") / rn.STDOUT_FILE).write_text("NEW B", encoding="utf-8")  # only b re-ran
    (figures_dir("a") / rn.STDOUT_FILE).write_text("STALE", encoding="utf-8")
    written = rn.write_all_results(("a", "b"), keep={"a": rn.previous_blocks()["a"]})
    text = written.read_text(encoding="utf-8")
    assert "OLD A" in text and "NEW B" in text and "OLD B" not in text


def test_captions_are_grouped_per_notebook_in_order(isolated_output, monkeypatch) -> None:
    """ONE CAPTIONS.md for the project, built from each notebook's manifest — so it can be
    regenerated after an interactive run without executing anything."""
    from src.utils.paths import figures_dir

    for name, entries in {
        "b_second": [{"index": 1, "stem": "01_x", "name": "x", "caption": "Caption X."}],
        "a_first": [
            {"index": 1, "stem": "01_p", "name": "p", "caption": "Caption P."},
            {"index": 2, "stem": "02_q", "name": "q", "caption": "Caption Q."},
        ],
    }.items():
        folder = figures_dir(name)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "_figures.json").write_text(json.dumps(entries), encoding="utf-8")

    text = rn.write_captions(("a_first", "b_second")).read_text(encoding="utf-8")
    assert text.index("## a_first") < text.index("## b_second")
    assert text.index("01_p") < text.index("02_q")
    for caption in ("Caption P.", "Caption Q.", "Caption X."):
        assert caption in text


def test_a_missing_caption_is_flagged_not_skipped(isolated_output) -> None:
    """A gap should be visible in the document that is supposed to contain it."""
    from src.utils.paths import figures_dir

    folder = figures_dir("nb")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "_figures.json").write_text(
        json.dumps([{"index": 1, "stem": "01_x", "name": "x", "caption": ""}]), encoding="utf-8"
    )
    assert "MISSING CAPTION" in rn.write_captions(("nb",)).read_text(encoding="utf-8")


def test_a_notebook_with_no_figures_still_gets_a_section(isolated_output) -> None:
    assert "_No figures produced._" in rn.write_captions(("empty",)).read_text(encoding="utf-8")


def test_all_results_is_sorted_alphabetically_by_notebook(isolated_output) -> None:
    """One block per notebook, verbatim, alphabetical — even when passed out of order."""
    from src.utils.paths import figures_dir

    for name, text in (("a", "SUMMARY A"), ("b", "SUMMARY B")):
        folder = figures_dir(name)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / rn.STDOUT_FILE).write_text(text, encoding="utf-8")

    # Passed b-then-a on purpose: the file must still come out a-then-b.
    written = rn.write_all_results(("b", "a")).read_text(encoding="utf-8")
    assert written.index("SUMMARY A") < written.index("SUMMARY B")
    assert written.index("## a") < written.index("## b")


def test_a_missing_notebook_is_reported_not_raised(isolated_output, monkeypatch) -> None:
    """One bad notebook must not take the other eleven down with it."""
    result = rn.run_one("does_not_exist")
    assert result.ok is False and "not found" in result.error


def test_summarise_says_where_everything_went() -> None:
    results = [
        rn.NotebookResult("ok_one", True, 1.2, 3),
        rn.NotebookResult("broken", False, 0.4, 0, "ValueError: nope"),
    ]
    text = rn.summarise(results)
    assert "OK" in text and "FAILED" in text and "ValueError: nope" in text
    assert "1/2 notebooks OK" in text
    assert rn.summarise([]) == "No notebooks found in notebooks/."


@pytest.mark.slow
def test_end_to_end_a_notebook_saves_its_own_figure(isolated_output, monkeypatch) -> None:
    """The property the whole design rests on: the NOTEBOOK writes the files, so a runner
    execution and an interactive Run All produce the same thing.

    `run_one` plus the two writers rather than `run_all`: the process pool starts a fresh
    interpreter that does not inherit monkeypatches, so a redirected `notebooks_dir` would
    be invisible to it. Environment variables ARE inherited, which is how `isolated_output`
    still keeps the figures out of the repository. `run_all` is exactly these three calls
    plus the pool, and each is covered.
    """
    from src.utils.paths import REPO_ROOT, figures_dir

    nb_dir = isolated_output / "notebooks"
    monkeypatch.setattr(rn, "notebooks_dir", lambda: nb_dir)
    monkeypatch.setattr(rn, "on_vsc", lambda: False)
    make_notebook(
        nb_dir / "smoke.ipynb",
        [
            "import sys\n"
            f"sys.path.insert(0, r{str(REPO_ROOT)!r})\n"
            "import matplotlib.pyplot as plt\n"
            "from src.visualize import figures, style\n"
            "style.apply()\n"
            "save = figures.FigureSaver('smoke')\n"
            "fig, ax = plt.subplots(figsize=style.figsize(style.WIDTH_HALF))\n"
            "ax.plot([0, 1], [0, 1])\n"
            "save(fig, 'line', caption='A line from (0,0) to (1,1).')\n"
            "print('SMOKE SUMMARY: 1 figure')\n"
        ],
    )
    result = rn.run_one("smoke")
    assert result.ok, result.error
    assert result.n_figures == 1
    folder = figures_dir("smoke")
    assert (folder / "01_line.pdf").is_file()
    assert not list(folder.glob("*.png"))  # PDF only

    # ...and the notebook FILE now holds the run: the inline figure and the printed summary.
    source = nb_dir / "smoke.ipynb"
    assert rn.executed_notebook_path(source) == source
    outputs = json.loads(rn.executed_notebook_path(source).read_text(encoding="utf-8"))["cells"][0]["outputs"]
    assert any("image/png" in o.get("data", {}) for o in outputs), "the figure is not in the notebook"
    assert any(o.get("name") == "stdout" and "SMOKE SUMMARY" in o["text"] for o in outputs)

    from src.utils.paths import all_results_path, captions_path

    rn.write_captions(("smoke",))
    rn.write_all_results(("smoke",))
    assert "A line from (0,0) to (1,1)." in captions_path().read_text(encoding="utf-8")
    assert "SMOKE SUMMARY: 1 figure" in all_results_path().read_text(encoding="utf-8")


def test_vsc_notebook_execution_keeps_publication_and_training_paths_separate(isolated_output, monkeypatch):
    from src.utils import paths
    source = isolated_output / "sources" / "2. Experiment 2" / "2.1_test.ipynb"
    source.parent.mkdir(parents=True)
    make_notebook(source, ["print('summary')"])
    original = source.read_bytes()
    monkeypatch.setattr(rn, "notebooks_dir", lambda: isolated_output / "sources")
    monkeypatch.setenv("CREDITICL_EXP0_ATTEMPT", "cpu_test")
    before = paths.run_checkpoints_dir("exp1_pd__s0")
    executed = json.loads(source.read_text(encoding="utf-8"))
    executed["cells"][0]["outputs"] = [{"output_type": "stream", "name": "stdout", "text": "summary"}]
    monkeypatch.setattr(rn, "_execute", lambda *a: (executed, "summary", ""))
    assert rn.run_one("2.1_test").ok
    assert source.read_bytes() == original
    root = paths.experiment_dir(0) / "notebooks"
    assert rn.executed_notebook_path(source) == root / "executed" / "2. Experiment 2" / source.name
    assert paths.figures_root() == root / "figures"
    assert paths.all_results_path().parent == paths.captions_path().parent == root
    assert paths.run_checkpoints_dir("exp1_pd__s0") == before


def test_local_notebook_publishing_stays_in_place(tmp_path, monkeypatch):
    monkeypatch.setattr(rn, "on_vsc", lambda: False)
    monkeypatch.delenv("CREDITICL_NOTEBOOK_OUTPUT_ROOT", raising=False)
    monkeypatch.setattr(rn, "notebooks_dir", lambda: tmp_path)
    source = tmp_path / "source.ipynb"
    source.write_text("original")
    text = {"output_type": "stream", "name": "stdout", "text": "OK"}
    image = {"output_type": "display_data", "data": {"image/svg+xml": "plot"}}
    executed = {"cells": [{"execution_count": 1, "outputs": [image, text]}]}
    monkeypatch.setattr(rn, "_execute", lambda *a: (executed, "OK", ""))
    monkeypatch.setattr(rn, "figures_dir", lambda name: tmp_path / "out" / name)
    assert rn.run_one("source").ok
    assert rn.executed_notebook_path(source) == source
    assert json.loads(source.read_text()) == executed
    assert not (tmp_path / "out" / "executed").exists()

    # An explicit review run must still leave the working notebook untouched.
    monkeypatch.setenv("CREDITICL_NOTEBOOK_OUTPUT_ROOT", str(tmp_path / "review"))
    original = source.read_bytes()
    executed["cells"][0]["execution_count"] = 2
    assert rn.run_one("source").ok
    assert source.read_bytes() == original
    assert json.loads((tmp_path / "review" / "executed" / source.name).read_text()) == executed


def test_git_filter_preserves_inline_png_source_text_and_counts():
    from src.utils.notebook_filter import publication_notebook

    text = {"output_type": "stream", "name": "stdout", "text": "OK"}
    image = {"output_type": "display_data", "data": {"image/png": "local"}}
    warning = {"output_type": "stream", "name": "stderr", "text": "local path"}
    cell = {"source": ["plot()"], "execution_count": 1, "outputs": [image, warning, text]}
    local = {"cells": [cell]}
    public = publication_notebook(local)
    assert public["cells"] == [{**cell, "outputs": [image, text]}]
    assert publication_notebook(public) == public
    assert local["cells"][0]["outputs"] == [image, warning, text]


def test_the_runner_starts_every_kernel_with_the_training_hash_seed():
    """Upstream orders its feature groups by Python's string hash; training fixes the seed, and so
    must the notebooks, or their numbers move from one run to the next (30-09-2026)."""
    from pathlib import Path

    from src.utils import run_notebooks

    source = Path(run_notebooks.__file__).read_text(encoding="utf-8")
    assert run_notebooks.HASH_SEED == "0"
    assert source.index('env["PYTHONHASHSEED"] = HASH_SEED') < source.index("start_new_kernel(")
