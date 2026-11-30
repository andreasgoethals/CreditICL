"""The output contract: one root, one captions file, one results file, PDF only.

These enforce the template's rules about generated output, because each one has already
been broken once: figures landed in three different places, captions were written per
folder instead of once, a `figures/` gitignore rule silently swallowed `output/figures/`
as well, and every figure was drawn about twice as wide as an A4 text block.

Captions are read out of the notebook source rather than from a central registry, which
is where they now live — passed to `FigureSaver.save(..., caption=...)` so a caption sits
next to the figure it describes and cannot go stale when that figure is renamed. Reading
the `.ipynb` means these checks run without executing anything.
"""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

from src.utils import paths  # noqa: E402
from src.utils.run_notebooks import discover, notebook_path  # noqa: E402
from src.visualize import figures, style  # noqa: E402

NOTEBOOKS = discover()

_SAVE_CALL = re.compile(r"FIGS\.save\(")


def _code(name: str) -> str:
    nb = json.loads(notebook_path(name).read_text(encoding="utf-8"))
    return "\n\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")


def _caption_for_backbone(node: ast.expr, backbone: str) -> str:
    """Render just the caption language used in notebooks, without executing a cell."""
    from src.visualize.continuation import BACKBONES

    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        return "".join(_caption_for_backbone(part, backbone) for part in node.values)
    if (isinstance(node, ast.FormattedValue) and node.format_spec is None and node.conversion == -1
            and ast.unparse(node.value) == "continuation.BACKBONES[backbone]"):
        return BACKBONES[backbone]
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _caption_for_backbone(node.left, backbone) + _caption_for_backbone(node.right, backbone)
    if isinstance(node, ast.IfExp) and ast.unparse(node.test) == "backbone == 'tabicl'":
        return _caption_for_backbone(node.body if backbone == "tabicl" else node.orelse, backbone)
    raise AssertionError(f"Unvalidated caption expression: {ast.unparse(node)}")


def _captions(name: str) -> list[set[str]]:
    """One item per save call, including every generated model/task variant."""
    from src.visualize.continuation import BACKBONES, trajectory_caption

    found = []
    code = "\n".join(line for line in _code(name).splitlines() if not line.lstrip().startswith("%"))
    for call in ast.walk(ast.parse(code)):
        if (not isinstance(call, ast.Call) or not isinstance(call.func, ast.Attribute)
                or not isinstance(call.func.value, ast.Name) or call.func.value.id != "FIGS"
                or call.func.attr != "save"):
            continue
        caption = next((kw.value for kw in call.keywords if kw.arg == "caption"), None)
        assert caption is not None, f"{name}: absent caption"
        if isinstance(caption, ast.Call) and ast.unparse(caption.func) == "continuation.trajectory_caption":
            experiment = 3 if name.startswith("3.") else 2
            tasks = ("pd", "lgd") if experiment == 3 else ("lgd" if "lgd" in name else "pd",)
            found.append({trajectory_caption(task, "r2" if task == "lgd" else "roc_auc", experiment=experiment)
                          for task in tasks})
        else:
            found.append({_caption_for_backbone(caption, model) for model in BACKBONES})
    return found


def _all_captions() -> dict[str, str]:
    return {f"{nb}[{i},{j}]": c for nb in NOTEBOOKS for i, variants in enumerate(_captions(nb))
            for j, c in enumerate(sorted(variants))}


def test_rendered_captions_match_their_notebook_source():
    for name in NOTEBOOKS:
        manifest = ROOT / "output CreditICL" / "figures" / name / "_figures.json"
        if manifest.is_file():
            valid = set().union(*_captions(name))
            for entry in json.loads(manifest.read_text(encoding="utf-8")):
                assert entry["caption"] in valid, f"{name}: stale caption for {entry['name']}"


# -- one output root ---------------------------------------------------------


def test_everything_generated_lives_under_output():
    roots = {paths.outputs_dir(), paths.big_outputs_dir()}
    for path in (
        paths.benchmark_dir(1, "pd"),
        paths.benchmark_dir(paths.REFERENCE, "ood"),
        paths.figures_dir("1.3_pd_results"),
        paths.logs_dir(),
        paths.logs_dir(2),
        paths.runs_dir(1),
        paths.all_results_path(),
        paths.captions_path(),
    ):
        assert any(root in path.parents for root in roots), f"{path} is outside {roots}"


def test_no_superseded_output_directories_at_the_repo_root():
    """`res/`, `results/`, `figures/` and `logs/` were all output roots at some point.
    Any of them reappearing means something is writing outside `output CreditICL/`."""
    for stale in ("res", "results", "figures", "logs"):
        assert not (ROOT / stale).exists(), (
            f"{stale}/ is back at the repo root — everything generated belongs under "
            f"output CreditICL/. Check src/utils/paths.py."
        )


def test_benchmarks_checkpoints_and_pools_go_to_project_storage():
    """30-09-2026: `$VSC_DATA` is 75 GiB for every project together, so the benchmark CSVs join the
    checkpoints and prior pools on project storage; job logs and run records — what a job appends
    to while it runs — stay on the small tier."""
    import importlib

    import src.utils.paths as p

    original = dict(__import__("os").environ)
    try:
        __import__("os").environ["CREDITICL_PROJECT_ROOT"] = str(ROOT / "_probe_staging")
        importlib.reload(p)
        for big in (p.run_checkpoints_dir("exp1_pd__a__s0"), p.prior_cache_root(), p.benchmark_dir(1, "pd"),
                    p.benchmark_dir("reference", "receipts")):
            assert "_probe_staging" in big.as_posix(), big
        for small in (p.logs_dir(1), p.logs_dir(), p.run_dir("exp1_pd__a__s0"), p.figures_root()):
            assert "_probe_staging" not in small.as_posix(), (
                f"{small} is appended to while a job runs and stays on the small tier"
            )
    finally:
        __import__("os").environ.clear()
        __import__("os").environ.update(original)
        importlib.reload(p)


def test_official_notebook_pdfs_are_committed_and_other_artifacts_stay_ignored():
    """A `figures/` rule without a leading slash previously matched `output/figures/` too
    and ignored everything under it."""
    gitignore = (ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "output CreditICL/**/*.pdf" in gitignore
    assert "!output CreditICL/figures/**/*.pdf" in gitignore
    for anchored in ("/figures/", "/results/", "/logs/", "/res/"):
        assert anchored in gitignore, (
            f"{anchored} must be anchored with a leading slash, or it also matches "
            f"output{anchored}"
        )


# -- figures are PDF, and sized for the page ---------------------------------


def test_figures_are_pdf_only():
    """The notebook displays each figure inline, so there is no second raster copy on disk
    to go stale. We wrote PNGs alongside for a while; the template is explicit that the
    inline render is the only raster there should be."""
    text = Path(figures.__file__).read_text(encoding="utf-8")
    assert 'format="pdf"' in text
    assert "png" not in text.lower(), "figures.py must not write a raster copy"
    assert figures._OWNED == ("*.pdf", "_figures.json", "_stdout.txt")


def test_no_png_is_produced_under_output():
    assert not list(paths.outputs_dir().rglob("*.png")), (
        "a PNG appeared under output CreditICL/ — figures are PDF only"
    )


def test_every_saved_pdf_fits_the_a4_text_block():
    """The failure this catches: figures were drawn 11-13 inches wide against a 6.30 inch
    text block, so the document would scale them to ~50% and take 9pt text to 4.5pt —
    under the ~7pt floor for print. Skips when nothing has been run yet."""
    pdfs = sorted(p for d in paths.all_figure_dirs() for p in d.glob("*.pdf"))
    if not pdfs:
        pytest.skip("no figures on disk; run python -m src.utils.run_notebooks")
    box = re.compile(rb"/MediaBox\s*\[\s*([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)")
    for pdf in pdfs:
        match = box.search(pdf.read_bytes()[:4000])
        assert match, f"{pdf.name}: no MediaBox"
        x0, y0, x1, y1 = (float(v) for v in match.groups())
        width, height = (x1 - x0) / 72, (y1 - y0) / 72
        assert width <= style.WIDTH_FULL + 0.05, (
            f"{pdf.name} is {width:.2f} in wide; the A4 text block is {style.WIDTH_FULL} in"
        )
        assert height <= style.MAX_HEIGHT + 0.05, (
            f"{pdf.name} is {height:.2f} in tall; the ceiling is {style.MAX_HEIGHT} in"
        )


def test_no_plot_function_hard_codes_a_figure_size():
    """A literal `figsize=(12, 4.6)` is correct on screen and twice the page in print. Sizes
    come from `style.figsize`/`grid_figsize`/`row_figsize` so the width can only be A4."""
    offenders = []
    for module in sorted((ROOT / "src" / "visualize").glob("*_plots.py")):
        for n, line in enumerate(module.read_text(encoding="utf-8").splitlines(), 1):
            if re.search(r"figsize=\(\s*[\d.]", line):
                offenders.append(f"{module.name}:{n}")
    assert not offenders, f"hard-coded figure sizes: {offenders}"


def test_a4_widths_are_the_template_values():
    """160 mm text block on A4. If these drift, every figure in the paper is the wrong size."""
    assert style.WIDTH_FULL == 6.30
    assert style.MAX_HEIGHT == 4.80
    assert style.figsize(style.WIDTH_FULL, 2.0)[1] == style.MAX_HEIGHT, "height must clamp"


# -- captions ----------------------------------------------------------------


def test_every_save_call_passes_a_caption():
    """A figure with no caption reaches CAPTIONS.md as a placeholder, which is easy to miss.
    The counts must match: one caption per saved figure."""
    for name in NOTEBOOKS:
        code = _code(name)
        n_saves = len(_SAVE_CALL.findall(code))
        n_captions = len(_captions(name))
        assert n_saves, f"{name} saves no figures"
        assert n_saves == n_captions, (
            f"{name}: {n_saves} save calls but {n_captions} captions"
        )


def test_captions_are_description_not_interpretation():
    """A journal caption describes the figure. The argument belongs in the body text, so
    interpretive phrasing in a caption is a defect."""
    banned = [
        "this shows", "demonstrates", "confirms", "proves", "the reason",
        "which is why", "motivating", "worth noting", "note that", "importantly",
        "suggests", "indicates that", "we can see",
    ]
    for key, text in _all_captions().items():
        low = text.lower()
        for phrase in banned:
            assert phrase not in low, f"caption {key} interprets rather than describes: {phrase!r}"


def test_captions_say_what_is_plotted():
    """Every caption should name the quantity or the plot type; a caption that only
    editorialises tells a reader nothing about the axes."""
    concrete = re.compile(
        r"histogram|distribution|against|per |axis|axes|bins|colour|matri|spectra|"
        r"share|rate|number of|scale|key|\bmass\b|(?:score|metric|performance) differences|differences from",
        re.I,
    )
    for key, text in _all_captions().items():
        assert concrete.search(text), f"caption {key} does not say what is plotted"


def test_captions_are_a_full_sentence():
    """A two-word caption passes the checks above and is still useless in a manuscript."""
    for key, text in _all_captions().items():
        assert len(text) >= 40, f"caption {key} is too short to be the paper's caption: {text!r}"


# -- notebook rules ----------------------------------------------------------


#: A DEFINITION at the start of a line — not the substring. Matching `"class "` anywhere
#: flagged the caption phrase "positive-class rate", which is prose, not logic.
_DEFINITION = re.compile(r"^\s*(?:async\s+)?(?:def|class)\s+\w", re.M)


@pytest.mark.parametrize("name", NOTEBOOKS)
def test_notebook_exists_and_holds_no_logic(name):
    """A function defined in a notebook cannot be imported or tested, so it gets copied
    into the next notebook and the copies diverge."""
    nb = json.loads(notebook_path(name).read_text(encoding="utf-8"))
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert code
    for cell in code:
        found = _DEFINITION.findall("".join(cell["source"]))
        assert not found, f"{name}: logic belongs in src/, not the notebook ({found})"


@pytest.mark.parametrize("name", NOTEBOOKS)
def test_notebook_ends_with_a_printed_text_summary(name):
    """The template rule: the final output is copy-pasteable text, not a figure."""
    nb = json.loads(notebook_path(name).read_text(encoding="utf-8"))
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    last = "".join(code[-1]["source"])
    assert "print(" in last and "summar" in last.lower(), (
        f"{name} must end by printing a text summary"
    )


@pytest.mark.parametrize("name", NOTEBOOKS)
def test_notebook_applies_the_shared_style_and_picks_no_colour_itself(name):
    """One style per project, defined in style.py. A hex literal in a notebook is a colour
    chosen locally, which is how twenty figures end up with three different blues."""
    code = _code(name)
    assert "style.apply()" in code, f"{name} must call style.apply()"
    hexes = re.findall(r'"#[0-9a-fA-F]{6}"', code)
    assert not hexes, f"{name} picks its own colours: {hexes} — add them to style.py"


def test_notebooks_are_discovered_not_listed():
    """A hard-coded tuple silently stops covering a notebook someone added."""
    import inspect

    from src.utils import run_notebooks

    assert "sorted" in inspect.getsource(run_notebooks.discover)
    # Recursive: the notebooks live in numbered chapter folders, and a flat glob would silently
    # find none of them — the exact failure a hard-coded list has.
    assert "rglob" in inspect.getsource(run_notebooks._notebook_files)
    on_disk = tuple(sorted(
        p.stem for p in (ROOT / "notebooks").rglob("*.ipynb") if ".ipynb_checkpoints" not in p.parts
    ))
    assert on_disk == NOTEBOOKS


def test_notebooks_are_grouped_into_numbered_chapters():
    """The reading order is the folder order: `0. General`, then one folder per experiment, and
    every notebook's stem starts with its folder's number — so the alphabetical order both
    summary documents use is the order of the story."""
    from src.utils import run_notebooks

    for name in NOTEBOOKS:
        chapter = run_notebooks.chapter_of(name)
        assert chapter is not None, f"{name} sits at the top level, outside any chapter folder"
        number = chapter.split(".", 1)[0]
        assert name.startswith(f"{number}."), f"{name} is in '{chapter}' but not numbered {number}.x"


def test_notebooks_save_their_own_figures():
    """The defect this replaced: capture lived only in the runner, so Run All in Jupyter
    drew figures and saved nothing."""
    for name in NOTEBOOKS:
        code = _code(name)
        assert "figures.FigureSaver(" in code, f"{name} does not clear its own folder"
        assert "FIGS.save(" in code, f"{name} does not save its figures"


# -- the runner ---------------------------------------------------------------


def test_a_notebook_clears_only_its_own_figures(isolated_output):
    """Running one notebook must never delete another's work, and the clearing must
    happen BEFORE anything is drawn.

    Uses `isolated_output`, not a bare staging override: `figures_dir()` hangs off
    `outputs_dir()`, which ignores staging, so the earlier version of this test wrote its
    two fake PDFs into the REAL output tree and left them there — where the A4 size check
    then found a 1-byte file with no MediaBox.
    """
    import importlib

    import src.utils.paths as p

    importlib.reload(p)
    import src.visualize.figures as figs

    importlib.reload(figs)

    other = p.figures_dir("other_notebook")
    other.mkdir(parents=True, exist_ok=True)
    (other / "01_keep.pdf").write_bytes(b"x")

    mine = p.figures_dir("mine")
    mine.mkdir(parents=True, exist_ok=True)
    (mine / "01_stale.pdf").write_bytes(b"x")

    figs.FigureSaver("mine")  # constructing it is what clears

    assert not (mine / "01_stale.pdf").exists(), "own stale figures must be removed"
    assert (other / "01_keep.pdf").exists(), "another notebook's figures were deleted"
    importlib.reload(p)
    importlib.reload(figs)


def test_a_figure_name_cannot_escape_its_folder(tmp_path):
    """`..` in a figure name would put a generated file outside output/, the one rule the
    whole layout rests on."""
    from src.visualize import figures as figs

    # `_slug` turns a path separator into an underscore, so the guard should never fire in
    # practice. Assert both: the slug is the protection, the guard is the backstop.
    assert "/" not in figs._slug("../../etc/passwd")
    assert "\\" not in figs._slug(r"..\..\windows")
    with pytest.raises(ValueError):
        figs._guard(tmp_path / "elsewhere" / "x.pdf", tmp_path / "folder")


def test_runner_lives_in_utils_not_visualize():
    """It orchestrates processes and files; it draws nothing."""
    assert (ROOT / "src" / "utils" / "run_notebooks.py").is_file()
    assert not (ROOT / "src" / "visualize" / "run_notebooks.py").exists()


def test_scripts_folder_holds_only_experiments():
    """`scripts/` is the experiments — the things submitted to the cluster. A utility
    (cleanup, the notebook runner, the submodule pin) belongs in `src/utils/`, invoked with
    `python -m`, or it buries the two files that matter among eight that do not."""
    offenders = []
    for path in (ROOT / "scripts").glob("*.py"):
        if "if __name__" not in path.read_text(encoding="utf-8"):
            offenders.append(path.name)
    assert not offenders, f"not runnable, move to src/: {offenders}"

    utilities = {"clean_run.py", "run_notebooks.py", "vendor_model.py", "update_tfm_library.py"}
    present = {p.name for p in (ROOT / "scripts").glob("*.py")} & utilities
    assert not present, f"utilities belong in src/utils/, not scripts/: {sorted(present)}"


def test_every_notebook_cell_compiles():
    """REGRESSION. A `{{...}}` left over from a `.format()` template shipped in the LGD
    notebook, reached the cluster, and only failed at RUN time with `unhashable type: 'dict'`
    — because `{{k: v}}` is valid Python (a set containing a dict) right up until it executes.

    Compiling every cell is cheap and would have caught it before the commit. Magics are
    stripped, exactly as `run_notebooks` strips them.
    """
    for name in NOTEBOOKS:
        nb = json.loads(notebook_path(name).read_text(encoding="utf-8"))
        for i, cell in enumerate(c for c in nb["cells"] if c["cell_type"] == "code"):
            source = "".join(cell["source"])
            clean = "\n".join(
                "" if line.lstrip().startswith(("%", "!")) else line
                for line in source.split("\n")
            )
            try:
                compile(clean, f"{name}#cell{i}", "exec")
            except SyntaxError as exc:
                raise AssertionError(f"{name} cell {i} does not compile: {exc}") from exc


def test_no_notebook_carries_doubled_braces():
    """The specific shape of the bug above. `{{` only ever appears in a notebook because a
    `.format()` template was written out without being formatted, and it is invisible in review
    because the cell still parses."""
    for name in NOTEBOOKS:
        code = _code(name)
        assert "{{" not in code and "}}" not in code, (
            f"{name} contains doubled braces — a .format() template leaked into the notebook"
        )


def test_the_shell_hook_is_a_real_file_not_a_paste_from_the_docs():
    """A 25-line function pasted into `~/.bashrc` over SSH is error-prone AND stops receiving
    fixes. The hook is a file in the repo with a one-command installer, so `git pull` updates it
    and `~/.bashrc` carries a single line."""
    hook = ROOT / "scripts" / "slurm" / "shell_hook.sh"
    assert hook.is_file(), "scripts/slurm/shell_hook.sh is missing"
    text = hook.read_text(encoding="utf-8")
    for flag in ("--install", "--uninstall", "--status"):
        assert flag in text, f"{flag} is not handled"
    # It must be safe to SOURCE as well as run: the installer body has to be guarded.
    assert 'if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then' in text, (
        "the installer must not run when the file is sourced"
    )
    # And it must stand down another project's venv, which is what actually went wrong.
    assert "deactivate" in text


# -- a figure is the plot; the caption explains it -----------------------------


def test_no_figure_carries_prose():
    """THE RULE FOR A PAPER: the figure carries data, axis labels and at most a short heading.
    Interpretation goes in the caption and the body text, where it can be edited without
    re-rendering. `style.figure_note` was the mechanism for prose-in-figure and every call is
    gone; keeping it out is what this test is for."""
    offenders = []
    for module in sorted((ROOT / "src" / "visualize").glob("*.py")):
        if module.name == "style.py":
            continue
        for n, line in enumerate(module.read_text(encoding="utf-8").splitlines(), 1):
            if "style.figure_note(" in line and not line.lstrip().startswith("#"):
                offenders.append(f"{module.name}:{n}")
    assert not offenders, (
        f"prose in a figure: {offenders}. Put it in the caption, or in a markdown cell above "
        f"the figure in the notebook."
    )


def test_no_figure_heading_is_a_sentence():
    """A heading is a label, not a claim. "Real PD datasets are imbalanced; the original prior
    is not" wrapped to three bold lines and ate a third of the figure."""
    import re as _re

    def visible_length(literal: str) -> int:
        """Length of what a READER sees. An f-string's `{...}` expressions are source, not
        text — `f"Target shapes{style.page_suffix(page, n_pages)}"` renders to 27 characters
        while its source is 46, and measuring the source failed a heading that was fine."""
        return len(_re.sub(r"\{[^}]*\}", "", literal.strip('f').strip('"')))

    long_headings = []
    for module in sorted((ROOT / "src" / "visualize").glob("*_plots.py")):
        text = module.read_text(encoding="utf-8")
        patterns = (r"style\.title\([^,]+,\s*(f?\"[^\"]{0,200}\")", r"suptitle\(\s*(f?\"[^\"]{0,200}\")")
        for pattern in patterns:
            for call in _re.finditer(pattern, text):
                if visible_length(call.group(1)) > 42:
                    long_headings.append(f"{module.name}: {call.group(1)!r}")
    assert not long_headings, f"headings too long for a figure: {long_headings}"


def test_every_dataset_is_shown_not_just_the_largest():
    """`plot_feature_correlations` took the 6 largest and dropped the rest, so a figure claiming
    to describe "real credit data" showed 6 of 14 datasets. It paginates now."""
    from src.visualize import data_plots

    assert hasattr(data_plots, "correlation_pages")
    fake = {f"{i:04d}.d{i}": type("D", (), {"n_rows": 100 - i, "n_features": 4})() for i in range(14)}
    assert data_plots.correlation_pages(fake, per_page=6) == 3


def test_reference_markers_are_not_the_same_colour_as_the_data():
    """Orange stars over orange dots are invisible, which is what the LGD boundary-mass figure
    did. `style.STAR` appears nowhere else in the palette."""
    assert style.STAR != style.REAL
    assert style.STAR not in style.SERIES
    assert style.STAR not in (style.CREDIT, style.ORIGINAL, style.WARN)


def test_the_row_cap_samples_randomly_not_from_the_head():
    """It reported `algorithmwatch`'s default rate as 49.5% against a true 37.8%: the rows are
    not shuffled on disk, so the first 20,000 encode whatever the file's ordering encodes."""
    import inspect

    from src.visualize import summaries

    source = inspect.getsource(summaries._RowCapped)
    assert "default_rng" in source and "choice" in source, "the cap must subsample randomly"
    assert "idx.sort()" in source, "row order must be preserved for cohort-style plots"


# -- cluster targets -----------------------------------------------------------


def test_no_pipeline_job_defaults_to_the_most_contended_partition():
    """`gpu_a100` has 16 GPUs — the fewest available to us — and a debug submission once sat
    there behind "Reason: Priority" without starting. The pipeline's jobs (the Exp0 checks,
    training, the benchmark) target the B200s; `submit.sh` can still choose anything."""
    for name in ("exp0.slurm", "pretrain_pd.slurm", "pretrain_lgd.slurm", "benchmark.slurm"):
        job = ROOT / "scripts" / "slurm" / name
        active = [ln for ln in job.read_text(encoding="utf-8").splitlines()
                  if ln.startswith("#SBATCH --partition")]
        assert "#SBATCH --partition=gpu_a100" not in active, job.name


@pytest.mark.parametrize("script", ["submit.sh", "submit_pipeline.sh"])
def test_retired_launchers_cannot_submit_old_pipelines(script):
    import shutil
    import subprocess
    bash = shutil.which("bash")
    if not bash:
        pytest.skip("Bash is not installed on this host")
    result = subprocess.run([bash, str(ROOT / "scripts/slurm" / script), "b200", "pd"],
                            text=True, capture_output=True)
    assert result.returncode == 2
    assert "nothing was submitted" in result.stderr
    assert "exp0_cpu.slurm" in result.stderr and "run_experiment" in result.stderr


@pytest.mark.parametrize("name", ["README.md", "notebooks/README.md", "output CreditICL/README.md"])
def test_public_guides_do_not_link_to_local_manuals(name):
    guide = (ROOT / name).read_text(encoding="utf-8")
    links = re.findall(r"\]\(<?([^)>]+)>?\)", guide)
    assert not [target for target in links if "docs" in Path(target.split("#")[0]).parts]


def test_output_readme_survives_a_clean_campaign():
    """The README is the only tracked output marker. Summaries are regenerated, not prerequisites."""
    assert (ROOT / "output CreditICL" / "README.md").is_file()
