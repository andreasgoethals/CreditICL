"""The SLURM layer is the only code in this project that nothing runs before the cluster does.

A typo in a job script is not caught by an import, a linter, or any other test: it surfaces as a
job that queues, starts, and exits in twenty seconds with a usage message no one reads, having
burnt a scheduling slot and taught nothing. That happened on 14-08-2026 — `debug_exp1.slurm`
passed `--resume auto` to `scripts/pretrain.py`, which defines no such flag, so argparse exited 2
before a single training step ran. Eight jobs across two partitions did nothing at all.

These tests parse the job scripts as text and check them against the Python they invoke.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SLURM = ROOT / "scripts" / "slurm"

JOB_SCRIPTS = sorted(SLURM.glob("*.slurm")) + sorted(SLURM.glob("*.sh"))


def _accepted_flags(script: Path) -> set[str]:
    """Every long option the script's argparse defines.

    Read as text rather than imported: importing pulls in torch and the whole `src` tree for
    what is a one-line question, and several of these scripts have import-time side effects.
    """
    src = script.read_text(encoding="utf-8")
    return set(re.findall(r'add_argument\(\s*\n?\s*"(--[a-z0-9-]+)"', src))


def _invocations() -> list[tuple[Path, str, set[str], int]]:
    """Python experiment entry points and `-m src.*` utilities in the Slurm layer."""
    found: list[tuple[Path, str, set[str], int]] = []
    for job in JOB_SCRIPTS:
        raw = job.read_text(encoding="utf-8")
        # join backslash continuations so a multi-line call is one string
        joined = re.sub(r"\\\s*\n\s*", " ", raw)
        for lineno, line in enumerate(joined.splitlines(), start=1):
            stripped = line.strip()
            if stripped.startswith("#") or "python " not in stripped:
                continue
            m = re.search(r"python\s+(?:-u\s+)?(scripts/[a-z_]+\.py|-m\s+src\.[a-z_.]+)(.*)", stripped)
            if not m:
                continue
            flags = set(re.findall(r"(--[a-z0-9-]+)", m.group(2)))
            target = m.group(1)
            if target.startswith("-m "):
                target = target[3:].strip().replace(".", "/") + ".py"
            found.append((job, target, flags, lineno))
    return found


def test_there_are_invocations_to_check():
    """A regex that silently matches nothing would make every test below vacuously pass."""
    calls = _invocations()
    assert len(calls) >= 5, f"only found {len(calls)} python calls in {SLURM} — regex broken?"


@pytest.mark.parametrize(
    "job,target,flags",
    [(j, t, f) for j, t, f, _ in _invocations()],
    ids=[f"{j.name}:{t.split('/')[-1]}:{n}" for j, t, _, n in _invocations()],
)
def test_job_scripts_only_pass_flags_that_exist(job: Path, target: str, flags: set[str]):
    """THE test in this file. `--resume auto` cost eight jobs and two partitions."""
    script = ROOT / target
    assert script.exists(), f"{job.name} calls {target}, which does not exist"
    unknown = flags - _accepted_flags(script)
    assert not unknown, (
        f"{job.name} passes {sorted(unknown)} to {target}, which does not define "
        f"{'them' if len(unknown) > 1 else 'it'}. argparse exits 2 and the job dies before "
        f"doing any work. Accepted: {sorted(_accepted_flags(script))}"
    )


def _requested_models() -> set[str]:
    """Every name passed to `--models` anywhere in the SLURM layer — literal, or through the
    benchmark's `${MODEL}`, which is a reference model or `benchmark_status.arm_model`'s choice."""
    from src.eval.benchmark_status import REFERENCE_MODELS, arm_model

    names: set[str] = set()
    for job in JOB_SCRIPTS:
        joined = re.sub(r"\\\s*\n\s*", " ", job.read_text(encoding="utf-8"))
        for m in re.finditer(r'--models\s+"?([a-z0-9_,]+)"?', joined):
            names.update(n for n in m.group(1).split(",") if n)
        if '--models "${MODEL}"' in joined:
            ref = re.search(r'REFERENCE_MODELS="\$\{REFERENCE_MODELS:-([a-z0-9_,]+)\}"', joined)
            names.update((ref.group(1) if ref else REFERENCE_MODELS).split(","))
            names.update(arm_model({"architecture": a}) for a in ("tabicl", "tabpfn3"))
    return names


def test_job_scripts_only_ask_for_models_that_exist():
    """A flag can exist and its VALUE still be wrong.

    `--models crediticl,tabiclv2` passes the flag check above, but `crediticl` is added to the
    registry by an explicit `register()` that no production caller made — so the evaluation
    died with an unknown-baseline error, masked by the job script's `|| echo WARNING`. The
    training would have finished and our own model would never have been scored.
    """
    from src.eval import baselines
    from src.eval.crediticl_baseline import register_or_warn

    # BASELINES is module-level state, so registering into it leaks across the whole test
    # session — `test_all_baselines_registered` asserts on the exact set and fails from a
    # dozen files away. Restore it.
    before = dict(baselines.BASELINES)
    try:
        register_or_warn()  # exactly what the entry points do
        requested = _requested_models()
        assert requested, "no --models found in the SLURM scripts — regex broken?"
        unknown = requested - set(baselines.BASELINES)
        assert not unknown, (
            f"the SLURM scripts ask for {sorted(unknown)}, which no entry point registers. "
            f"Registered: {sorted(baselines.BASELINES)}"
        )
    finally:
        baselines.BASELINES.clear()
        baselines.BASELINES.update(before)


@pytest.mark.parametrize("entry", ["evaluate.py", "evaluate_ood.py"])
def test_evaluation_entry_points_register_our_own_baseline(entry: str):
    """The registration is explicit by design, which makes it easy to forget — and it was."""
    text = (ROOT / "scripts" / entry).read_text(encoding="utf-8")
    assert "register_or_warn" in text, (
        f"scripts/{entry} never registers the 'crediticl' baseline, so --models crediticl "
        f"cannot resolve and OUR model is silently left out of its own experiment"
    )
    assert "register_crediticl(log)" in text, f"scripts/{entry} imports it but never calls it"


def test_evaluation_keeps_credentials_out_of_batch_runtime():
    import os
    import shutil
    import subprocess

    job = (SLURM / "evaluate.slurm").read_text(encoding="utf-8")
    exports = next(line for line in job.splitlines() if line.startswith("#SBATCH --export="))
    names = set(exports.partition("=")[2].split(","))
    assert {"CREDITICL_TABPFN_DIR", "VSC_DATA", "TASK"} <= names
    assert not {"ALL", "TABPFN_TOKEN", "HF_TOKEN"} & names
    assert "export TABPFN_TOKEN=" not in job
    # Execute only the pre-activation guard, never a module load or runtime probe.
    if not shutil.which("bash"):
        pytest.skip("no bash on this machine")
    setup = (SLURM / "_activate_env.sh").read_text(encoding="utf-8")
    prefix, boundary, _ = setup.partition("\nCONDA_ENV=")
    assert boundary
    keys = ("TABPFN_TOKEN", "HF_TOKEN", "HF_TOKEN_PATH", "HUGGING_FACE_HUB_TOKEN",
            "APPTAINERENV_HF_TOKEN", "SINGULARITYENV_TABPFN_TOKEN")
    env = dict(os.environ, SLURM_JOB_ID="123", **dict.fromkeys(keys, "fixture-only"))
    script = prefix + '\nfor key in "$@"; do [[ ! -v "$key" ]] || exit 1; done'
    subprocess.run(["bash", "-ec", script, "bash", *keys], env=env, check=True, capture_output=True)


def test_every_job_script_is_valid_bash():
    """`bash -n` parses without executing. Catches an unclosed quote or a broken `case`."""
    import shutil
    import subprocess

    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("no bash on this machine")
    for job in JOB_SCRIPTS:
        result = subprocess.run(
            [bash, "-n", str(job)], capture_output=True, text=True, timeout=30
        )
        assert result.returncode == 0, f"{job.name} does not parse:\n{result.stderr}"


@pytest.mark.parametrize("phase", ["cpu", "gpu"])
@pytest.mark.parametrize("code", [0, 1, 64])
def test_exp0_propagates_validation_exit_status(code, phase):
    import shutil
    import subprocess

    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("no bash on this machine")
    helper = (SLURM / "_exp0_job.sh").read_text(encoding="utf-8")
    stub = f'python() {{ if [[ "$*" == *--cleanup-success* ]]; then echo CLEANUP; else return {code}; fi; }}\n'
    result = subprocess.run([bash, "-s"], input=f"set -euo pipefail\nEXP0_PHASE={phase}\n" + helper + stub
                            + f"run_exp0_validation --phase {phase}\n",
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == code
    assert f"END status={ {0: 'OK', 1: 'FAILED', 64: 'DEFERRED'}[code]}" in result.stdout
    assert ("CLEANUP" in result.stdout) == (code == 0 and phase == "gpu")


@pytest.mark.parametrize("phase", ["cpu", "gpu"])
@pytest.mark.parametrize("sig,code", [("TERM", 143), ("INT", 130), ("HUP", 129)])
@pytest.mark.parametrize("during_child", [False, True])
def test_exp0_signal_never_reports_success_or_cleans_scratch(phase, sig, code, during_child, tmp_path):
    import shutil
    import subprocess

    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("no bash on this machine")
    helper = (SLURM / "_exp0_job.sh").read_text(encoding="utf-8")
    # Send a real signal only to this test's bash process, not pytest or VSC.
    if during_child:
        # Exercise interruption during the parent's wait. The child can otherwise send
        # its signal as soon as it starts, before the parent has registered its PID.
        tail = ('wait() { : > parent_waiting; builtin wait "$@"; }\n'
                "python() {\n"
                " if [[ \"$*\" == *--cleanup-success* ]]; then echo CLEANUP; return 0; fi\n"
                " trap 'echo CHILD_STOPPED; exit 64' TERM\n"
                " local deadline=$((SECONDS + 6))\n"
                " until [[ -f parent_waiting ]]; do\n"
                "   if (( SECONDS >= deadline )); then echo PARENT_WAIT_TIMEOUT >&2; return 91; fi\n"
                "   sleep .05\n"
                " done\n"
                f" kill -{sig} \"$$\"\n"
                # Git Bash descendants can retain captured pipes after their wrapper exits.
                # A bounded mock makes a missing forwarded TERM observable on every OS.
                " while (( SECONDS < deadline )); do sleep .05; done\n"
                " echo CHILD_SIGNAL_TIMEOUT >&2; return 92\n}\n"
                f"run_exp0_validation --phase {phase}\n")
    else:
        tail = f'python() {{ echo CLEANUP; }}\nkill -{sig} "$$"\n'
    result = subprocess.run([bash, "-s"], input=f"set -euo pipefail\nEXP0_PHASE={phase}\n" + helper + tail,
                            cwd=tmp_path, capture_output=True, text=True, timeout=20)
    assert result.returncode == code, result.stdout + result.stderr
    assert f"END status=INTERRUPTED signal={sig}" in result.stdout
    assert "status=OK" not in result.stdout and "CLEANUP" not in result.stdout
    if during_child:
        assert "CHILD_STOPPED" in result.stdout


@pytest.mark.parametrize("sig,code", [("TERM", 143), ("INT", 130), ("HUP", 129)])
def test_exp0_reaps_child_when_interrupted_between_fork_and_pid_assignment(tmp_path, sig, code):
    import shutil
    import subprocess

    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("no bash on this machine")
    helper = (SLURM / "_exp0_job.sh").read_text(encoding="utf-8")
    recovery = tmp_path / "recovery"
    recovery.write_text("saved validation evidence", encoding="utf-8")
    # Bash's DEBUG trap runs before the indicated assignment. The worker first
    # installs its handler, so the test also observes forwarding and an actual reap.
    probe = r'''
python() {
    if [[ "$*" == *--cleanup-success* ]]; then rm -f recovery; return 0; fi
    trap 'echo CHILD_STOPPED; exit 64' TERM
    : > child_ready
    local deadline=$((SECONDS + 8))
    while (( SECONDS < deadline )); do sleep .05; done
    echo CHILD_SIGNAL_TIMEOUT >&2
    return 92
}
wait() {
    local rc=0
    builtin wait "$@" || rc=$?
    if [[ $rc -eq 64 ]] && ! kill -0 "$1" 2>/dev/null; then echo CHILD_REAPED; fi
    return "$rc"
}
interrupt_registration() {
    if [[ $BASHPID == $$ && $BASH_COMMAND == 'EXP0_CHILD_PID=$!' ]]; then
        local deadline=$((SECONDS + 5))
        until [[ -f child_ready ]]; do
            if (( SECONDS >= deadline )); then echo CHILD_START_TIMEOUT >&2; exit 91; fi
            sleep .05
        done
        echo INTERRUPT_AT_REGISTRATION
        kill -"$TEST_SIGNAL" "$$"
    fi
}
set -T
trap interrupt_registration DEBUG
run_exp0_validation --phase gpu
'''
    script = f"set -euo pipefail\nEXP0_PHASE=gpu\nTEST_SIGNAL={sig}\n" + helper + probe
    result = subprocess.run([bash, "-s"], input=script, cwd=tmp_path, capture_output=True,
                            text=True, timeout=20)
    assert result.returncode == code, result.stdout + result.stderr
    assert "INTERRUPT_AT_REGISTRATION" in result.stdout
    assert "CHILD_STOPPED" in result.stdout and "CHILD_REAPED" in result.stdout
    assert f"END status=INTERRUPTED signal={sig}" in result.stdout
    assert "status=OK" not in result.stdout
    assert recovery.read_text(encoding="utf-8") == "saved validation evidence"


def test_exp0_interruption_after_child_finishes_preserves_recovery(tmp_path):
    import shutil
    import subprocess

    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("no bash on this machine")
    helper = (SLURM / "_exp0_job.sh").read_text(encoding="utf-8")
    script = ("set -euo pipefail\nEXP0_PHASE=gpu\n" + helper
              + 'python() { if [[ "$*" == *--cleanup-success* ]]; then echo CLEANUP; fi; return 0; }\n'
              + 'run_exp0_validation --phase gpu\necho "child_status=$EXP0_FINISHED"\nkill -TERM "$$"\n')
    result = subprocess.run([bash, "-s"], input=script, cwd=tmp_path, capture_output=True,
                            text=True, timeout=15)
    assert result.returncode == 143, result.stdout + result.stderr
    assert "child_status=1" in result.stdout and "END status=INTERRUPTED" in result.stdout
    assert "status=OK" not in result.stdout and "CLEANUP" not in result.stdout


def test_exp0_early_zero_exit_is_not_validation_success():
    import shutil
    import subprocess

    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("no bash on this machine")
    helper = (SLURM / "_exp0_job.sh").read_text(encoding="utf-8")
    result = subprocess.run([bash, "-s"], input="set -euo pipefail\nEXP0_PHASE=gpu\n" + helper + "exit 0\n",
                            capture_output=True, text=True, timeout=15)
    assert result.returncode == 1 and "END status=FAILED" in result.stdout



def test_no_two_sweep_arms_do_the_same_thing():
    """At `credit_fraction: 0.0` no dataset comes from our prior, so every credit lever is
    dead — and the grid was scheduling EIGHT identical control runs per seed. 24 arms of 96
    where 3 would do: bit-identical output for 22 % of the compute budget."""
    from src.utils.config import effective_fingerprint, expand_with_seeds, load

    for name in ("Exp1_LGD.yaml", "Exp1_PD.yaml"):
        runs = expand_with_seeds(load(ROOT / "config" / name))
        prints = [effective_fingerprint(r) for r in runs]
        assert len(prints) == len(set(prints)), f"{name} still schedules duplicate arms"

        # cf=0 kills every credit lever, so a control can still differ only by the FILTER
        # (which applies to the base prior too) and the SEED — 3 filter modes x the seeds.
        controls = [r for r in runs if float(r["prior"].get("credit_fraction", 0)) == 0.0]
        keys = {(r["prior"]["filter"]["mode"], r["seed"]) for r in controls}
        assert len(controls) == len(keys), (
            f"{name}: {len(controls)} control arms but only {len(keys)} distinct (filter, seed) — "
            f"a credit lever is wrongly varying the control"
        )


# ---------------------------------------------------------------------------------------
# The Exp1 launchers. Each of these pinned a real defect found on 24-08-2026: the scripts
# said "TARGET: Mindwell B200" in a banner and then submitted `--clusters=wice
# --partition=gpu_a100`, with wICE's core and memory limits and `--array=0-47` for a sweep
# that expands to 75.
# ---------------------------------------------------------------------------------------

#: Mindwell gpu_b200, from the VSC "CPU resource limits in GPU jobs" table.
GPU_B200_MAX_CORES = 24
GPU_B200_MAX_MEM_MIB = 194_400
#: Mindwell's general cap. Only `*_long` partitions may exceed it, and gpu_b200 is not one.
MINDWELL_MAX_WALLTIME_H = 72

LAUNCHERS = {"pretrain_lgd.slurm": "LGD", "pretrain_pd.slurm": "PD"}


def _directives(name: str) -> dict[str, str]:
    text = (ROOT / "scripts" / "slurm" / name).read_text(encoding="utf-8")
    out = {}
    for line in text.splitlines():
        if line.startswith("#SBATCH "):
            body = line[len("#SBATCH "):].strip()
            key, _, val = body.partition("=")
            out[key.lstrip("-")] = val
    return out


@pytest.mark.parametrize("name", sorted(LAUNCHERS))
def test_launcher_targets_the_cluster_its_banner_claims(name):
    d = _directives(name)
    assert d["clusters"] == "mindwell"
    assert d["partition"] == "gpu_b200"


@pytest.mark.parametrize("name", sorted(LAUNCHERS))
def test_launcher_stays_inside_the_per_gpu_resource_limits(name):
    """Asking for more than the documented share per GPU earns a warning from VSC."""
    d = _directives(name)
    assert int(d["cpus-per-task"]) <= GPU_B200_MAX_CORES
    mem_gb = int(d["mem"].rstrip("Gg"))
    assert mem_gb * 1024 <= GPU_B200_MAX_MEM_MIB
    hours = int(d["time"].split(":")[0])
    assert hours <= MINDWELL_MAX_WALLTIME_H


@pytest.mark.parametrize("name, track", sorted(LAUNCHERS.items()))
def test_array_range_matches_the_grid_it_submits(name, track):
    """`--array=0-47` against a 75-arm sweep silently drops 27 arms and nobody notices until
    the results table is short."""
    # `expand_with_seeds`, the same call `pretrain.py --list` makes: it crosses the grid,
    # multiplies by seeds, AND collapses the arms that would do the same thing.
    from src.utils.config import expand_with_seeds, load

    cfg = load(ROOT / "config" / f"Exp1_{track}.yaml", allow_placeholders=True)
    n_runs = len(expand_with_seeds(cfg))
    d = _directives(name)
    span, _, throttle = d["array"].partition("%")
    lo, _, hi = span.partition("-")
    assert int(lo) == 0
    assert int(hi) == n_runs - 1, f"{name}: --array=0-{hi} but the grid expands to {n_runs}"
    assert not throttle, "queue admission uses the site limits, not a project run throttle"


@pytest.mark.parametrize("name", sorted(LAUNCHERS))
def test_launcher_survives_a_kill(name):
    """A 75-arm sweep spanning days WILL meet the walltime, a node failure, or an
    unannounced maintenance drain. All three arrive as a signal; none may cost an arm."""
    d = _directives(name)
    text = (ROOT / "scripts" / "slurm" / name).read_text(encoding="utf-8")
    assert "requeue" in d, "Slurm must be allowed to put a killed task back in the queue"
    assert d["signal"].startswith("B:USR1@"), "the trainer needs warning before the walltime"
    # Slurm signals the batch script, not python: the trap must forward it, and the child
    # must be backgrounded or `wait` never returns in time.
    assert "kill -USR1" in text
    # Backgrounded, or `wait` would not return until the child exited anyway.
    assert "TRAIN_PID=$!" in text
    assert any(line.rstrip().endswith("&") for line in text.splitlines())
    # Exit 64 = "saved, not finished". Resubmitting is what makes the arm outlast the wall.
    assert 'RC" -eq 64' in text and 'requeue "${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"' in text


def test_the_trainer_actually_produces_exit_64():
    """The job script's resubmission branch is dead code unless pretrain.py emits the code."""
    src = (ROOT / "scripts" / "pretrain.py").read_text(encoding="utf-8")
    assert "return 64" in src
    assert 'summary.get("completed", True)' in src


@pytest.mark.parametrize("name", sorted(LAUNCHERS))
def test_workers_come_from_the_allocation_not_the_config(name):
    """The prior is generated on the CPU, so `num_workers` should be whatever the partition
    gave us: 23 on gpu_b200, 17 on gpu_a100, 7 on interactive. The config's 12 would waste
    half a B200 node and oversubscribe a smaller card."""
    text = (ROOT / "scripts" / "slurm" / name).read_text(encoding="utf-8")
    assert "SLURM_CPUS_PER_TASK:-8} - 1" in text
    assert '--num-workers "${WORKERS}"' in text


@pytest.mark.parametrize("name", sorted(LAUNCHERS))
def test_a_resumed_arm_goes_back_to_the_same_cluster(name):
    """`--clusters=mindwell` was hard-coded in the resubmit line, so an arm started on wICE
    would have resumed on Mindwell — a different GPU mid-run, which makes its own timings
    incomparable and can meet a different memory ceiling."""
    text = (ROOT / "scripts" / "slurm" / name).read_text(encoding="utf-8")
    assert 'scontrol --clusters="${SLURM_CLUSTER_NAME:-mindwell}" requeue' in text
    assert "SLURM_RESTART_COUNT:-0" in text
    assert "sbatch --clusters=mindwell --array=" not in text


# ---------------------------------------------------------------------------------------
# Two phases, and the order is a fact about the data: phase 2 scores what phase 1 wrote.
# ---------------------------------------------------------------------------------------

BENCH = "benchmark.slurm"


@pytest.mark.parametrize("name", sorted(LAUNCHERS))
def test_phase_one_only_trains(name):
    """Evaluation lived in the training launcher for one day (25-08-2026) and was moved out.

    Scoring inside the training job means each arm is benchmarked by whatever the code looked
    like the hour it happened to finish, against a reference scored on a different day. Every
    comparison this project got wrong, it got wrong exactly that way.
    """
    text = (ROOT / "scripts" / "slurm" / name).read_text(encoding="utf-8")
    assert "evaluate.py" not in text
    assert "evaluate_ood.py" not in text
    assert BENCH in text, "it must point the reader at the phase that does score"


def test_phase_two_covers_every_checkpoint_plus_the_reference_models():
    """One slot per (arm, saved checkpoint) — final checkpoints first — then one per reference
    model (released TabICLv2, TabPFN-3, CatBoost, linear), then the capped-context slots. The
    `--array` default must cover exactly Exp1's slots; every index past them must exit."""
    from src.eval.benchmark_status import n_slots, slot_for

    text = (ROOT / "scripts" / "slurm" / BENCH).read_text(encoding="utf-8")
    spec = next(ln for ln in text.splitlines() if ln.startswith("#SBATCH --array="))
    hi = int(spec.split("=")[1].split("%")[0].split("-")[1])
    for track in ("lgd", "pd"):
        total = n_slots(1, track)
        assert hi == total - 1, f"--array=0-{hi} should be 0-{total - 1} for Exp1 {track}"
        first = slot_for(1, track, 0)
        assert first.kind == "arm" and first.final and first.tag == f"exp1bench_{track}_a0"
        assert slot_for(1, track, total - 1).kind == "reference"
        assert slot_for(1, track, total).kind == "none"
    assert '"$SLOT_KIND" == "none"' in text, "indices past the last slot must exit"


@pytest.mark.parametrize("exp,track", [(1, "LGD"), (1, "PD"), (2, "LGD"), (3, "LGD")])
def test_phase_two_is_shared_by_all_three_experiments(exp, track):
    """One benchmark, three experiments. The config is chosen by `EXP` and `TRACK`, so Exp3 and
    Exp2 are scored by the same code and against the same reference column as Exp1."""
    from src.utils.config import expand_with_seeds, load

    text = (ROOT / "scripts" / "slurm" / BENCH).read_text(encoding="utf-8")
    assert 'CONFIG="config/Exp${EXP}_' in text
    # and the config it would pick must exist and expand
    cfg = ROOT / "config" / f"Exp{exp}_{track}.yaml"
    assert cfg.is_file()
    assert len(expand_with_seeds(load(cfg, allow_placeholders=True))) > 0


def test_the_reference_column_is_scored_once_and_reused():
    """CatBoost, TabPFN-3, released TabICLv2 and logistic/linear do not depend on our prior, so
    their numbers are identical across Exp1/2/3. Rescoring per experiment would waste GPU time
    AND produce three slightly different reference columns to compare against."""
    from src.eval.benchmark_status import n_slots, slot_for

    text = (ROOT / "scripts" / "slurm" / BENCH).read_text(encoding="utf-8")
    assert "src.eval.benchmark_status" in text and "FORCE_REFERENCE" in text
    assert "tabiclv2,tabpfn3,catboost,linear" in text
    total = n_slots(1, "pd")
    slots = [slot_for(1, "pd", i) for i in range(total)]
    refs = [r for r in slots if r.kind == "reference" and r.context is None]
    assert [r.tag for r in refs] == [f"reference_pd_{m}" for m in ("tabiclv2", "tabpfn3", "catboost", "linear")]
    capped = [r for r in slots if r.kind == "reference" and r.context is not None]
    assert not capped
    assert all("exp" not in r.tag for r in refs + capped), "the tag must not mention the experiment"


def test_phase_two_gives_every_model_the_whole_training_pool():
    """The whole training pool is the context, except in a `_ctx<cap>` slot (Exp1's evaluation
    inside the training distribution): the cap comes from the slot map alone, never from the
    environment, and the same fold seed goes into all four scoring calls."""
    text = (ROOT / "scripts" / "slurm" / BENCH).read_text(encoding="utf-8")
    assert "read -r SLOT_KIND TAG ARM STEP MODEL CONTEXT <<<" in text
    assert 'CTX_ARGS=(--max-context-rows "${CONTEXT}")' in text and 'if [[ "${CONTEXT:--}" != "-" ]]' in text
    assert text.count('${CTX_ARGS[@]+"${CTX_ARGS[@]}"}') == 4, "every scoring call, and set -u safe"
    assert "CONTEXT_CAP" not in text
    assert text.count('--seeds "${SEEDS}"') == 4


def test_phase_two_refuses_an_arm_that_never_finished():
    """A SIGUSR1 checkpoint loads perfectly and is not a result. The arm summary is the
    authority, the same one `sweep_status` reads (the arm's run folder)."""
    text = (ROOT / "scripts" / "slurm" / BENCH).read_text(encoding="utf-8")
    assert "run_summary_path" in text
    assert 'data.get("completed")' in text
    assert "is NOT complete" in text


def test_phase_two_scores_our_checkpoints_not_the_released_ones():
    """The whole point. `--models crediticl` with an explicit `--checkpoint`, and a hard error
    when the directory is empty rather than a silent fall-through to the download."""
    from src.eval.benchmark_status import arm_model

    text = (ROOT / "scripts" / "slurm" / BENCH).read_text(encoding="utf-8")
    # The wrapper follows the arm's architecture: ours for TabICL, TabPFN's own for TabPFN-3.
    assert '--models "${MODEL}"' in text and "--models crediticl" not in text
    assert arm_model({"architecture": "tabicl"}) == "crediticl"
    assert arm_model({"architecture": "tabpfn3"}) == "tabpfn3"
    assert '--checkpoint "$CKPT"' in text
    # The slot's own saved step, never a rolling checkpoint picked by a lexical sort.
    assert "SKIPPED: no checkpoint under" in text
    assert 'CKPT="${CKPT_DIR}/step-${STEP}.ckpt"' in text
    assert 'if [ ! -f "$CKPT" ]' in text


# ---------------------------------------------------------------------------------------
# Experiment 0 — the cluster debug suite (replaced debug_exp1.slurm on 29-09-2026)
# ---------------------------------------------------------------------------------------


def test_exp0_runs_every_check_and_the_equivalence_on_the_production_gpu():
    d = _directives("exp0.slurm")
    assert d["clusters"] == "mindwell" and d["partition"] == "gpu_b200"
    assert int(d["cpus-per-task"]) <= GPU_B200_MAX_CORES
    text = (SLURM / "exp0.slurm").read_text(encoding="utf-8")
    assert "run_exp0_validation --phase gpu --resume" in text
    assert "sbatch " not in "\n".join(line for line in text.splitlines() if not line.startswith("#"))
    assert "EXP=0" in text


@pytest.mark.parametrize("phase,script", [("cpu", "exp0_cpu.slurm"), ("gpu", "exp0.slurm")])
def test_exp0_both_launchers_use_tested_signal_lifecycle(phase, script):
    text = (SLURM / script).read_text(encoding="utf-8")
    assert f"EXP0_PHASE={phase}" in text
    assert 'source "${VSC_DATA}/CreditICL/scripts/slurm/_exp0_job.sh"' in text
    assert f"run_exp0_validation --phase {phase}" in text


def test_exp0_configs_cover_every_training_path():
    """One tiny arm per path the experiments use — or a path could first break in a real run."""
    from src.utils.config import expand_with_seeds, load

    for track in ("PD", "LGD"):
        runs = expand_with_seeds(load(ROOT / "config" / f"Exp0_{track}.yaml"))
        kinds = {(r["architecture"], r["init"]["strategy"]) for r in runs}
        assert kinds == {("tabicl", "scratch"), ("tabicl", "full"), ("tabpfn3", "full")}, kinds
        for r in runs:
            assert r["_run_name"].startswith(f"exp0_{track.lower()}__"), "must land in experiment_0/"
            assert r["train"]["max_steps"] <= 1000, "a check, not an experiment"
            assert r["progress"]["every_datasets"] > 0, "the progress curve must be exercised"
            assert r["logging"]["log_weights_every"] > 0
            if r["architecture"] == "tabpfn3":
                assert r["prior"]["encoding"] == "raw"
        # every dataset: the benchmark check measures a real slot's cost
        assert runs[0]["eval"]["holdout_datasets"], "Exp0's benchmark must score every dataset"


def test_every_training_launcher_can_run_the_exp2_search():
    for name in LAUNCHERS:
        text = (SLURM / name).read_text(encoding="utf-8")
        assert 'VARIANT="${VARIANT:-}"' in text
        assert "${VARIANT:+_${VARIANT}}" in text
        assert 'requeue "${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"' in text
    bench = (SLURM / BENCH).read_text(encoding="utf-8")
    assert '--variant "$VARIANT"' in bench and "${VARIANT:+_${VARIANT}}" in bench


@pytest.mark.parametrize("track", ["pd", "lgd"])
@pytest.mark.parametrize("guard,cancelled,requeue_rc,expected", [(0, 0, 0, 64), (9, 0, 0, 9),
                                                            (0, 1, 0, 143), (0, 0, 5, 5)])
def test_resubmitted_component_arm_keeps_queue_identity_and_resources(track, guard, cancelled, requeue_rc, expected):
    import shutil
    import subprocess

    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("no bash on this machine")
    launcher = (SLURM / f"pretrain_{track}.slurm").read_text(encoding="utf-8")
    resume = launcher[launcher.index('if [[ "$RC" -eq 64 ]]'):]
    setup = f'GUARD={guard}\nCANCELLED={cancelled}\nREQUEUE_RC={requeue_rc}\n' + '''
set -euo pipefail
RC=64
EXP=1
VARIANT=ablations
CONFIG=config/Exp1_PD_ablations.yaml
SEGMENT=3
LIMIT_S=7200
SLURM_CLUSTER_NAME=mindwell
SLURM_JOB_PARTITION=gpu_b200
SLURM_CPUS_PER_TASK=24
SLURM_MEM_PER_NODE=184320
SLURM_ARRAY_JOB_ID=123
SLURM_ARRAY_TASK_ID=14
SLURM_SUBMIT_DIR=/repo
python() { printf 'GUARD %s\\n' "$*"; return "$GUARD"; }
scontrol() { printf 'REQUEUE %s\\n' "$*"; return "$REQUEUE_RC"; }
sbatch() { echo 'ERROR: native continuation must not request another slot'; return 99; }
'''
    result = subprocess.run([bash, "-s"], input=setup + resume,
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == expected, result.stderr
    assert 'ERROR:' not in result.stdout
    if not guard and not cancelled:
        assert 'REQUEUE --clusters=mindwell requeue 123_14' in result.stdout
        assert result.stdout.index('GUARD ') < result.stdout.index('REQUEUE ')
    else:
        assert 'REQUEUE ' not in result.stdout
    assert 'sbatch ' not in '\n'.join(line for line in resume.splitlines() if not line.lstrip().startswith('#'))


@pytest.mark.parametrize('legacy,restarts,expected', [(0, 0, 0), (0, 2, 2), (3, 2, 5), (0, 32, 32)])
def test_native_and_legacy_restart_counts_share_the_existing_safety_limit(legacy, restarts, expected):
    import shutil
    import subprocess
    bash = shutil.which('bash')
    if bash is None:
        pytest.skip('no bash on this machine')
    text = (SLURM / 'pretrain_pd.slurm').read_text(encoding='utf-8')
    counter = next(line for line in text.splitlines() if line.startswith('SEGMENT='))
    script = f'CREDITICL_SEGMENT={legacy}\nSLURM_RESTART_COUNT={restarts}\n' + counter + '\nprintf "%s" "$SEGMENT"\n'
    result = subprocess.run([bash, '-s'], input=script, text=True, capture_output=True, timeout=30)
    assert result.returncode == 0 and int(result.stdout) == expected
