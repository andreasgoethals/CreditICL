#!/bin/bash
# =============================================================================
#  Activator for existing legacy environments used by CreditICL Slurm jobs.
#  New policy: immutable dependencies in SIF images on PROJECT. This file keeps
#  recovery paths intact until a separately validated, explicit container cutover.
#  It neither installs dependencies nor selects an unvalidated container.
#
#  Adapted from CreditPFN's scripts/slurm/_activate_env.sh, which was hardened
#  against several real failures on this cluster. Keeping the same shape means
#  the two projects fail the same way and are debugged the same way.
#
#  Usage, from a repo-root cwd, in a script with a `#!/bin/bash -l` shebang:
#
#      source scripts/slurm/_activate_env.sh
#
#  Set CONDA_ENV=<name> before sourcing to use a different env (default CreditICL).
# =============================================================================

# A login shell or an older direct submission can reintroduce model credentials.
# Clear them before either runtime performs dependency checks. Leave logins alone.
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
    for _name in TABPFN_TOKEN TABPFN_API_KEY HF_TOKEN HF_TOKEN_PATH HF_HUB_TOKEN \
            HUGGING_FACE_HUB_TOKEN HUGGINGFACE_HUB_TOKEN HUGGINGFACEHUB_API_TOKEN; do
        unset "$_name" "APPTAINERENV_$_name" "SINGULARITYENV_$_name"
    done
    unset _name
fi

CONDA_ENV="${CONDA_ENV:-CreditICL}"

if [[ -n "${VSC_DATA:-}" && "${CREDITICL_LEGACY_RUNTIME:-0}" != 1 ]]; then
    source "${VSC_DATA}/CreditICL/scripts/slurm/_container_env.sh" || { return 1 2>/dev/null || exit 1; }
    if [[ -n "${SLURM_JOB_ID:-}" ]]; then
        python -m src.utils.preflight --dependencies-only || { return 1 2>/dev/null || exit 1; }
    fi
    return 0 2>/dev/null || exit 0
fi

# Only the explicit legacy path imports scientific packages on the host.
if [[ -n "${VSC_DATA:-}" ]]; then
    source "$VSC_DATA/CreditICL/scripts/slurm/_job_cache.sh" || return 1
    crediticl_cache_root=$(crediticl_private_scratch) || return 1
    crediticl_route_caches || return 1
fi

_verify_job_environment() {
    # Login shells must still activate an old environment so it can be repaired.
    # Every job, including preprocessing, checks it; jobs never install packages.
    if [[ -n "${SLURM_JOB_ID:-}" ]]; then
        python -m src.utils.preflight --dependencies-only || return $?
    fi
}

# ---------------------------------------------------------------------------
# THE PROJECT VENV COMES FIRST, if it exists.
#
# The historical `scripts/slurm/setup_venv.sh` built `$VSC_DATA/CreditICL/.venv` from
# pyproject.toml, which makes pyproject the single source of truth for what is
# installed. When that venv is present it is what we want — so we activate it
# deliberately and return, rather than treating it as something to neutralise.
#
# The Lmod module MUST be loaded too: `.venv/bin/python` is a thin link to the
# module's interpreter, and without the module its shared library is missing and
# the venv fails in a way that reads like a corrupt install.
#
# This ordering is also what makes shell auto-activation safe. A venv activated
# by ~/.bashrc used to SHADOW conda silently — `conda activate` reported success
# while `python` still resolved to the venv, which is a failure CreditPFN spent
# real time on. Now the venv is the intended environment, so the two agree.
# ---------------------------------------------------------------------------
# ARCH-SUFFIXED, and discovered rather than assumed. wICE and Mindwell are different
# microarchitectures with different module trees, so `setup_venv.sh` builds
# `.venv-$VSC_ARCH_LOCAL`. Prefer this node's arch; fall back to any venv present, because
# one built on a compatible arch still beats no environment at all.
_PROJECT_VENV="${PROJECT_VENV:-}"
if [[ -z "${_PROJECT_VENV}" ]]; then
    _repo="${VSC_DATA:-}/CreditICL"
    for _candidate in "${_repo}/.venv-${VSC_ARCH_LOCAL:-generic}" "${_repo}/.venv" \
                      "${_repo}"/.venv-*; do
        if [[ -x "${_candidate}/bin/python" ]]; then
            _PROJECT_VENV="${_candidate}"
            break
        fi
    done
fi
if [[ -n "${_PROJECT_VENV}" && -x "${_PROJECT_VENV}/bin/python" ]]; then
    # The module that BUILT this venv, recorded by setup_venv.sh. Reading it beats
    # hard-coding a name that may not exist on this node's tree.
    _py_module="$(cat "${_PROJECT_VENV}/.python_module" 2>/dev/null || true)"
    module purge 2>/dev/null || true
    if [[ -n "${_py_module}" ]]; then
        module load "${_py_module}" 2>/dev/null \
            || echo "  [activate] WARNING: module ${_py_module} did not load" >&2
    fi
    # shellcheck disable=SC1091
    source "${_PROJECT_VENV}/bin/activate"
    if [[ -n "${VSC_DATA:-}" ]]; then crediticl_route_caches || return 1; fi
    hash -r 2>/dev/null || true
    echo "  [activate] project venv: $(command -v python) ($(python -V 2>&1))" >&2
    _missing=""
    for _pkg in numpy torch sklearn yaml pandas pyarrow src; do
        python -c "import ${_pkg}" >/dev/null 2>&1 || _missing="${_missing} ${_pkg}"
    done
    if [[ -n "${_missing}" ]]; then
        echo "  [activate] venv is INCOMPLETE, missing:${_missing}" >&2
        echo "  [activate] rebuild it on a LOGIN node:" >&2
        echo "               cd \$VSC_DATA/CreditICL" >&2
        echo "               bash scripts/slurm/setup_venv.sh --legacy-maintenance" >&2
        echo "  [activate] legacy repair requires authorization; new runtimes follow the PROJECT SIF plan in docs/VSC.md." >&2
        exit 1
    fi
    _verify_job_environment || { return 1 2>/dev/null || exit 1; }
    echo "  [activate] venv complete — skipping conda" >&2
    return 0 2>/dev/null || exit 0
fi

# ---------------------------------------------------------------------------
# No project venv, so fall back to conda. An UNRELATED active virtualenv shadows
# conda and wins silently: `#!/bin/bash -l` sources ~/.bashrc, and if that
# auto-activates some other project's venv, its bin/ sits ahead of the conda
# env's on PATH. `conda activate` then reports success while `python` and `pip`
# still resolve to the VENV. CreditPFN hit exactly this. Neutralise it first.
# ---------------------------------------------------------------------------
if [[ -n "${VIRTUAL_ENV:-}" ]]; then
    echo "WARNING: a virtualenv is active (${VIRTUAL_ENV}) and would shadow conda." >&2
    echo "         Removing it from PATH for this job." >&2
    PATH="$(echo "${PATH}" | tr ':' '\n' | grep -v "^${VIRTUAL_ENV}/bin$" | paste -sd: -)"
    export PATH
    unset VIRTUAL_ENV
    unset VIRTUAL_ENV_PROMPT 2>/dev/null || true
fi

_try_source_conda() {
    if [[ -f "$1" ]]; then
        # shellcheck disable=SC1090
        source "$1"
        return 0
    fi
    return 1
}

if [[ -n "${CONDA_EXE:-}" ]] && [[ -x "${CONDA_EXE}" ]]; then
    eval "$(${CONDA_EXE} shell.bash hook)"
elif command -v conda >/dev/null 2>&1; then
    eval "$(conda shell.bash hook)"
else
    _try_source_conda "${VSC_DATA:-}/miniconda3/etc/profile.d/conda.sh"  || \
    _try_source_conda "${VSC_DATA:-}/miniforge3/etc/profile.d/conda.sh"  || \
    _try_source_conda "${VSC_DATA:-}/mambaforge/etc/profile.d/conda.sh"  || \
    _try_source_conda "${HOME}/miniconda3/etc/profile.d/conda.sh"        || \
    _try_source_conda "${HOME}/miniforge3/etc/profile.d/conda.sh"        || \
    _try_source_conda "${HOME}/mambaforge/etc/profile.d/conda.sh"        || \
    _try_source_conda "/apps/leuven/rocky9/sapphirerapids/2024a/software/Miniforge3/25.3.0-3/etc/profile.d/conda.sh" || {
        echo "ERROR: could not locate a conda/mamba installation." >&2
        echo "       Plan and validate an immutable PROJECT SIF runtime using docs/VSC.md." >&2
        echo "       Existing legacy environments must not be relocated or replaced implicitly." >&2
        exit 1
    }
fi

_prepend_conda_bin() {
    # `conda activate` sets CONDA_PREFIX but does not always win the PATH race
    # (a loaded Python Lmod module can stay ahead of it). Force the env's bin to
    # the front so `python` matches CONDA_PREFIX, then clear bash's path cache.
    [[ -n "${CONDA_PREFIX:-}" && -x "${CONDA_PREFIX}/bin/python" ]] || return 0
    PATH="${CONDA_PREFIX}/bin:${PATH}"
    export PATH
    hash -r 2>/dev/null || true
    return 0
}

_env_is_healthy() {
    if [[ -n "${VSC_DATA:-}" ]]; then crediticl_route_caches || return 1; fi
    # `conda activate` can "succeed" on an empty env, whose bin/ contributes
    # nothing and where `python` silently falls through to /bin/python. So check
    # that the interpreter really lives in the env AND that the deps import.
    local env_name="${CONDA_DEFAULT_ENV:-?}"
    local py
    py="$(command -v python || true)"
    if [[ -z "${CONDA_PREFIX:-}" || "${py}" != "${CONDA_PREFIX}"* ]]; then
        echo "  [activate] '${env_name}': python (${py:-none}) is NOT inside CONDA_PREFIX (${CONDA_PREFIX:-unset})." >&2
        return 1
    fi
    echo "  [activate] '${env_name}': python = ${py} ($(python -V 2>&1))" >&2

    # Report EVERY missing package by name, one per line. The previous version ran a
    # single combined import and printed `head -3` of the traceback — which is exactly
    # the three boilerplate lines ("Traceback", "File <string>", the import statement)
    # and cuts off the fourth line, the ModuleNotFoundError that actually names the
    # missing package. The first real cluster run produced a completely undiagnosable
    # log because of it.
    local missing=""
    local pkg
    for pkg in numpy torch sklearn yaml pandas pyarrow; do
        if ! python -c "import ${pkg}" >/dev/null 2>&1; then
            missing="${missing} ${pkg}"
        fi
    done
    if [[ -n "${missing}" ]]; then
        echo "  [activate] '${env_name}': MISSING PACKAGES:${missing}" >&2
        # The full error for the first missing one, so an ABI/CUDA failure (which is
        # not a missing package at all) is distinguishable from a plain absent import.
        local first
        first="$(echo "${missing}" | awk '{print $1}')"
        echo "  [activate] full error for '${first}':" >&2
        python -c "import ${first}" 2>&1 | tail -5 | sed 's/^/      /' >&2
        echo "  [activate] pip sees: $(python -m pip --version 2>&1 | head -1)" >&2
        return 1
    fi

    # `import src` proves the project itself is installed (`pip install -e .`), not just
    # its dependencies. Without it every script dies later on `from src.utils...`.
    if ! python -c "import src" >/dev/null 2>&1; then
        echo "  [activate] '${env_name}': dependencies are fine but the PROJECT is not installed." >&2
        echo "  [activate] review the runtime migration/legacy-repair instructions in docs/VSC.md." >&2
        return 1
    fi
    return 0
}

_activated=""
if conda activate "${CONDA_ENV}" 2>/dev/null && _prepend_conda_bin && _env_is_healthy; then
    _activated="${CONDA_ENV}"
else
    echo "WARNING: env '${CONDA_ENV}' is unusable — trying 'base' as a fallback." >&2
    if conda activate base 2>/dev/null && _prepend_conda_bin && _env_is_healthy; then
        _activated="base"
        echo "WARNING: running in the BASE env. Repair the named env when convenient." >&2
    fi
fi

if [[ -z "${_activated}" ]]; then
    echo "ERROR: no usable conda env (tried '${CONDA_ENV}' and 'base')." >&2
    conda env list >&2
    echo "" >&2
    echo "       Review the PROJECT SIF migration plan in docs/VSC.md; no environment was changed." >&2
    echo "       Preserve existing versions needed for recovery, and authorize any legacy repair explicitly." >&2
    exit 1
fi

echo "Active conda env: ${CONDA_DEFAULT_ENV:-?} ($(command -v python))"
_verify_job_environment || { return 1 2>/dev/null || exit 1; }

# The vendored architecture is generated from the pinned library dump and is
# gitignored-adjacent (it IS committed, but a stale pin makes it wrong). Cheap
# to regenerate, so do it every job rather than debugging a stale copy later.
if [[ ! -f src/models/nanotabiclv2.py ]]; then
    echo "Vendoring the model from the pinned tfm-library dump..."
    python -m src.utils.vendor_model
fi
