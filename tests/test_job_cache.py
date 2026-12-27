"""Offline checks for cache placement before the interpreter starts."""

import os
import subprocess
from pathlib import Path

import pytest

SLURM = Path(__file__).resolve().parents[1] / "scripts/slurm"


def bash(tmp_path, commands):
    script = (SLURM / "_job_cache.sh").read_text()
    subprocess.run(
        ["bash", "-ec", script + """
        set -u
        export SLURM_JOB_ID=45 HOME=$PWD/home VSC_HOME=$PWD/home VSC_DATA=$PWD/data
        export VSC_SCRATCH_NODE=$PWD/node VSC_SCRATCH=$PWD/native
        mkdir home data node native
        """ + commands],
        cwd=tmp_path, check=True,
    )


def test_scratch_is_private_fresh_and_fails_closed(tmp_path):
    bash(tmp_path, """
        first=$(crediticl_private_scratch)
        second=$(crediticl_private_scratch)
        [[ $first == "$PWD/node/"* && $second != "$first" ]]
        for VSC_SCRATCH_NODE in / relative "$PWD/absent" "$HOME" "$VSC_DATA"; do
            fallback=$(crediticl_private_scratch)
            [[ $fallback == "$PWD/native/"* ]]
        done
        VSC_SCRATCH="$HOME"
        if crediticl_private_scratch; then exit 1; fi
        VSC_SCRATCH="$PWD/native"
        SLURM_JOB_ID='../invalid'
        if crediticl_private_scratch; then exit 1; fi
    """)


def test_overrides_inherited_cache_locations(tmp_path):
    bash(tmp_path, """
        export CUDA_CACHE_PATH=/old APPTAINERENV_CUDA_CACHE_PATH=/other
        crediticl_cache_root=$(crediticl_private_scratch)
        crediticl_route_caches
        for key in HF_HOME TORCH_HOME TORCH_EXTENSIONS_DIR TRITON_CACHE_DIR CUDA_CACHE_PATH \
                   TORCHINDUCTOR_CACHE_DIR NUMBA_CACHE_DIR MPLCONFIGDIR XDG_CACHE_HOME PIP_CACHE_DIR \
                   APPTAINER_CACHEDIR APPTAINER_TMPDIR TMPDIR; do
            forward=APPTAINERENV_$key
            [[ ${!key} == "$crediticl_cache_root/$key" && ${!forward} == "${!key}" && -d ${!key} ]]
        done
    """)


@pytest.mark.skipif(os.name == "nt", reason="Requires POSIX mode and owner checks")
def test_clean_environment_rejects_missing_or_remapped_cache_before_payload(tmp_path):
    bash(tmp_path, """
        crediticl_cache_root=$(crediticl_private_scratch)
        crediticl_route_caches
        crediticl_cache_command
        "${crediticl_command[@]}" true
        unset CUDA_CACHE_PATH
        if "${crediticl_command[@]}" touch executed; then exit 1; fi
        export CUDA_CACHE_PATH=$HOME
        if "${crediticl_command[@]}" touch executed; then exit 1; fi
        [[ ! -e executed ]]
    """)
