#!/bin/bash
# Source on the host. Never reuse a directory inherited through sbatch --export=ALL.
crediticl_private_scratch() {
    local candidate root protected path
    local job=${SLURM_JOB_ID:-login}
    [[ -z "${SLURM_JOB_ID:-}" || "$job" =~ ^[0-9]+$ ]] || return 2
    for candidate in "${VSC_SCRATCH_NODE:-}" "${VSC_SCRATCH:-}"; do
        [[ "$candidate" == /* ]] || continue
        root=$(cd -P -- "$candidate" 2>/dev/null && pwd -P) || continue
        [[ "$root" != / && -w "$root" && -x "$root" && "$root" != *[:,]* ]] || continue
        for protected in "$HOME" "${VSC_HOME:-}" "${VSC_DATA:-}"; do
            [[ -d "$protected" ]] || continue
            path=$(cd -P -- "$protected" && pwd -P) || return 2
            [[ "$root/" != "$path/"* ]] || continue 2
        done
        mktemp -d -- "$root/crediticl-$job-XXXXXXXX" && return 0
    done
    echo "CreditICL requires writable node-local or native scratch outside HOME and DATA" >&2
    return 2
}

crediticl_route_caches() {
    local key path
    crediticl_cache_keys=(
        TMPDIR TEMP TMP XDG_CACHE_HOME HF_HOME HF_HUB_CACHE HF_ASSETS_CACHE HF_XET_CACHE
        HF_DATASETS_CACHE TORCH_HOME TORCH_EXTENSIONS_DIR TRITON_CACHE_DIR
        TORCHINDUCTOR_CACHE_DIR CUDA_CACHE_PATH NUMBA_CACHE_DIR MPLCONFIGDIR
        PIP_CACHE_DIR PYTHONPYCACHEPREFIX APPTAINER_TMPDIR APPTAINER_CACHEDIR
    )
    for key in "${crediticl_cache_keys[@]}"; do
        path="$crediticl_cache_root/$key"
        mkdir -p -- "$path" || return 2
        export "$key=$path" "APPTAINERENV_$key=$path"
    done
}

# Pass the expected paths as arguments, independently of the clean environment.
# Bash replaces itself so Slurm signals still reach the actual interpreter.
crediticl_cache_command() {
    crediticl_command=(/bin/bash -ec '
        root=$1
        shift
        [[ -O "$root" && -d "$root" && ! -L "$root" && $(stat -c %a "$root") =~ ^2?700$ ]] ||
            { echo "Invalid private cache root: $root" >&2; exit 2; }
        while [[ $1 != -- ]]; do
            key=$1
            shift
            path="$root/$key"
            [[ ${!key:-} == "$path" && -d "$path" && -O "$path" && ! -L "$path" ]] ||
                { echo "Invalid container cache: $key" >&2; exit 2; }
            probe=$(mktemp -- "$path/.write-XXXXXXXX")
            rm -- "$probe"
        done
        shift
        exec "$@"
    ' crediticl-cache "$crediticl_cache_root" "${crediticl_cache_keys[@]}" --)
}
