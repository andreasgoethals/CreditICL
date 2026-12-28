#!/bin/bash -l
# =============================================================================
#  CreditICL — PIPELINE 4: score the baselines on every real credit dataset.
#
#      sbatch scripts/slurm/evaluate.slurm   (from a clean VSC login session)
#
#  Needs a GPU because TabPFN-3 and TabICLv2 are transformers; CatBoost and the
#  linear models ignore it. wICE gpu_a100 is the cheapest GPU that fits
#  (141.667 credits/GPU-min vs 437.50 for B200 — see docs/VSC.md).
#
#  BEFORE THE FIRST RUN (README, "Offline model access"):
#    1) Reuse verified PROJECT checkpoints. For missing releases only, use the
#       approved VSC download and sign-in process on a network-enabled host.
#       Never transfer Windows credentials or put a token in a submission.
#    2) Verify the release hashes and stage only the required weights under
#       CreditICL/checkpoints on PROJECT. End the download session.
#    3) From a clean login, finish preprocessing before submitting evaluation.
# =============================================================================

#SBATCH --job-name=cicl-eval
#SBATCH --clusters=wice
#SBATCH --account=lp_verbekelab
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --gpus-per-node=1
#SBATCH --mem=120G
#SBATCH --time=12:00:00
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err
#SBATCH --export=HOME,USER,PATH,VSC_DATA,VSC_HOME,VSC_SCRATCH,VSC_PROJECT_ROOT,VSC_PROJECT_LUSTRE1,VSC_SCRATCH_LUSTRE1,VSC_SCRATCH_GPFS1,CREDITICL_PROJECT_ROOT,CREDITICL_STAGING_ROOT,CREDITPFN_STAGING_ROOT,TABPFN_STAGING_ROOT,CREDITICL_RUNTIME_IMAGE,CREDITICL_RUNTIME_MANIFEST,CREDITICL_EXPECTED_COMMIT,CREDITICL_TABPFN_DIR,CREDITICL_LEGACY_RUNTIME,CONDA_ENV,TASK,PYTORCH_CUDA_ALLOC_CONF

set -euo pipefail
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
OUTPUT_ROOT="${VSC_DATA}/CreditICL/output"   # = src.utils.paths.outputs_dir()
LOGDIR="${OUTPUT_ROOT}/logs"
mkdir -p "${LOGDIR}"
LOG="${LOGDIR}/slurm_evaluate_$(date +%Y%m%d_%H%M%S)_j${SLURM_JOB_ID}.log"
exec > "$LOG" 2>&1
echo "slurm wrapper log: ${LOG}"

cd "${VSC_DATA}/CreditICL"
source scripts/slurm/_activate_env.sh

nvidia-smi || echo "(no GPU visible — the TFM baselines will be slow or fail)"

# TabPFN-3 reads a local checkpoint file, so no token and no download is needed.
# Check the requested release before submission. A missing file cannot be fetched here.
if [[ -n "${CREDITICL_TABPFN_DIR:-}" ]]; then
    echo "TabPFN checkpoints: ${CREDITICL_TABPFN_DIR}"
    ls -la "${CREDITICL_TABPFN_DIR}" 2>/dev/null || echo "  (directory not readable)"
else
    echo "CREDITICL_TABPFN_DIR unset — falling back to project staging, then checkpoints/"
fi

python -u scripts/evaluate.py --task "${TASK:-both}" --seeds 0,1,2
