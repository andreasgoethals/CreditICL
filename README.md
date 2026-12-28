# CreditICL

CreditICL asks whether training on synthetic credit-risk tables improves predictions on real credit
datasets, and how much performance the models retain on other tasks. It studies probability of
default (PD, binary classification) and loss given default (LGD, bounded regression) with two
tabular foundation models, TabICLv2 and TabPFN-3.

Read the [executed notebooks](notebooks/README.md), [numerical results](<output/All_Results.md>)
or [figure captions](<output/CAPTIONS.md>). Research software by Andreas Goethals, KU Leuven.

## Experiments

| Experiment | Comparison | Training runs |
|---|---|---:|
| **1 · The synthetic prior** | Train TabICL from scratch on four credit mixtures. At the 50% mixture, remove five individual components in turn. Each condition uses three seeds and 12,500 updates per task. | 54 |
| **2 · Continued pretraining** | Start from each released backbone. Cross four credit mixtures with two fixed learning rates and two seeds. Each run takes 1,500 updates. | 64 |
| **3 · Constrained adaptation** | At 50% credit, compare full-model updates without decay, L2-SP, two DiagScale recipes and two Q/V LoRA recipes. Compare them with both full-update rates from Experiment 2. | 48 new + 16 reused |

Experiment 0 checks the CPU and GPU implementations, full-table evaluation and checkpoint
recovery before a campaign. By 30 November 2026 all 166 research training runs and all
Experiment 1 and 2 benchmarks had finished. Experiment 2 covers all 320 trained-checkpoint
evaluations. Experiment 3 has 82 of 240 new evaluations, including 41 of 48 final checkpoints.

The mixtures draw 0%, 25%, 50% or 100% of synthetic tasks from the credit generator in
expectation. The remaining tasks come from the public TabICL prior, also when continuing TabPFN-3.
Comparing each mixture with **0% continuation** measures the effect of replacing generic tasks
with credit tasks at the same update budget. Comparing it with **released weights** measures
the total effect of further training.
The credit package changes task format, feature exposure and filtering together. [Training configurations](config/)

At update 1,500, replacing the generic prior entirely with credit tasks changed mean PD ROC-AUC
by +0.0030 for TabICLv2 and −0.0007 for TabPFN-3. Mean LGD R² changed by −0.0010 and
−0.0321, respectively. These descriptive differences give each credit dataset equal weight
and average both fixed rates and both paired seeds. The result notebooks show how the effects
vary across datasets, rates and checkpoints. [Experiment 2 notebooks](<notebooks/2. Experiment 2/>)

## Evaluation

The benchmark covers 14 PD tables, seven LGD tables and 25 out-of-domain datasets per task.
Models use the same five folds, all fitted rows and all prediction-time-eligible features.
PD decision thresholds are tuned inside the training fold. The primary credit comparisons use
ROC-AUC for PD and R² for LGD. Alongside them, the notebooks report probability or distributional
scores, per-dataset variation and performance outside credit.

Experiments 2 and 3 compare the final checkpoint at update 1,500 and follow the trajectory
through updates 125, 250, 500 and 1,000. Both fixed learning rates and both seeds are retained.
Earlier exposure to these benchmarks, related source populations and the absence of temporal
validation limit conclusions about future borrowers. [Notebook guide](notebooks/README.md)

### Data access

All 14 PD datasets and two LGD datasets are public. Five restricted LGD datasets appear as
`PropLGD1`–`PropLGD5` and require the institution's private configuration. Dataset licences and
access terms apply. The Git repository holds the code and analysis reports. A full benchmark also
requires the licensed inputs and model weights.

| Public PD dataset | Source file | Expected path under `data/raw/pd/` |
|---|---|---|
| PD13 · Bank Loan Status Dataset | `credit_train.csv` · 100,000 rows | `0009.bank_status.csv` |
| PD14 · Loan Default Prediction, Imperial College London | `train_v2.csv` · 105,471 rows | `0011.loan_default.csv` |

PD14 defines a positive event as positive recorded loss. [PD13 source](https://www.kaggle.com/datasets/zaurbegiev/my-dataset) · [PD14 competition](https://www.kaggle.com/competitions/loan-default-prediction)

## Local setup

Install Git, uv and Python 3.12. The local environment uses a checkout-specific directory
outside the repository. The CUDA image has its own versioned build and validation process.
Run these commands from PowerShell, checking each exit code before continuing.

~~~powershell
git clone --recurse-submodules https://github.com/andreasgoethals/CreditICL.git
cd CreditICL
$py = (py -3.12 -c "import sys; print(sys.executable)")
$env:PYTHONUTF8 = '1'
$gitRoot = Split-Path (Split-Path (Get-Command git).Source -Parent) -Parent
$env:Path = (Join-Path $gitRoot 'bin') + ';' + $env:Path
& $py -B -m src.utils.dev paths
& $py -B -m src.utils.dev sync --extra dev --python 3.12
& $py -B -m src.utils.dev tree
& $py -B -m src.utils.dev run --extra dev -- python -m pytest -q
~~~

The primary checkout owns `~/Project Work/CreditICL/.venv`. Its `.project-root` marker
identifies the checkout. Registered Git worktrees and builds inside the project work
folder use `checkouts/<path hash>/.venv` below the same work folder. Run the
`paths` command first. Create each environment from the lock with copy mode.
Only the uv package cache is shared. Never move an installed environment.

On a workstation with `project-work`, start a foreground task from a registered
checkout using `project-work run codex -- <absolute-python> -B <absolute-script>`.
The script starts in disposable scratch. Read `PROJECT_REPO_ROOT` to locate the
checkout and `PROJECT_RUN_DIR` for temporary work. Keep durable outputs outside
scratch. The local launcher preserves the managed temporary paths. Inspect retained
failure evidence before retiring it.

Keep credentials outside the checkout, including ignored files. Use placeholders
only in reviewable examples such as `.env.example` and `.env.production.template`.

The `check` command runs tests and Ruff checks. Routine commands require a current
lock. After an intentional dependency change, regenerate it with
`python -B -m src.utils.dev lock --python 3.12` and review the diff.

To compare against an authorized baseline, set `CREDITICL_BASELINE_PROCESSED` to the directory containing its PD and LGD tables. Without it, the optional cross-project comparison is skipped.

The public notebooks show the reviewed figures inline alongside code and text results. Reproduction requires authorized
data, a verified [analysis snapshot](documentation/RESULTS.md), and the [notebook steps](notebooks/README.md).
Running the notebooks locally saves inline figures directly in the same files under `notebooks/`.
PDF exports stay under `output/figures/`. Model weights stay on the cluster.

## Offline model access

On VSC, check for existing approved weights first. The TabPFN-3 baselines look in
`CREDITICL_TABPFN_DIR`, then `CreditICL/checkpoints/` on PROJECT, then the checkout's
`checkpoints/`. PD uses `tabpfn-v3-classifier-v3_default.ckpt` and LGD uses
`tabpfn-v3-regressor-v3_default.ckpt`. Keep the released TabICLv2 weights on PROJECT too.

For a missing release, use an approved network-enabled VSC host and the provider's
authorized download flow. Accept the applicable licence and use the approved cluster
sign-in if required. Select the exact released files, verify their checksums against
the approved release and stage only the verified weights. Keep login files out of
staging and backups. Close the download session. From a clean VSC login with no
exported credentials, finish preprocessing and submit the [offline evaluation](scripts/slurm/evaluate.slurm).
Never put credentials in Slurm options, scripts, plans or login startup files.

Windows access is separate. For an authorized local operation, allow public access
or an existing provider sign-in. If a key is required, use Windows Credential Manager
via `project-secret status NAME` and `project-secret run NAME -- "ABSOLUTE_EXE" "ABSOLUTE_SCRIPT"`
with only the required name (`TABPFN_TOKEN` or `HF_TOKEN`). Review both programs first.
The supplied key is for that process only. Keep native login paths unchanged and
never pass keys to shells, agents, jobs or VSC. Keep delegated API access separate.

## Slurm runtime caches

The [container launcher](scripts/slurm/container_python) uses the verified PROJECT image.
For each invocation it creates a private directory on `VSC_SCRATCH_NODE`, falling back
to native `VSC_SCRATCH`. It checks the effective cache paths and write access inside
Apptainer before starting Python. Missing or misdirected caches stop the launch.
The [cache helper](scripts/slurm/_job_cache.sh) lists the managed variables.
Stage inputs, weights and resume state separately. The scratch fallback applies only
to disposable caches. It does not relax the trainer's storage requirements.

## Code and references

The [experiment configs](config/) and [design resolver](src/experiments/design.py) define the grid.
[Data preparation](src/data/), [synthetic generation](src/prior/), [training](src/train/) and
[evaluation](src/eval/) implement the comparisons. The [TFM](tfm-library/) and [VSC](vsc-library/)
submodules pin the reference material. Record the Git revision, runtime and resolved configuration
when reproducing a result.

Cite CreditICL as software and cite the model reports for the backbones used.
The MIT licence covers the original project code. Third-party code, datasets and model weights
retain their own terms. [Software citation](CITATION.cff) · [TabICLv2](https://arxiv.org/abs/2602.11139) · [TabPFN-3](https://arxiv.org/abs/2605.13986) · [Project licence](LICENSE) · [TabPFN-3 model licence](https://huggingface.co/Prior-Labs/tabpfn_3/blob/main/LICENSE)

## Based on the repository template

Created from [andreasgoethals/0.-Template](https://github.com/andreasgoethals/0.-Template).
