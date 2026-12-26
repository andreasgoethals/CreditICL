# Reading the CreditICL notebooks

For the main findings, start with the final-results notebooks in chapters 1 and 2. Chapter 3
pairs constrained updates with the full-model runs from chapter 2. Chapter 0 explains the
benchmark populations and shows what the synthetic generators actually produce. The training
notebooks give the loss traces and development diagnostics behind the comparisons.

| Question | Where to look | What the comparison tells you |
|---|---|---|
| Which features of credit tables does the prior reproduce? | [0.1–0.3 · Data and priors](<0. General/>) | Compare real tables, accepted synthetic tasks and controlled mechanism draws. Notebook 0.2 places the class balance of both generators beside the PD benchmark. Raw LGD endpoint mass measures full recovery and total loss. Standardized endpoint ties measure repeated minima and maxima. |
| Does the credit prior help from scratch? | [1.3 PD and 1.4 LGD · Results](<1. Experiment 1/>) | Compare each mixture with 0% credit, reading credit and out-of-domain effects on the same row. At 50%, each component removal shows its contribution in the presence of the remaining components. |
| What changes when continuing a released model? | [2.3 PD and 2.4 LGD · Results](<2. Experiment 2/>) | Compare each credit mixture with the 0% continuation at the same rate and seed, then with the released weights. Read credit and out-of-domain scores together. |
| Does restricting weight updates preserve generality? | [3.1 · Retention](<3. Experiment 3/>) | Check coverage first. Then compare six recipes and both full-update rates with the released weights, all on the 50% mixture. No decay versus ordinary decay tests shrinkage. L2-SP versus no decay tests anchoring to the released weights. |
| What happened during optimization? | [1.1–1.2 · Scratch](<1. Experiment 1/>) and [2.1–2.2 · Continued pretraining](<2. Experiment 2/>) | Inspect training coverage, losses, monitoring performance and parameter drift where recorded. Loss spikes are measured in logged windows of 100 updates. |

## How to read an effect

A signed difference is treatment minus the labelled comparator. A positive ROC-AUC or R²
difference favours the treatment. A negative log-loss or error difference favours the
treatment. Look at per-dataset differences alongside averages. A few large gains or losses
can determine the average even when most datasets move in the other direction.

The publication benchmarks use five common folds and include all fitted rows and eligible
features. For dataset-paired effects, folds and training seeds are averaged within dataset.
A dataset-level bootstrap interval describes variation across datasets. The two continuation
seeds show observed training variation. Shared sources and prior inspection of some benchmark
tables limit generalisation. The final OOD regression tables in 1.4 and 2.4 report descriptive CRPS in units of
each training fold’s target range. The held-out values can fall outside that range.
Keep those averages separate from credit CRPS. Its trajectories use loss fractions.

Both continuation experiments retain updates 125, 250, 500, 1,000 and 1,500. The final update
is the primary endpoint. Trajectory panels use the measured checkpoints in order and mark gaps
in coverage. The 16 full-update baselines in chapter 3 reuse the corresponding chapter 2 models.
Coverage counts describe files in the imported snapshot. A completed training log establishes
that weights were produced. A benchmark receipt and its score files establish that a checkpoint
was evaluated.

In 2.1 and 2.2, the paired development table compares the released model with the final
checkpoint under the short-context monitor. Use 2.3 and 2.4 for full-table checkpoint
trajectories, drawn as the change from released weights. Both notebooks show every OOD dataset
beside its mean and median. Notebook 2.4 follows up the largest LGD failure on `video_transcoding`
in a table that also reports the mean change on the other 24 datasets. Notebook 3.1 maps the
scored checkpoints before comparing recipes and withholds effects for incomplete groups.

### What is drawn and what stays in tables

A figure is kept when position, spread or agreement matters. Exact scores, secondary metrics
and near-constant diagnostics stay in the tables and the printed summary of each notebook.

| Result | Where it appears | Reason |
|---|---|---|
| Credit and OOD effects | One row per recipe, in aligned panels | The gain and its cost belong to the same model. |
| Some OOD changes in 1.3, 1.4 and 2.4 | Labelled symmetric-log axis | One failed recipe would hide all other effects on a linear axis. |
| Feature width and missing-entry checks in 0.2 | Tables | Width is matched by design. The missing-entry check is one controlled draw. |
| Scratch models against released weights | Printed summary in 1.3 and 1.4 | The pretraining budgets differ, so the gap does not isolate the prior. |
| Intermediate checkpoints in 3.1 | Table with gaps marked | Most recipes have scores at only two updates. |

## Inputs and reproduction

The data exploration notebook uses available local benchmark inputs. The two prior notebooks
draw fresh synthetic tasks. The binary illustration and the production-route diagnostic answer
different questions. The former fixes the number of classes and disables statistical filtering.
The latter uses the production slot plan, native class counts and acceptance rules.

Training and results notebooks read compact records. A filtered local copy is sufficient for
analysis. Weights and optimizer states stay on VSC. [Analysis file layout](<../documentation/RESULTS.md>)

After selecting a [verified analysis view](../documentation/RESULTS.md), run all 12
notebooks from the repository root in the locked environment with one call.

~~~python
from src.utils.run_notebooks import run_all

results = run_all()
~~~

In a Windows Python script, put the call inside `if __name__ == "__main__":` so that
worker imports cannot recursively launch another batch. In Jupyter, call it directly.

The equivalent terminal command is `python -m src.utils.run_notebooks`. Automatic scheduling
uses CPU affinity, available memory and declared Slurm limits. It starts the long prior
runs early and fits smaller notebooks around them. The estimates include the wide PD
inputs. An oversized notebook runs alone and still needs enough memory to finish.
Each result reports its status, elapsed seconds, figure count and any error. Reports
stay in chapter order and are rebuilt only when the entire selected batch succeeds.

Use `run_all(max_workers=2)` to cap simultaneous kernels or `run_all(max_workers=1)`
for serial operation. For a machine-wide slot that allows one notebook per invocation,
run each stem separately in order. Never share a writable destination between runners.

~~~powershell
python -m src.utils.run_notebooks --only 1.
python -m src.utils.run_notebooks --only 1.3 1.4 --workers 1
~~~

The runner uses single-threaded numerical libraries per kernel. Leave
`CREDITICL_DRAW_WORKERS` unset or set it to `1` for the published random streams.
Changing this value changes the synthetic sample. The prior notebooks reuse the
first 120 matching single-stream draws from each fresh illustration. Within a fresh
kernel, repeated checkpoint plots read each verified analysis panel once. Keep
that view immutable for the entire run. Live training results bypass this cache.
After a successful run, close the kernels and [release the working copy](../documentation/RESULTS.md#release-the-working-copy).
The inline figures remain visible without the extracted files.

Each notebook executes in a fresh kernel and ends with a printed summary in section order.
A successful local run saves the full results, including inline figures, in the same
`.ipynb` files you open under `notebooks/`. Failed executions leave the last successful
notebook intact. VSC attempts use isolated storage. For an explicitly separate review,
set `CREDITICL_NOTEBOOK_OUTPUT_ROOT` to a fresh absolute directory outside the checkout.

### Publishing inline figures on GitHub

Git carries the reviewed source, execution counts, text results and inline PNG plots. For a fresh checkout,
run `python -IB src/utils/notebook_filter.py --install` once from the project root using
a stable Python interpreter. This installs a Git clean filter for this repository only.
Reinstall after changing the filter or moving the checkout or interpreter. The filter
removes errors and diagnostic streams when staging. Both Jupyter and GitHub display
the saved plots without external image files. Keep standalone exports out of Git.

Review the staged diff and run `python -m src.utils.check_publication --staged` before
committing. Inspect every plot for private data. The check validates PNG format and
rejects attachments and standalone figure files. It cannot review the pixels for you.

Exported vector PDFs use the shared A4
style and carry captions in the notebook's figure manifest. The two compiled reports provide
the same results and captions for reading outside Jupyter.
[Results](<../output/All_Results.md>) · [Captions](<../output/CAPTIONS.md>)

The figures use matched controls across training, signed effects and dataset-level variation.
Examples of these choices in the pinned literature include TabICLv2 Figure 10, Real-TabPFN
Figures 4–6 and Ning et al. Figure 2.
[TabICLv2](../tfm-library/papers/2026/09_Qu_et_al._TabICLv2_A_better_faster_scalable_and_open_tabular_foundation_model.pdf) · [Real-TabPFN](../tfm-library/papers/2025/07_Garg_et_al._Real_TabPFN_Improving_Tabular_Foundation_Models_via_Continued_Pre_training_With_Real_World_Data.pdf) · [Test-time compute](../tfm-library/papers/2026/10_Ning_et_al._Test_Time_Compute_for_Tabular_Foundation_Models_Mechanisms_Gains_and_Limits.pdf)
