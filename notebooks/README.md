# Reading the CreditICL notebooks

For the main findings, start with the final-results notebooks in chapters 1 and 2. Chapter 3
pairs constrained updates with the full-model runs from chapter 2. Chapter 0 explains the
benchmark populations and shows what the synthetic generators actually produce. The training
notebooks give the loss traces and development diagnostics behind the comparisons.

| Question | Where to look | What the comparison tells you |
|---|---|---|
| Which features of credit tables does the prior reproduce? | [0.1–0.3 · Data and priors](<0. General/>) | Compare real tables, accepted synthetic tasks and controlled mechanism draws. Raw LGD endpoint mass measures full recovery and total loss. Standardized endpoint ties measure repeated minima and maxima. |
| Does the credit prior help from scratch? | [1.3 PD and 1.4 LGD · Results](<1. Experiment 1/>) | Compare each mixture with 0% credit. At 50%, each component removal shows its contribution in the presence of the remaining components. |
| What changes when continuing a released model? | [2.3 PD and 2.4 LGD · Results](<2. Experiment 2/>) | Compare each credit mixture with the 0% continuation at the same rate and seed, then with the released weights. Read credit and out-of-domain scores together. |
| Does restricting weight updates preserve generality? | [3.1 · Retention](<3. Experiment 3/>) | Compare six recipes on the same 50% mixture. No decay versus ordinary decay tests shrinkage. L2-SP versus no decay tests anchoring to the released weights. |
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
tables limit generalisation. Native OOD regression CRPS is reported per dataset because target
units differ.

Both continuation experiments retain updates 125, 250, 500, 1,000 and 1,500. The final update
is the primary endpoint. Trajectory panels use the measured checkpoints in order and mark gaps
in coverage. The 16 full-update baselines in chapter 3 reuse the corresponding chapter 2 models.
Coverage counts describe files in the imported snapshot. A completed training log establishes
that weights were produced. A benchmark receipt and its score files establish that a checkpoint
was evaluated.

In 2.1 and 2.2, the paired development table compares the released model with the final
checkpoint under the short-context monitor. Use 2.3 and 2.4 for full-table checkpoint
trajectories. Notebook 2.4 follows up the largest LGD failure on `video_transcoding`. Its
figure divides each fold's RMSE by the released model's RMSE on that same fold and shows
each rate and seed. The accompanying table reports R² and tests sensitivity to excluding
that dataset from the OOD average. Notebook 3.1 reports available credit and OOD checkpoints
before comparing the six retention recipes.

## Inputs and reproduction

The data exploration notebook uses available local benchmark inputs. The two prior notebooks
draw fresh synthetic tasks. The binary illustration and the production-route diagnostic answer
different questions. The former fixes the number of classes and disables statistical filtering.
The latter uses the production slot plan, native class counts and acceptance rules.

Training and results notebooks read compact records. A filtered local copy is sufficient for
analysis. Weights and optimizer states stay on VSC. [Analysis file layout](<../documentation/RESULTS.md>)

After selecting a [verified analysis view](../documentation/RESULTS.md) in the project environment, run all 12 notebooks or select the chapter or stems you need.
Use one draw worker to reproduce the saved Windows illustrations. Changing the worker count
changes their random streams.

~~~powershell
$env:CREDITICL_DRAW_WORKERS = '1'
python -m src.utils.run_notebooks --workers 1 --timeout 7200
~~~

~~~powershell
python -m src.utils.run_notebooks --only 1.
python -m src.utils.run_notebooks --only 1.3 1.4
~~~

Each notebook executes in a fresh kernel and ends with a printed summary in section order.
The runner saves full inline renders under ignored `output/executed/` and keeps text and execution counts
in the source notebooks. To stage a review without updating the sources, set
`CREDITICL_NOTEBOOK_OUTPUT_ROOT` to a fresh absolute directory. Publish only reviewed text outputs. Exported vector PDFs use the shared A4
style and carry captions in the notebook's figure manifest. The two compiled reports provide
the same results and captions for reading outside Jupyter.
[Results](<../output/All_Results.md>) · [Captions](<../output/CAPTIONS.md>)

The figures use matched controls across training, signed effects and dataset-level variation.
Examples of these choices in the pinned literature include TabICLv2 Figure 10, Real-TabPFN
Figures 4–6 and Ning et al. Figure 2.
[TabICLv2](../tfm-library/papers/2026/09_Qu_et_al._TabICLv2_A_better_faster_scalable_and_open_tabular_foundation_model.pdf) · [Real-TabPFN](../tfm-library/papers/2025/07_Garg_et_al._Real_TabPFN_Improving_Tabular_Foundation_Models_via_Continued_Pre_training_With_Real_World_Data.pdf) · [Test-time compute](../tfm-library/papers/2026/10_Ning_et_al._Test_Time_Compute_for_Tabular_Foundation_Models_Mechanisms_Gains_and_Limits.pdf)
