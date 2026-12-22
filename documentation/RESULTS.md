# CreditICL results

Read [All_Results.md](../output/All_Results.md) for the final printed summaries from the executed notebooks.
[CAPTIONS.md](../output/CAPTIONS.md) lists the figures in notebook order and explains their units, controls
and aggregation. Each figure's vector PDF and caption metadata are under the ignored `output/figures/` directory.

## Reproduce an analysis version

A batch consists of three files in an immutable version directory. The tables archive contains CSV and JSONL members. The evidence archive preserves the remaining analysis files, including receipts, failed logs and historical reports. The index records revision, names, original byte lengths, member hashes and separate archive hashes. Compare this index to a trusted source manifest before use.

From a locked project environment, supply an already filtered, verified and quiescent input directory. Choose a new version for each publication. A producer can continue to use ordinary paths in a separate active campaign until the results have been verified and sealed.

~~~powershell
python -m src.utils.snapshot publish analysis-input output/snapshots/v1 --revision SOURCE_COMMIT
python -m src.utils.snapshot verify output/snapshots/v1
python -m src.utils.snapshot prepare output/snapshots/v1 v1
$env:CREDITICL_ANALYSIS_VIEW = 'v1'
~~~

The last two steps create and select a fresh external analysis directory for consumers that expect files. Prepare once, then set the variable in each new notebook session. Keep this directory private and separate from training and validation. Clear the variable before starting a new campaign. To check a recovery copy, use `python -m src.utils.snapshot restore output/snapshots/v1 fresh-destination`. Existing destinations are refused. A failed stage is never published. Inspect failed stages before retrying into a fresh path.

## What establishes completion?

| Record | What it establishes |
|---|---|
| `experiment_0/report/{cpu_validation,validation}.json` | CPU or GPU validation on the recorded source, runtime and inputs. |
| `experiment_<N>/runs/<run>/config.json` and `summary.json` | The resolved training recipe, completed update count and cumulative training time. |
| `runs/<run>/logs/`, `progress.csv`, `telemetry.csv`, `weights.csv` | Training losses, small-context monitoring, sampled resource use and weight displacement where recorded. |
| `benchmark/pd/` or `benchmark/lgd/`, and `benchmark/ood/` | Credit and out-of-domain scores for each dataset, model, seed and fold. |
| `benchmark/receipts/<tag>.json` | The request and hashes of its completed credit and OOD score files. |
| `manifests/` | Submission records and provenance for collected analysis files. |

Experiments 1–3 own their training and benchmark records. The eight shared reference results
come from released TabICLv2 and TabPFN-3, CatBoost and linear models on PD and LGD. They live
under `reference/benchmark/`. Experiment 3 reuses the matching 50% credit runs from Experiment 2.

At the primary endpoint the benchmark tag has no step suffix. Earlier checkpoints use
`_s<step>`. Historical tags ending in `_ctx1024` identify capped-context results. Protocol 9
panels use the current full-table scores. A progress journal records reusable folds from an
interrupted benchmark. Verify the final receipt before counting the checkpoint as complete.

## Collect and reproduce an analysis snapshot

A collector inventories the cluster's DATA and PROJECT output trees. Filter this inventory with
the command below, transfer the listed members, and verify their byte sizes and SHA-256 hashes
before loading them locally. Retain the collection time and production commit with the snapshot.
Raw scores, predictions, logs, machine-specific manifests and restricted inputs stay outside Git.

~~~bash
python -m src.utils.result_manifest inventory.json --out analysis.json
~~~

This command writes the transfer plan. Model checkpoints, optimizer state, runtime images and
prior pools stay on VSC. Released weights, raw and processed inputs, and the pinned OOD cache
are separate persistent assets on PROJECT.

The [notebook runner](../src/utils/run_notebooks.py) regenerates the saved notebook outputs,
PDFs, caption manifests and combined reports. Each notebook owns only its own figure directory.
[Notebook guide](../notebooks/README.md)
