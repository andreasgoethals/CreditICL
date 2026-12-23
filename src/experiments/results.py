"""Complete benchmark cells for continuation curves and reused Exp3 baselines.

These are analysis readers, not launch gates. Launch uses the stronger
checkpoint/input/package receipts in benchmark_status. Downloaded CSVs can be
analysed without copying hundreds of GB of checkpoints to the laptop.
"""
from __future__ import annotations

import os
import warnings
from functools import lru_cache

import numpy as np
import pandas as pd

from src.data.dataset_registry import canonical_slug
from src.eval.protocol import PROTOCOL, N_FOLDS, checkpoint_steps
from src.experiments.design import SEEDS, RETENTION_RECIPES, retention_baseline
from src.utils import paths
from src.utils.config import expand_with_seeds, load, run_name


def released_score(track, backbone, domain, metric):
    """Shared step-zero reference, with the same datasets as the CPT curves."""
    if track not in {"pd", "lgd"} or backbone not in {"tabicl", "tabpfn3"}:
        raise ValueError("Unknown benchmark track or backbone")
    model = "tabiclv2" if backbone == "tabicl" else "tabpfn3"
    if domain == "credit":
        cfg = load(paths.config_path(f"Exp2_{track.upper()}"), allow_placeholders=True)
        datasets = cfg["eval"]["dev_datasets"] + cfg["eval"]["holdout_datasets"]
        path = paths.benchmark_dir(paths.REFERENCE, track) / f"results_reference_{track}_{model}.csv"
    elif domain == "ood":
        from src.eval.ood import list_ood_datasets
        datasets = [d.name for d in list_ood_datasets("classification" if track == "pd" else "regression")]
        path = paths.benchmark_dir(paths.REFERENCE, "ood") / f"ood_results_reference_{track}_{model}.csv"
    else:
        raise ValueError("Unknown benchmark domain")
    if not datasets:
        return None
    # A complete shared reference is useful before the CPT campaign finishes.
    # Validate its own cells instead of depending on every final trained arm.
    part = read_cells(path, datasets, identity=model)
    if part is None or part.empty or metric not in part:
        return None
    scores = pd.to_numeric(part[metric], errors="coerce")
    if not np.isfinite(scores).all():
        return None
    return float(scores.groupby(part.dataset).mean().mean())


def read_cells(path, datasets, *, identity, step=None):
    if not path.is_file():
        return None
    try:
        df = pd.read_csv(path)
        df["dataset"] = df["dataset"].map(lambda key: canonical_slug(key) or key)
        keys = list(df[["dataset", "seed", "fold"]].itertuples(index=False, name=None))
        expected = {(d, 0, fold) for d in datasets for fold in range(N_FOLDS)}
        from src.eval.comparisons import identities
        valid = (len(keys) == len(expected) and set(keys) == expected
                 and df["status"].eq("ok").all() and df["protocol"].eq(PROTOCOL).all()
                 and identities(df).eq(identity).all())
        if step is not None:
            valid &= "info_checkpoint_step" in df and df.info_checkpoint_step.eq(step).all()
        if not valid:
            raise ValueError("wrong identity/step/protocol or incomplete five-fold coverage")
        # CSV-only analysis cannot verify remote input receipts, but must never
        # relabel explicitly capped/subsampled evidence as a full-table result.
        for column in ("context_cap", "info_context_cap", "info_row_cap"):
            if column in df and df[column].notna().any():
                raise ValueError(f"full-table benchmark has a recorded {column}")
        if "subsampled" in df and not df["subsampled"].astype(str).str.lower().isin(("false", "0")).all():
            raise ValueError("full-table benchmark records subsampling")
        for columns in (("n_train", "n_train_used"),
                        ("prep_features_in", "prep_features_used", "n_features_used")):
            if any(c in df for c in columns):
                counts = df[list(columns)].apply(pd.to_numeric, errors="coerce")
                if (not np.isfinite(counts.to_numpy()).all() or not counts.gt(0).all().all()
                        or not counts.eq(counts.round()).all().all()
                        or not counts.eq(counts.iloc[:, 0], axis=0).all().all()):
                    raise ValueError("full-table benchmark did not retain all training rows/features")
        if "pred_nonfinite_frac" in df and not pd.to_numeric(df["pred_nonfinite_frac"], errors="coerce").eq(0).all():
            raise ValueError("benchmark discarded non-finite predictions")
        return df
    except (ValueError, KeyError, OSError) as exc:
        warnings.warn(f"Withheld {path.name}: {exc}", stacklevel=2)
        return None


def benchmark_frames(track: str, experiment: int, *, domain="credit", final_only=False):
    """Reuse validated frames only inside a fresh kernel on a frozen analysis view."""
    if os.environ.get("CREDITICL_NOTEBOOK_BATCH") == "1" and os.environ.get("CREDITICL_ANALYSIS_VIEW"):
        root = paths.outputs_dir()
        marker = root / ".verified.json"
        if marker.is_file():
            return _frozen_frames(root, marker.read_bytes(), track, experiment, domain, final_only).copy()
    return _load_frames(track, experiment, domain, final_only)


@lru_cache(maxsize=8)
def _frozen_frames(root, marker, track, experiment, domain, final_only):
    # The root and verification marker are part of the cache key. No cross-kernel state.
    return _load_frames(track, experiment, domain, final_only)


def _load_frames(track, experiment, domain, final_only):
    """Every available complete checkpoint; an absent seed is never averaged away."""
    cfg = load(paths.config_path(f"Exp{experiment}_{track.upper()}"), allow_placeholders=True)
    runs = expand_with_seeds(cfg)
    selections = [(experiment, r, r["_grid"]["array_index"], r.get("method", "full_wd")) for r in runs]
    if experiment == 3:
        baselines = expand_with_seeds(load(paths.config_path(f"Exp2_{track.upper()}"), allow_placeholders=True))
        for run in baselines:
            if retention_baseline(run):
                treatment = "full_wd" if run["lr_index"] == 0 else "full_wd_lower"
                selections.append((2, run, run["_grid"]["array_index"], treatment))
    if domain == "credit":
        datasets = cfg["eval"]["dev_datasets"] + cfg["eval"]["holdout_datasets"]
    elif domain == "ood":
        from src.eval.ood import list_ood_datasets
        datasets = [d.name for d in list_ood_datasets("classification" if track == "pd" else "regression")]
    else:
        raise ValueError("Unknown benchmark domain")
    if not datasets:
        return pd.DataFrame()
    frames = []
    prefix = "results" if domain == "credit" else "ood_results"
    folder_track = track if domain == "credit" else "ood"
    for exp, run, index, method in selections:
        steps = checkpoint_steps(run)[:1] if final_only else checkpoint_steps(run)
        for step in steps:
            tail = "" if step == run["train"]["max_steps"] else f"_s{step}"
            path = paths.benchmark_dir(exp, folder_track) / f"{prefix}_exp{exp}bench_{track}_a{index}{tail}.csv"
            frame = read_cells(path, datasets, identity=run_name(run), step=step)
            if frame is None:
                continue
            frames.append(frame.assign(architecture=run["architecture"], treatment=method,
                evaluation_role="fixed_design_credit" if domain == "credit" else "ood_not_used_for_selection",
                learning_rate=run["train"]["lr"], lr_index=run.get("lr_index", 0),
                mixture=run["prior"]["credit_fraction"], training_seed=run["seed"], checkpoint_step=step))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def complete_scores(frame, metric, *, experiment):
    """Equal dataset weights, paired registered seeds; no partial-group summaries."""
    if frame.empty or metric not in frame:
        return pd.DataFrame()
    keys = ["architecture", "lr_index", "mixture"] if experiment == 2 else ["architecture", "treatment"]
    rows = []
    for group, part in frame.groupby(keys + ["checkpoint_step"]):
        if set(part.training_seed.unique()) != set(SEEDS) or not np.isfinite(part[metric]).all():
            continue
        datasets = [set(g.dataset) for _, g in part.groupby("training_seed")]
        if any(ds != datasets[0] for ds in datasets):
            continue
        scores = part.groupby(["training_seed", "dataset"])[metric].mean()
        by_seed = scores.groupby(level=0).mean()
        rows.append(dict(zip(keys + ["checkpoint_step"], group), mean=by_seed.mean(),
                         minimum=by_seed.min(), maximum=by_seed.max(), datasets=len(datasets[0])))
    return pd.DataFrame(rows)


def retention_pairs(baseline="full_wd"):
    """Primary L2-SP contrast isolates anchoring; sensitivity uses the lower full LR."""
    if baseline not in {"full_wd", "full_wd_lower"}:
        raise ValueError("Unknown fixed retention baseline")
    return {f"exp3_{m}": f"exp3_{'no_decay' if m == 'l2sp' and baseline == 'full_wd' else baseline}"
            for m in RETENTION_RECIPES}


def paired_retention(frame, metric, *, baseline="full_wd"):
    """Six separately reported recipes; never pool rates, backbones or checkpoints."""
    from src.eval.comparisons import paired_prior_effects
    if frame.empty:
        return pd.DataFrame()
    if frame.architecture.nunique() != 1 or frame.checkpoint_step.nunique() != 1:
        raise ValueError("Retention contrasts require one backbone and one checkpoint")
    counts = frame.groupby("treatment").training_seed.agg(lambda s: set(s))
    methods = {"full_wd", "full_wd_lower", *RETENTION_RECIPES}
    if set(counts.index) != methods or any(s != set(SEEDS) for s in counts):
        return pd.DataFrame()
    copy = frame.copy()
    copy["info_run_name"] = [f"exp3_{m}__s{s}" for m, s in zip(copy.treatment, copy.training_seed)]
    return paired_prior_effects(copy, metric, pairs=retention_pairs(baseline))
