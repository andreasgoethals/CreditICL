"""Read-only diagnostic instrumentation of the actual accepted synthetic stream.

Unlike the binary illustrative draws, this calls production ``plan_batch`` and
``sample_slot`` without overriding class counts, filtering or target encoding.
The observer is local to these CPU diagnostics; training code is not modified.
"""
from __future__ import annotations

import copy

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

from src.prior.generator import TaskGenerator
from src.prior.rng import PriorRNG, one_thread
from src.prior.stream import plan_batch
from src.visualize import style


class _ObservedGenerator(TaskGenerator):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.observations = []
        original_accept = self.filter.accept

        def observe_accept(X, y, *, is_classif):
            before = len(self.filter.stats.pseudo_r2)
            accepted = original_accept(X, y, is_classif=is_classif)
            row = self.observations[-1]
            row["statistically_judged"] = True
            if len(self.filter.stats.pseudo_r2) > before:
                row["difficulty"] = self.filter.stats.pseudo_r2[-1]
            return accepted

        self.filter.accept = observe_accept

    def _candidate(self, plan, rng, seed):
        task = super()._candidate(plan, rng, seed)
        self.observations.append({"task": task, "source": "credit" if plan.use_credit else "generic",
                                  "slot": plan.slot, "accepted": False, "valid": False,
                                  "statistically_judged": False, "difficulty": np.nan})
        return task

    def _valid(self, task, plan):
        valid = super()._valid(task, plan)
        self.observations[-1]["valid"] = valid
        return valid


class _Illustrations(dict):
    """A fresh single-stream draw can also supply its exact deterministic prefixes."""

    def __init__(self, task, seed, prior):
        super().__init__()
        self.task = task
        self.seed = seed
        self.prior = copy.deepcopy(prior)


def illustrative_variants(config_path, *, n=500, seed=0):
    """Fresh unfiltered binary/raw-loss illustrations, never stale cached pools."""
    from src.utils.config import expand_with_seeds, load
    from src.visualize.draw import default_workers, draw

    config = expand_with_seeds(load(config_path))[0]
    loaded = (_Illustrations(config["task"], seed, config["prior"])
              if default_workers() == 1 else {})
    for name, mixture in (("original", 0.), ("credit", 1.)):
        prior = copy.deepcopy(config["prior"])
        prior["credit_fraction"] = mixture
        prior["filter"]["mode"] = "off"
        loaded[name], _ = draw(config["task"], prior, n, seed, credit_reading=True)
    return loaded, "fresh live unfiltered diagnostic; binary PD / raw credit LGD"


def _minority_shares(tasks):
    minority = []
    for task in tasks:
        _, counts = np.unique(np.asarray(task.y), return_counts=True)
        if len(counts) != 2:
            raise ValueError("Binary exposure requires exactly two classes per table")
        minority.append(counts.min() / counts.sum())
    if not minority:
        raise ValueError("Binary exposure requires sampled tables")
    return minority


def binary_exposure_table(variants, real=None):
    """One vote per table, never pooled rows or label orientation."""
    rows = []
    groups = dict(variants, **({"benchmark": list(real.values())} if real else {}))
    for source, tasks in groups.items():
        minority = _minority_shares(tasks)
        q = np.quantile(minority, [.1, .5, .9])
        rows.append({"Generator": {"original": "Generic (binary diagnostic)",
                                   "benchmark": "PD benchmark"}.get(source, "Credit"),
                     "Tables": len(minority), "Minority share P10": q[0],
                     "Minority share median": q[1], "Minority share P90": q[2],
                     "Share of tables below 10% minority": np.mean(np.array(minority) < .1)})
    return pd.DataFrame(rows).round(3)


@one_thread()
def accepted_stream(config, *, n=48, seed=1729, mixtures=None):
    """Candidate and accepted task observations for a small matched slot audit."""
    from src.prior.filters import predictability

    prior = config.get("prior", config)
    if mixtures is None:
        configured = prior.get("credit_fraction", (0., .25, .5, 1.))
        mixtures = sorted(configured) if isinstance(configured, (list, tuple)) else [float(configured)]
    rows = []
    for mixture in mixtures:
        cfg = copy.deepcopy(prior)
        cfg["credit_fraction"] = mixture
        generator = _ObservedGenerator(cfg, "pd", PriorRNG(seed))
        plans = plan_batch(seed, 0, cfg, n, regression=False, credit_fraction=mixture)
        for plan in plans.slots:
            accepted = generator.sample_slot(plan)
            next(r for r in reversed(generator.observations) if r["task"] is accepted)["accepted"] = True
        for event in generator.observations:
            task = event.pop("task")
            row = {**event, "mixture": mixture, "seed": seed, "n_accepted_requested": n,
                   "classes": np.nan, "minority_share": np.nan,
                   "features": np.nan, "low_cardinality_share": np.nan}
            if task is not None:
                X, y = task.X.numpy(), task.y.numpy()
                _, counts = np.unique(y, return_counts=True)
                width = int(task.meta.get("d", X.shape[1]))
                row.update(classes=len(counts), minority_share=float(counts.min()/counts.sum()),
                           features=width, low_cardinality_share=float(np.mean([
                               np.unique(X[:, j]).size <= 20 for j in range(width)])) if width else np.nan)
                if row["valid"] and not np.isfinite(row["difficulty"]):
                    # Same OOB surrogate; the small bootstrap count here does
                    # not alter its pseudo-R² or any production acceptance decision.
                    row["difficulty"] = predictability(task.X, task.y, is_classif=True, n_boot=20)[1]
            rows.append(row)
    return pd.DataFrame(rows)


def _ecdf(ax, values, *, label, color, linestyle="-", marker=None):
    values = np.sort(np.asarray(values, dtype=float))
    values = values[np.isfinite(values)]
    if len(values):
        ax.step(values, np.arange(1, len(values)+1)/len(values), where="post",
                color=color, linestyle=linestyle, label=label, marker=marker,
                markevery=max(1, len(values)//6), markersize=style.FRONTIER_MARKER)


def imbalance_vs_benchmark(variants, real):
    """Minority shares of both generators beside the benchmark tables, one vote per table."""
    style.apply()
    fig, ax = plt.subplots(figsize=style.figsize(style.WIDTH_FULL, .5))
    groups = [(style.variant_label(name), tasks, style.variant_colour(name), style.SOURCE_LINES[i], style.SOURCE_MARKERS[i])
              for i, (name, tasks) in enumerate(variants.items())]
    if real:
        groups.append(("PD benchmark", list(real.values()), style.REAL, "-.", "^"))
    for name, tasks, color, line, marker in groups:
        shares = _minority_shares(tasks)
        _ecdf(ax, shares, color=color, linestyle=line, marker=marker,
              label=f"{name}: {len(shares)} tables, median {np.median(shares):.1%}")
    ax.set(xlabel="Minority-class share per binary table", ylabel="Cumulative share of tables", xlim=(0, .5))
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    style.legend_below(fig, ncol=2)
    return fig


def class_exposure(frame):
    style.apply()
    accepted = frame[frame.accepted]
    fig, axes = plt.subplots(1, 2, figsize=style.figsize(style.WIDTH_FULL, .55))
    handles = []
    mixtures = sorted(accepted.mixture.unique())
    for index, (mixture, rows) in enumerate(accepted.groupby("mixture", sort=True)):
        color = style.credit_fraction_colour(mixture)
        counts = rows.classes.value_counts(normalize=True).reindex(range(2, 11), fill_value=0)
        name = style.prior_mix_label(mixture)
        marker = style.credit_fraction_marker(mixture)
        line = style.credit_fraction_line(mixture)
        # Discrete class counts are categories, not a continuous response curve.
        offset = (index - (len(mixtures)-1)/2) * .22
        axes[0].scatter(counts.index + offset, counts, marker=marker, color=color,
                        s=style.EFFECT_POINT)
        binary = rows[rows.classes.eq(2)]
        _ecdf(axes[1], binary.minority_share, label="_nolegend_", color=color,
              linestyle=line, marker=marker)
        handles.append(Line2D([], [], color=color, marker=marker, linestyle=line,
                              label=f"{name}: {len(rows)} tasks, binary n={len(binary)}"))
    axes[0].set(xlabel="Observed classes per accepted table", ylabel="Share of accepted tables",
                xticks=list(range(2, 11)), title="How many classes are delivered?")
    axes[1].set(xlabel="Minority share, binary tables only", ylabel="Cumulative share of tables",
                xlim=(0, .5), title="How imbalanced are binary tables?")
    for ax in axes:
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    axes[1].xaxis.set_major_formatter(PercentFormatter(1))
    style.legend_below(fig, handles, ncol=2)
    return fig


def acceptance_and_difficulty(frame):
    style.apply()
    fig, axes = plt.subplots(1, 2, figsize=style.figsize(style.WIDTH_FULL, .58))
    mixtures = sorted(frame.mixture.unique())
    for j, (source, offset, color) in enumerate((("generic", -.16, style.ORIGINAL), ("credit", .16, style.CREDIT))):
        for i, mixture in enumerate(mixtures):
            rows = frame[frame.source.eq(source) & frame.mixture.eq(mixture)]
            if len(rows):
                rate = rows.accepted.sum()/len(rows)
                axes[0].bar(i+offset, rate, .28, color=color)
                axes[0].text(i+offset, rate+.025, f"{int(rows.accepted.sum())}/{len(rows)}",
                             ha="center", fontsize=style.PANEL_TEXT)
        valid = frame[frame.source.eq(source) & frame.valid]
        _ecdf(axes[1], valid.difficulty, label=f"{source}: candidates n={len(valid)}", color=color, linestyle="--")
        _ecdf(axes[1], valid[valid.accepted].difficulty,
              label=f"{source}: accepted n={int(valid.accepted.sum())}", color=color,
              marker=style.SOURCE_MARKERS[j])
    axes[0].set(xticks=range(len(mixtures)), xticklabels=[f"{m:.0%}" for m in mixtures],
                xlabel="Configured credit mixture", ylabel="Accepted / all candidates", ylim=(0, 1.12),
                title="Which proposed tables are kept?")
    axes[0].set_yticks([0, .25, .5, .75, 1])
    axes[1].set(xlabel="ExtraTrees OOB pseudo-R²", ylabel="Cumulative share of valid tasks",
                title="Difficulty before and after filtering")
    axes[0].yaxis.set_major_formatter(PercentFormatter(1))
    axes[1].yaxis.set_major_formatter(PercentFormatter(1))
    style.legend_below(fig, ncol=2)
    return fig


def feature_exposure(frame):
    style.apply()
    fig, axes = plt.subplots(1, 2, figsize=style.figsize(style.WIDTH_FULL, .5))
    for mixture, rows in frame[frame.accepted].groupby("mixture"):
        color = style.credit_fraction_colour(mixture)
        label = f"{style.prior_mix_label(mixture)}, n={len(rows)}"
        encoding = dict(linestyle=style.credit_fraction_line(mixture),
                        marker=style.credit_fraction_marker(mixture))
        _ecdf(axes[0], rows.features, label=label, color=color, **encoding)
        _ecdf(axes[1], rows.low_cardinality_share, label=label, color=color, **encoding)
    axes[0].set(xlabel="Non-padding features per table", ylabel="Cumulative share of accepted tables")
    axes[1].set(xlabel="Share of features with ≤20 distinct values", ylabel="Cumulative share of accepted tables")
    for ax in axes:
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    axes[1].xaxis.set_major_formatter(PercentFormatter(1))
    style.legend_below(fig, ncol=2)
    return fig


def feature_exposure_table(frame):
    """Median and middle 80% of table width and low-cardinality share per mixture."""
    rows = []
    for mixture, part in frame[frame.accepted].groupby("mixture"):
        row = {"Mixture": style.prior_mix_label(mixture), "Tables": len(part)}
        for column, name in (("features", "Features"), ("low_cardinality_share", "Low-cardinality share")):
            low, middle, high = part[column].quantile([.1, .5, .9])
            row.update({f"{name} P10": low, f"{name} median": middle, f"{name} P90": high})
        rows.append(row)
    return pd.DataFrame(rows).round(3)


def summary(frame):
    accepted = frame[frame.accepted]
    return ("ACCEPTED PRODUCTION-STREAM AUDIT\n"
            f"Seed {int(frame.seed.iloc[0])}; {int(frame.n_accepted_requested.iloc[0])} accepted slots per mixture; "
            "same slot shapes and native 2–10-class control route.\n"
            + accepted.groupby('mixture').agg(tables=('accepted', 'size'), binary=('classes', lambda x: int(x.eq(2).sum()))).to_string()
            + "\nCandidates include invalid attempts; credit bypasses only the statistical filter, not validity. "
            "Difficulty is an OOB pseudo-R² diagnostic, not transfer accuracy. "
            "Low-cardinality share is a feature-type proxy, not a categorical schema. "
            "These are new diagnostic draws, not retained production training samples.")
