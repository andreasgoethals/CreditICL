"""Visualise the credit-specific MECHANISMS the adjusted prior adds.

`prior_plots` and `pool_plots` show generic prior properties — target shapes, table
sizes, correlation spectra. This module shows the parts that make the prior
*credit-shaped*, the ones the Exp1 redesign is actually about:

* boundary atoms and their INTENSITY (LGD: mild vs aggressive);
* controlled imbalance (PD: the base rate held in credit's measured regime);
* correlated defaults (PD: the Vasicek systematic factor, mild vs aggressive `rho`);
* reject inference (PD: the approved book in context, the rejected region in the query);
* distribution shift (both: each task's context mean against its query mean, per kind);
* covariate-dependent missingness (both: no realised outcome enters the mask);
* predictability (both: synthetic tasks and real datasets scored by the filter's own
  `predictability`, with what `tabicl` / `banded` / `off` keep).

Every figure GENERATES LIVE from the current config through `TaskGenerator` — the exact
code path training uses — so it can never show a stale prior the way a pre-generated
pool can. Rows are capped (`n_rows`) purely so a notebook runs in seconds; the
mechanisms are shape-invariant. The notebooks call these and hold no logic of their own.
"""

from __future__ import annotations

import copy
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.prior.filters import predictability
from src.prior.rng import PriorRNG
from src.visualize.draw import draw, parallel_map
from src.prior.targets.pd import apply_informative_missingness
from src.utils.config import expand_with_seeds, load
from src.utils.target_stats import target_stats
from src.visualize import literature, style

# Real base rates measured in data/raw/pd (see docs/PRIORS.md / config comments): the
# regime our controlled imbalance targets, drawn as a reference band.
REAL_PD_BAND = (0.067, 0.221)


# ---------------------------------------------------------------------------
# Live generation with config overrides
# ---------------------------------------------------------------------------


def _prior(config_path: str, *, n_rows: int = 400, grid_index: int = 0) -> tuple[str, dict]:
    """The resolved prior config for one arm, with rows capped for fast interactive draws."""
    cfg = expand_with_seeds(load(config_path))[grid_index]
    prior = copy.deepcopy(cfg["prior"])
    prior["n_rows_range"] = [n_rows, n_rows]
    return cfg["task"], prior


def _set(prior: dict, dotted: str, value: Any) -> None:
    d = prior
    keys = dotted.split(".")
    for k in keys[:-1]:
        d = d.setdefault(k, {})
    d[keys[-1]] = value


def _generate(task: str, prior: dict, n: int, seed: int, overrides: dict | None = None) -> list[Any]:
    """`n` tasks generated exactly as training would, after applying dotted-path overrides —
    in parallel worker processes for a large draw (src/visualize/draw.py)."""
    p = copy.deepcopy(prior)
    for dotted, value in (overrides or {}).items():
        _set(p, dotted, value)
    return draw(task, p, n, seed)[0]


def _base_rate(t: Any) -> float:
    return float(t.y.float().mean())


# ---------------------------------------------------------------------------
# LGD — boundary atoms at two intensities
# ---------------------------------------------------------------------------


def zoib_response(config_path: str, seed: int = 0):
    """Controlled response of the active ZOIB equations, not a fitted credit model.

    All three component drivers are set to the same displayed value. Actual
    generated tasks allow different drivers, noise and unobserved macro factors.
    Parameters are sampled by the production parameter sampler without mutation.
    """
    from src.prior.targets.lgd import sample_zoib_params

    cfg = expand_with_seeds(load(config_path))[0]["prior"]["credit"]["target"]
    params = sample_zoib_params(PriorRNG(seed), cfg.get("zoib", {}))
    driver = np.linspace(-3, 3, 201)
    style.apply()
    fig, axes = plt.subplots(1, 3, figsize=style.figsize(style.WIDTH_FULL, .47), sharey=True)
    for macro, (color, linestyle) in zip((-1., 0., 1.), style.LEVEL_STYLES):
        eta0 = params["a0"]+params["a_s"]*driver+params["a_m"]*macro
        eta1 = params["b0"]-params["b_s"]*driver+params["b_m"]*macro
        logits = np.column_stack([np.zeros_like(driver), eta0, eta1])
        probs = np.exp(logits-logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        mu = 1/(1+np.exp(-(params["g0"]-params["g_s"]*driver+params["g_m"]*macro)))
        for ax, values in zip(axes, (probs[:, 1], probs[:, 2], mu)):
            ax.plot(driver, values, color=color, linestyle=linestyle, label=f"macro {macro:+g}")
    for ax, title in zip(axes, ("P(loss = 0)", "P(loss = 1)", "Interior loss mean")):
        ax.set(xlabel="Shared recovery driver", title=title, ylim=(0, 1))
        ax.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(1))
    axes[0].set_ylabel("Probability / mean loss fraction")
    fig.suptitle("Recovery driver and loss components")
    style.legend_below(fig, ncol=3)
    return fig


def boundary_atoms(config_path: str, n: int = 100, seed: int = 0, real: dict | None = None):
    """LGD: the target pooled over `n` tasks of the original prior and of our prior as configured,
    beside the real LGD datasets pooled with equal weight per dataset.

    Each panel's annotation is the mean boundary mass — for our prior and the real data the share
    of rows at 0 or 1 (within `metrics.BOUNDARY_TOL`), for the original prior (standard-scaled,
    not on [0, 1]) the share tied at its own minimum or maximum, which the ±4 SD outlier clamp
    produces. The prior's setting comes from the literature (docs/PRIORS.md, 5.2); the real
    datasets are shown for comparison only.
    """
    from src.eval.metrics import BOUNDARY_TOL

    task, prior = _prior(config_path)
    if task != "lgd":
        raise ValueError("boundary_atoms is an LGD figure")
    panels: list[tuple[str, str, np.ndarray, np.ndarray, float, bool]] = []
    for label, color, ov in (("original prior", style.ORIGINAL, {"credit_fraction": 0.0}),
                             ("credit prior", style.CREDIT, {"credit_fraction": 1.0, "filter.mode": "off"})):
        tasks = _generate(task, prior, n, seed, ov)
        pooled = np.concatenate([t.y.numpy() for t in tasks]).astype(float)
        weights = np.full(pooled.size, 1.0 / pooled.size)
        stats = [target_stats(t.y) for t in tasks]
        bm = float(np.mean([s_["frac_at_min"] + s_["frac_at_max"] for s_ in stats]))
        bounded = pooled.min() >= -1e-6 and pooled.max() <= 1 + 1e-6
        panels.append((label, color, pooled, weights, bm, bounded))
    if real:
        ys = [np.asarray(d.y, dtype=float).ravel() for d in real.values()]
        ys = [y[np.isfinite(y)] for y in ys]
        pooled = np.concatenate(ys)
        # Equal weight per dataset so large sources do not dominate the panel.
        weights = np.concatenate([np.full(y.size, 1.0 / (y.size * len(ys))) for y in ys])
        bm = float(np.mean([np.mean((y <= BOUNDARY_TOL) | (y >= 1 - BOUNDARY_TOL)) for y in ys]))
        panels.append((f"real LGD datasets ({len(ys)})", style.REAL, pooled, weights, bm, True))

    style.apply()
    fig, axes = plt.subplots(1, len(panels), figsize=style.figsize(style.WIDTH_FULL, 0.36))
    for ax, (label, color, pooled, weights, bm, bounded) in zip(np.atleast_1d(axes), panels):
        bins = np.linspace(0, 1, 41) if bounded else np.linspace(pooled.min(), pooled.max(), 41)
        ax.hist(pooled, bins=bins, weights=weights, color=color, linewidth=0)
        ax.set_xlabel("LGD target" if bounded else "target, standardised scale")
        ax.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(1.0, decimals=0))
        ax.set_title(label, loc="left", fontsize=9)
        # The number where the panel is empty: between the two spikes of a bounded target, in the
        # corner beside the bell of the standardised one.
        where = "at 0 or 1" if bounded else "at its\nmin or max"
        ax.annotate(f"{bm:.0%} of rows\n{where}", (0.5, 0.95) if bounded else (0.03, 0.95),
                    xycoords="axes fraction", ha="center" if bounded else "left", va="top",
                    fontsize=7, color=style.INK)
    np.atleast_1d(axes)[0].set_ylabel("share of rows")
    return fig


# ---------------------------------------------------------------------------
# PD — controlled imbalance
# ---------------------------------------------------------------------------


def imbalance_control(config_path: str, n: int = 200, seed: int = 0):
    """PD: our prior holds the base rate in credit's measured 7-22% regime; the original does not."""
    task, prior = _prior(config_path)
    if task != "pd":
        raise ValueError("imbalance_control is a PD figure")
    orig = _generate(task, prior, n, seed, {"credit_fraction": 0.0})
    ours = _generate(task, prior, n, seed, {"credit_fraction": 1.0, "filter.mode": "off"})
    br_orig = np.array([_base_rate(t) for t in orig])
    br_ours = np.array([_base_rate(t) for t in ours])

    style.apply()
    fig, ax = plt.subplots(figsize=style.figsize(style.WIDTH_FULL, 0.44))
    bins = np.linspace(0, 1, 41)
    ax.hist(br_orig, bins=bins, color=style.ORIGINAL, alpha=0.75, label="original TabICL prior")
    ax.hist(br_ours, bins=bins, color=style.CREDIT, alpha=0.8, label="our prior")
    ax.axvspan(*REAL_PD_BAND, color=style.REAL, alpha=0.15, zorder=0)
    ax.annotate("real credit\n7–22%", (np.mean(REAL_PD_BAND), ax.get_ylim()[1] * 0.9),
                color=style.REAL, fontsize=8, ha="center", weight="semibold")
    ax.set_xlabel("positive-label rate per task")
    ax.set_ylabel("number of tasks")
    style.legend_below(ax, ncol=2)
    return fig


# ---------------------------------------------------------------------------
# PD — correlated defaults (the Vasicek systematic factor)
# ---------------------------------------------------------------------------


def correlated_defaults(config_path: str, n: int = 200, seed: int = 0):
    """PD: with the target rate fixed, the Vasicek factor spreads the realised rate — a bad year
    moves the whole book. Independent defaults (ρ = 0) against the configured ρ range, and the
    spread at fixed values of ρ.

    Label noise and underwriting selection are switched off here, so the factor is the only thing
    moving the realised rate away from the target; in the prior they lower it further."""
    task, prior = _prior(config_path)
    if task != "pd":
        raise ValueError("correlated_defaults is a PD figure")
    rho_lo, rho_hi = (float(v) for v in
                      ((prior.get("credit", {}).get("target", {}).get("mechanism", {}) or {})
                       .get("rho_range", [0.03, 0.24])))
    # Fix the TARGET rate so the only thing dispersing the REALISED rate is the correlation.
    fixed = {
        "credit_fraction": 1.0, "filter.mode": "off",
        "credit.target.base_rate_range": [0.15, 0.15],
        "credit.target.mechanism.base_rate_range": [0.15, 0.15],
        "credit.target.mechanism.woe_prob": 0.0,
        "credit.target.flip_pos_to_neg_range": [0.0, 0.0],
        "credit.target.flip_neg_to_pos": 0.0,
        "credit.target.flip_neg_to_pos_range": [0.0, 0.0],
        "credit.target.selection.selection_drop": 0.0,
        "credit.target.selection.selection_drop_range": [0.0, 0.0],
        "credit.target.rules.n_rules_range": [0, 0],
        "credit.shift.shift_prob": 0.0,
    }
    indep = _generate(task, prior, n, seed, {**fixed, "credit.target.mechanism.rho_range": [0.0, 0.0]})
    configured = _generate(task, prior, n, seed, {**fixed, "credit.target.mechanism.rho_range": [rho_lo, rho_hi]})
    r_indep = np.array([_base_rate(t) for t in indep])
    r_conf = np.array([_base_rate(t) for t in configured])

    style.apply()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=style.figsize(style.WIDTH_FULL, 0.42))
    bins = np.linspace(0, 0.4, 33)
    ax1.hist(r_indep, bins=bins, color=style.MUTED, alpha=0.7,
             label=f"independent defaults, ρ = 0 (SD {r_indep.std(ddof=1):.3f})")
    ax1.hist(r_conf, bins=bins, color=style.CREDIT, alpha=0.7,
             label=f"configured, ρ in [{rho_lo:g}, {rho_hi:g}] (SD {r_conf.std(ddof=1):.3f})")
    ax1.axvline(0.15, color=style.INK, ls="--", lw=1.1, label="target rate 15%")
    ax1.set_xlabel("realised default rate per task")
    ax1.set_ylabel("number of tasks")
    ax1.xaxis.set_major_formatter(mpl.ticker.PercentFormatter(1.0, decimals=0))
    ax1.set_title("Realised rate at a fixed 15% target", loc="left", fontsize=9)

    rhos = [0.0, 0.03, 0.08, 0.15, 0.24]
    sds = []
    for r in rhos:
        ts = _generate(task, prior, max(30, n // 3), seed,
                       {**fixed, "credit.target.mechanism.rho_range": [r, r]})
        sds.append(float(np.std([_base_rate(t) for t in ts], ddof=1)))
    ax2.plot(rhos, sds, "o-", color=style.CREDIT, label="our prior at a fixed ρ")
    # The Basel IRB corporate asset-correlation cap sits on this exact axis and bounds the
    # configured range. External domain knowledge, so it draws amber and marked.
    literature.line(ax2, "basel_corp", label="Basel IRB corporate cap 0.24", inline=False)
    ax2.set_xlabel("asset correlation ρ")
    ax2.set_ylabel("SD of the realised default rate")
    ax2.set_ylim(0, max(sds)*1.15)
    ax2.set_title("Spread of the realised rate against ρ", loc="left", fontsize=9)
    style.legend_below(fig, ncol=2)
    return fig


# ---------------------------------------------------------------------------
# PD — reject inference (the selection shift)
# ---------------------------------------------------------------------------


def reject_inference(config_path: str, n: int = 120, seed: int = 0):
    """PD: the context is the approved (low-risk) book; the query reaches into the applicants the
    screen turned away, so the query is systematically the riskier book."""
    task, prior = _prior(config_path)
    if task != "pd":
        raise ValueError("reject_inference is a PD figure")
    tasks = _generate(task, prior, n, seed, {
        "credit_fraction": 1.0, "filter.mode": "off",
        "credit.shift.shift_prob": 1.0,
        "credit.shift.kind_weights": {"selection": 1.0},
    })
    sel = [t for t in tasks if t.meta.get("shift") == "selection"]
    if not sel:
        raise RuntimeError("no selection-shift tasks were produced")
    ctx = np.array([t.meta["context_risk_mean"] for t in sel])
    qry = np.array([t.meta["query_risk_mean"] for t in sel])

    style.apply()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=style.figsize(style.WIDTH_FULL, 0.44))
    ax1.scatter(ctx, qry, s=28, alpha=0.5, color=style.CREDIT, edgecolor="white", lw=0.4, zorder=3,
                label="one task")
    lim = float(max(ctx.max(), qry.max())) * 1.1 + 1e-3
    ax1.plot([0, lim], [0, lim], color=style.MUTED, ls="--", lw=1.0, zorder=1,
             label="no difference (y = x)")
    ax1.set_xlim(0, lim)
    ax1.set_ylim(0, lim)
    ax1.set_xlabel("context (approved book) default rate")
    ax1.set_ylabel("query (through-the-door) default rate")
    ax1.set_title("Default rate, context vs query", loc="left", fontsize=9)

    gap = qry - ctx
    ax2.hist(gap, bins=20, color=style.CREDIT)
    ax2.axvline(0, color=style.INK, lw=1.0)
    ax2.axvline(float(gap.mean()), color=style.INK, ls="--", lw=1.2, label="mean difference")
    ax2.set_xlabel("query minus context default rate")
    ax2.set_ylabel("number of tasks")
    ax2.set_title("Query minus context", loc="left", fontsize=9)
    style.legend_below(fig, ncol=3)
    return fig


# ---------------------------------------------------------------------------
# Both — distribution shift, context vs query per kind
# ---------------------------------------------------------------------------


#: How each shift kind reads as a panel heading.
_SHIFT_TITLE = {"cohort": "Different borrower cohorts", "covariate": "Shifted feature values",
                "prior_prob": "Changed label prevalence", "selection": "Selected applicants"}


def _split_means(task_obj: Any, kind: str, cut: int, feature: int | None = None) -> tuple[float, float]:
    """(context mean, query mean) of what a shift kind moves: one feature, in SD units, for a
    covariate shift; the target (default rate, or mean LGD) for every other kind."""
    if kind == "covariate":
        col = np.asarray(task_obj.X, dtype=float)[:, feature]
        sd = float(col.std()) or 1.0
        z = (col - col.mean()) / sd
        return float(z[:cut].mean()), float(z[cut:].mean())
    y = np.asarray(task_obj.y, dtype=float).ravel()
    return float(y[:cut].mean()), float(y[cut:].mean())


def shift_kinds(config_path: str, n: int = 40, seed: int = 0):
    """What each distribution shift does to ONE task: its context mean against its query mean.

    One panel per shift kind, one point per generated task with that shift switched on. A point on
    the diagonal is a task whose query looks like its context; the distance from the diagonal is
    the shift, and its side is the direction. The grey cloud is the yardstick: the same prior with
    the shift switched OFF, split at the same point, so its spread around the diagonal is what
    sampling alone produces.

    Replaces a figure that POOLED every task's context rows against every task's query rows. Shifts
    whose direction varies from task to task (a prior-probability shift goes either way) cancel in
    such a pool, so the histograms coincided and showed nothing; per task, nothing cancels.
    `selection` (reject inference) is PD-only.
    """
    task, prior = _prior(config_path)
    kinds = ["cohort", "covariate", "prior_prob"] + (["selection"] if task == "pd" else [])
    quantity = "default rate" if task == "pd" else "mean LGD"
    frac = float(np.mean(prior.get("train_frac_range", [0.3, 0.9])))
    base = _generate(task, prior, n, seed + 1, {
        "credit_fraction": 1.0, "filter.mode": "off", "credit.shift.shift_prob": 0.0})
    pick = np.random.default_rng(seed)

    style.apply()
    ncols = 2 if len(kinds) == 4 else len(kinds)
    nrows = int(np.ceil(len(kinds) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=style.grid_figsize(ncols, nrows, panel_ratio=0.82
                                                                      if ncols == 2 else 1.0),
                             squeeze=False)
    for i, (ax, kind) in enumerate(zip(axes.ravel(), kinds)):
        tasks = _generate(task, prior, n, seed, {
            "credit_fraction": 1.0, "filter.mode": "off",
            "credit.shift.shift_prob": 1.0,
            "credit.shift.kind_weights": {kind: 1.0},
        })
        shifted = [_split_means(t, kind, int(t.meta["shift_cut"]), t.meta.get("shift_feature"))
                   for t in tasks if t.meta.get("shift") == kind]
        reference = []
        for t in base:
            cut = max(8, min(t.n_rows - 8, int(round(t.n_rows * frac))))
            feature = None
            if kind == "covariate":
                X = np.asarray(t.X, dtype=float)
                varying = np.flatnonzero(X.std(axis=0) > 1e-12)
                if not varying.size:
                    continue
                feature = int(pick.choice(varying))
            reference.append(_split_means(t, kind, cut, feature))
        for j, (pts, colour, label) in enumerate(((reference, style.ORIGINAL, "Shift off"),
                                                (shifted, style.CREDIT, "Shift on"))):
            if pts:
                xs, ys = zip(*pts)
                ax.scatter(xs, ys, s=style.SEED_POINT, marker=style.SOURCE_MARKERS[j],
                           facecolors="none" if j == 0 else colour, edgecolors=colour,
                           alpha=.7, linewidths=.7, zorder=4-j,
                           label=label if i == 0 else None)
        every = [v for pt in reference + shifted for v in pt]
        lo, hi = (min(every), max(every)) if every else (0.0, 1.0)
        pad = 0.05 * (hi - lo or 1.0)
        lo, hi = lo - pad, hi + pad
        ax.plot([lo, hi], [lo, hi], color=style.INK, lw=0.8, ls="--", zorder=1,
                label="Equal labeled / prediction rows" if i == 0 else None)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        if kind == "covariate":
            ax.set_xlabel("Feature mean: labeled rows (SD)")
            ax.set_ylabel("Feature mean: prediction rows (SD)")
        else:
            ax.set_xlabel(f"{quantity.capitalize()}: labeled rows")
            ax.set_ylabel(f"{quantity.capitalize()}: prediction rows")
        style.title(ax, _SHIFT_TITLE[kind])
    style.legend_below(fig, ncol=3)
    return fig


# ---------------------------------------------------------------------------
# Both — covariate-dependent missingness (no outcomes are used)
# ---------------------------------------------------------------------------


def missingness_by_feature_group(n_rows: int = 4000, seed: int = 0) -> pd.DataFrame:
    """Controlled feature-only probe: six equal-size row groups, no target input.

    One standard-normal covariate is repeated across six columns. Observed mask
    rates are grouped by this known feature, not by the internal latent propensity
    or by an outcome. Reusing the seed pairs the stochastic ingredients.
    """
    generator = torch.Generator().manual_seed(seed)
    # Shared feature variation makes the dependence interpretable in this controlled probe.
    score = torch.randn(n_rows, generator=generator)
    X = score[:, None].expand(-1, 6).clone()
    groups = np.array_split(np.argsort(score.numpy()), 6)
    rows = []
    for beta in (0., 1.):
        Xn, meta = apply_informative_missingness(
            PriorRNG(seed), X.clone(),
            {"missing_col_fraction": 1.0, "missing_rate_range": [0.20, 0.20],
             "missing_risk_coupling": beta, "missing_indicators": True}, max_features=100)
        n_ind = int(meta["missing_indicators"])
        if not n_ind:
            continue
        missing = Xn[:, 6:6 + n_ind].numpy().mean(axis=1)
        rows.extend(dict(coupling=beta, group=i+1, n_rows=len(g),
                         missing_share=float(missing[g].mean())) for i, g in enumerate(groups))
    return pd.DataFrame(rows)


def informative_missingness(task: str, n_rows: int = 4000, seed: int = 0):
    """Explain feature-dependent gaps without interpreting the feature as risk."""
    frame = missingness_by_feature_group(n_rows, seed)
    style.apply()
    fig, ax = plt.subplots(figsize=style.figsize(style.WIDTH_FULL, .48))
    for i, (beta, label, color) in enumerate(((0., "Same probability for every row", style.ORIGINAL),
                                            (1., "Probability depends on features", style.CREDIT))):
        rows = frame[frame.coupling.eq(beta)]
        ax.plot(rows.group, rows.missing_share, color=color, label=label,
                marker=style.SOURCE_MARKERS[i], linestyle=style.SOURCE_LINES[i],
                markersize=style.FRONTIER_MARKER)
    ax.axhline(.2, color=style.MUTED, linestyle=":", label="20% target rate")
    ax.set(xlabel="Rows grouped by the shared synthetic feature (six equally sized groups)",
           ylabel="Missing feature entries", xticks=range(1, 7),
           xticklabels=["Lowest", "2", "3", "4", "5", "Highest"],
           title="Missing information can depend on feature values")
    ax.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_ylim(bottom=0)
    style.legend_below(ax, ncol=1)
    return fig


# ---------------------------------------------------------------------------
# Both — what the predictability filter keeps
# ---------------------------------------------------------------------------


def filter_modes(config_path: str, n: int = 120, seed: int = 0):
    """Distribution of ExtraTrees pseudo-R² over generated tasks, with each mode's keep-region.

    `off` keeps everything; `tabicl` keeps the predictable tail; `banded` keeps only the shaded
    low-signal band — the regime real credit data occupies.
    """
    task, prior = _prior(config_path, n_rows=512)
    is_classif = task == "pd"
    tasks = _generate(task, prior, n, seed, {"credit_fraction": 1.0, "filter.mode": "off"})
    r2 = []
    for t in tasks:
        if t.X.shape[1] < 1:
            continue
        _, s = predictability(t.X, t.y, is_classif=is_classif)
        r2.append(float(s))
    r2 = np.clip(np.array(r2), -0.05, 1.0)
    lo, hi = (float(v) for v in prior["filter"]["quantile_band"])

    style.apply()
    fig, ax = plt.subplots(figsize=style.figsize(style.WIDTH_FULL, 0.40))
    ax.hist(r2, bins=30, color=style.CREDIT, label="generated tasks")
    ax.axvspan(lo, hi, color=style.CREDIT_MILD, alpha=0.30, zorder=0,
               label=f"band kept by 'banded' [{lo:g}, {hi:g}]")
    ax.set_xlabel("ExtraTrees out-of-bag pseudo-R²")
    ax.set_ylabel("number of tasks")
    style.legend_below(ax, ncol=2)
    return fig


# ---------------------------------------------------------------------------
# Both — how predictable the tasks are, on the filter's own yardstick, against the real data
# ---------------------------------------------------------------------------


def predictability_scores(config_path: str, real: dict[str, Any] | None = None, n: int = 120,
                          seed: int = 0, real_repeats: int = 3, *, illustrations=None) -> pd.DataFrame:
    """Every task's and every real dataset's predictability, measured by the filter itself.

    `src.prior.filters.predictability` is what the predictability filter runs during training: a
    25-tree ExtraTrees with out-of-bag predictions, returning a bootstrap p-value (the `tabicl`
    mode keeps a task at p < 0.05) and a pseudo-R² (the `banded` mode keeps it inside
    `filter.quantile_band`). Scoring synthetic tasks AND real datasets with it puts both on the one
    axis the filter acts on.

    Synthetic tasks are generated with the filter OFF — the population the filter chooses from —
    at the config's table size (1,024 rows). A real dataset is scored on `real_repeats` random
    1,024-row samples, averaged, so it is measured at the size the prior's tables have.

    Returns one row per task or dataset: `source` (`original prior` / `credit prior` / `real`),
    `name`, `pseudo_r2`, `pvalue`.
    """
    cfg = expand_with_seeds(load(config_path))[0]
    task = cfg["task"]
    n_rows = int(cfg["prior"].get("n_rows_range", [1024, 1024])[-1])
    from src.visualize.draw import default_workers
    from src.visualize.exposure import _Illustrations

    prior = copy.deepcopy(cfg["prior"])
    prior["n_rows_range"] = [n_rows, n_rows]
    reuse = (isinstance(illustrations, _Illustrations) and default_workers() == 1
             and illustrations.task == task and illustrations.seed == seed
             and illustrations.prior == prior)
    is_classif = task == "pd"
    # Every item is scored independently and deterministically, so they are collected first
    # and scored in parallel (`parallel_map`); the numbers are those of the sequential loop.
    items: list[tuple[str, str, Any, Any]] = []
    for label, cf in (("original prior", 0.0), ("credit prior", 1.0)):
        # These illustrations were just generated with the same unfiltered overrides.
        # Chunked streams depend on draw length and must always be regenerated.
        prefix = illustrations.get(label.split()[0], []) if reuse else []
        tasks = (prefix[:n] if len(prefix) >= n else
                 _generate(task, prior, n, seed, {"credit_fraction": cf, "filter.mode": "off"}))
        for k, t in enumerate(tasks):
            if t.X.shape[1] >= 1:
                items.append((label, f"task {k}", t.X, t.y))
    rng = np.random.default_rng(seed)
    for name, ds in (real or {}).items():
        from src.eval.feature_policy import prediction_features
        X, _, _ = prediction_features(task, name, np.asarray(ds.X, dtype=np.float32),
                                      getattr(ds, "cat_indices", []), getattr(ds, "feature_names", None))
        X = np.nan_to_num(X, nan=0.0,
                          posinf=0.0, neginf=0.0)
        y = np.asarray(ds.y, dtype=np.float32).ravel()
        for _ in range(real_repeats):
            idx = rng.choice(len(y), size=min(n_rows, len(y)), replace=False)
            yt = torch.as_tensor(y[idx])
            if is_classif:
                yt = (yt >= 0.5).float()
                if float(yt.std()) == 0.0:
                    continue
            items.append(("real", name.split(".", 1)[-1], torch.as_tensor(X[idx]), yt))
    scored = parallel_map(_score, [(X, y, is_classif) for _, _, X, y in items])

    rows: list[dict[str, Any]] = []
    real_scores: dict[str, list[tuple[float, float]]] = {}
    for (label, name, _, _), (p, s) in zip(items, scored):
        if label == "real":
            real_scores.setdefault(name, []).append((p, s))
        else:
            rows.append({"source": label, "name": name, "pseudo_r2": s, "pvalue": p})
    for name, ps in real_scores.items():
        rows.append({"source": "real", "name": name,
                     "pseudo_r2": float(np.mean([s for _, s in ps])),
                     "pvalue": float(np.mean([p for p, _ in ps]))})
    return pd.DataFrame(rows)


def _score(args: tuple) -> tuple[float, float]:
    """`predictability` for one (X, y, is_classif), as floats — the unit `parallel_map` farms out."""
    X, y, is_classif = args
    p, s = predictability(X, y, is_classif=is_classif)
    return float(p), float(s)


def _band(config_path: str) -> tuple[float, float]:
    cfg = expand_with_seeds(load(config_path))[0]
    lo, hi = cfg["prior"]["filter"]["quantile_band"]
    return float(lo), float(hi)


def plot_predictability(scores: pd.DataFrame, config_path: str):
    """The priors' tasks and the real datasets on the filter's own axis, with what each mode keeps.

    One row per population: the original prior's tasks, our prior's tasks, the real datasets. The
    shaded band is what `banded` keeps; a hollow point is a task the `tabicl` filter rejects
    (bootstrap p ≥ 0.05); the black tick is each row's median. `off` keeps every point.
    """
    lo, hi = _band(config_path)
    mode = expand_with_seeds(load(config_path))[0]["prior"]["filter"]["mode"]
    style.apply()
    order = [s for s in ("original prior", "credit prior", "real") if (scores["source"] == s).any()]
    fig, ax = plt.subplots(figsize=style.row_figsize(len(order), per_row=0.42, base=1.25))
    if mode == "banded":
        ax.axvspan(lo, hi, color=style.CREDIT_MILD, alpha=0.22, zorder=0,
                   label=f"configured band: [{lo:g}, {hi:g}]")
    jitter = np.random.default_rng(0)
    for i, source in enumerate(order):
        part = scores[scores["source"] == source]
        x = part["pseudo_r2"].to_numpy()
        yy = i + (jitter.random(len(x)) - 0.5) * 0.36
        if source == "real":
            ax.scatter(x, yy, marker="*", s=70, color=style.STAR, zorder=4,
                       edgecolors="white", linewidths=0.5, label="one real dataset")
        else:
            colour = style.variant_colour(source.split()[0])
            passed = part["pvalue"].to_numpy() < 0.05
            ax.scatter(x[passed], yy[passed], s=13, color=colour, alpha=0.75, linewidths=0,
                       zorder=3, label="task kept by 'tabicl' (p < 0.05)" if i == 0 else None)
            ax.scatter(x[~passed], yy[~passed], s=13, facecolors="none", edgecolors=colour,
                       linewidths=0.8, zorder=3,
                       label="task rejected by 'tabicl'" if i == 0 else None)
        ax.plot([np.median(x)] * 2, [i - 0.3, i + 0.3], color=style.INK, lw=1.8, zorder=5,
                label="median" if i == 0 else None)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(["real datasets" if s == "real" else s for s in order])
    ax.set_ylim(len(order) - 0.5, -0.5)
    finite_scores = scores.pseudo_r2[np.isfinite(scores.pseudo_r2)]
    ax.set_xlim(min(-.1, float(finite_scores.min())-.04), max(1., float(finite_scores.max())+.04))
    ax.set_xlabel("ExtraTrees out-of-bag pseudo-R² (0 = constant-predictor score)")
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    style.legend_below(ax, ncol=2)
    return fig


def predictability_summary(scores: pd.DataFrame, config_path: str) -> str:
    """The predictability figure in numbers: per prior, the median pseudo-R², the share `banded`
    keeps and the share `tabicl` rejects; per real dataset, its pseudo-R²."""
    lo, hi = _band(config_path)
    lines = [f"PREDICTABILITY — the filter's pseudo-R² (banded keeps [{lo:g}, {hi:g}])"]
    for source in ("original prior", "credit prior"):
        part = scores[scores["source"] == source]
        if not len(part):
            continue
        r2 = part["pseudo_r2"].to_numpy()
        lines.append(
            f"  {source:<15} {len(part)} unfiltered tasks | median {np.median(r2):.2f} | "
            f"banded keeps {np.mean((r2 >= lo) & (r2 <= hi)):.0%} | "
            f"tabicl rejects {np.mean(part['pvalue'].to_numpy() >= 0.05):.0%}")
    real = scores[scores["source"] == "real"].sort_values("pseudo_r2")
    if len(real):
        lines.append(f"  real datasets   {len(real)} | median {real['pseudo_r2'].median():.2f} | "
                     f"inside the band {np.mean((real['pseudo_r2'] >= lo) & (real['pseudo_r2'] <= hi)):.0%}")
        lines.append("    " + ", ".join(f"{r.name} {r.pseudo_r2:.2f}" for r in real.itertuples()))
    return "\n".join(lines)
