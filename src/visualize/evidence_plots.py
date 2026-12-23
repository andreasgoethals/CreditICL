"""Aligned final contrasts: credit and out-of-domain effects of the same model on one row.

The numbers come from the paired comparisons in `src.eval.comparisons`. Folds and training
seeds are averaged within a dataset, intervals resample datasets, and small marks show the
training seeds. Nothing here ranks or selects a mixture, a rate or a checkpoint.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator, NullLocator

from src.data.dataset_registry import display_name
from src.eval import analysis
from src.eval.comparisons import identities
from src.eval.metrics import METRIC_DIRECTIONS
from src.visualize import campaign, style
from src.visualize import paper_plots as paper

BACKBONES = {"tabicl": "TabICLv2", "tabpfn3": "TabPFN-3"}
#: An out-of-domain axis turns symmetric-log once its extent exceeds the typical effect this often.
WIDE_RATIO = 80


def headline(track):
    return "roc_auc" if track == "pd" else "r2"


def _groups(exp):
    return tuple(BACKBONES) if exp == "exp2" else (None,)


def _own(table, backbone):
    """One backbone's rows, in fixed rate and mixture order rather than by score."""
    if backbone is not None:
        table = table[table.configuration.str.contains("tabpfn3").eq(backbone == "tabpfn3")]
    return table.set_index("configuration").loc[sorted(table.configuration, key=paper._order)].reset_index()


def dataset_changes(frame, metric, table):
    """Treatment minus comparator per dataset: configurations in rows, datasets in columns."""
    part = frame.assign(_identity=identities(frame))
    part["_configuration"] = part._identity.str.replace(r"__s\d+$", "", regex=True)
    scores = part.groupby(["_configuration", "_identity", "dataset"])[metric].mean()
    scores = scores.groupby(level=[0, 2]).mean().unstack("dataset")
    return pd.DataFrame({r.configuration: scores.loc[r.configuration] - scores.loc[r.control]
                         for r in table.itertuples()}).T


def linear_width(means, extent):
    """Half-width of the linear zone for a tail-dominated axis; None keeps an ordinary axis."""
    means = np.abs(np.asarray(means, dtype=float))
    means = means[np.isfinite(means) & (means > 0)]
    extent = np.abs(np.asarray(extent, dtype=float))
    if not len(means) or np.nanmax(extent) <= WIDE_RATIO * np.median(means):
        return None
    return float(10. ** np.round(np.log10(np.median(means))))


def symlog_axis(ax, width, *, axis="x"):
    """Signed logarithmic axis with a few plainly labelled decades. Call after drawing."""
    getattr(ax, f"set_{axis}scale")("symlog", linthresh=width)
    # Recompute the margin on the transformed scale, including shared panels.
    ax.margins(**{axis: .05})
    low, high = getattr(ax, f"get_{axis}lim")()
    decades = [width * 10. ** k for k in range(1, 12) if width * 10. ** k <= max(-low, high)]
    if len(decades) < 2:
        decades = [width, *decades]
    ticks = [t for t in [*(-d for d in reversed(decades)), 0., *decades] if low <= t <= high]
    target = getattr(ax, f"{axis}axis")
    target.set_ticks(ticks)
    target.set_minor_locator(NullLocator())
    target.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))


def _forest(ax, frame, metric, table, *, labels, wide=False, datasets=False):
    """Means, dataset intervals and seed means. Returns the training seeds that were drawn."""
    seeds = set()
    changes = dataset_changes(frame, metric, table) if datasets else None
    for i, row in enumerate(table.itertuples()):
        color = paper._mass_colour(row.configuration)
        if np.isfinite([row.ci_low, row.ci_high]).all():
            ax.plot([row.ci_low, row.ci_high], [i, i], color=color, linewidth=style.EFFECT_LINE)
        if datasets:
            values = changes.loc[row.configuration]
            ax.scatter(values, i + np.linspace(.15, .37, len(values)), facecolors=style.LIGHT_INK, edgecolors=color,
                       s=style.SEED_POINT, linewidths=.8, zorder=3)
        ax.scatter(row.mean_difference, i, color=color, s=style.EFFECT_POINT, zorder=4)
        paired = paper.seed_differences(frame, row.configuration, row.control, metric)
        # Keep the mean and interval on the centre line. When showing the three
        # LGD datasets below it, put the seed means above it.
        offsets = np.linspace(-.37, -.15, len(paired)) if datasets else (
            (-.36, -.16, .25) if len(paired) == 3 else np.linspace(-.29, .29, len(paired)))
        for offset, (seed, value) in zip(offsets, paired):
            seeds.add(seed)
            ax.scatter(value, i + offset, color=style.MUTED,
                       marker=style.SEED_MARKERS[seed % 3], s=style.SEED_POINT * .7, alpha=.8, zorder=3)
    ax.axvline(0, color=style.REFERENCE, linestyle=":")
    ax.set_yticks(range(len(table)), labels)
    ax.set_ylim(len(table) - .5, -.5)
    width = linear_width(table.mean_difference, table[["ci_low", "ci_high"]]) if wide else None
    direction = "higher is better" if METRIC_DIRECTIONS[metric] else "lower is better"
    if width is None:
        ax.xaxis.set_major_locator(MaxNLocator(nbins=3))
    else:
        symlog_axis(ax, width)
        direction = f"symlog, linear to ±{width:g}"
    ax.set_xlabel(f"Δ {style.metric_label(metric)}\n{direction}")
    return seeds


def _handles(seeds, *, datasets=False):
    handles = [Line2D([], [], color=style.INK, marker="o", label="mean, 95% dataset interval")]
    if datasets:
        handles.append(Line2D([], [], color=style.INK, linestyle="none", marker="o",
                              markerfacecolor=style.LIGHT_INK, label="one dataset"))
    return handles + [Line2D([], [], color=style.MUTED, linestyle="none", marker=style.SEED_MARKERS[s % 3],
                             label=f"seed {s}") for s in sorted(seeds)]


def aligned_effects(track, exp="exp1", *, reference=False, datasets=False):
    """Every mixture's credit and out-of-domain effect, one row per fixed recipe.

    `reference=False` compares with the equally trained 0% control and adds the probabilistic
    credit score. `reference=True` compares with the released weights and includes the 0% arms,
    so generic continuation is judged by the same yardstick as credit continuation.
    """
    credit = paper.final_credit(track, exp)
    ood = analysis.load_ood_results(track, exp)
    if credit is None or ood is None:
        return campaign.availability("Aligned effects require complete final credit AND out-of-domain benchmarks.")
    main = headline(track)
    second = "log_loss" if track == "pd" else "crps"
    panels = [("Credit", credit, main), ("Outside credit", ood, main)]
    if not reference:
        panels.insert(1, ("Credit", credit, second))
    tables = [paper._table(frame, metric, track, reference=reference) for _, frame, metric in panels]
    groups = _groups(exp)
    rows = max(len(_own(tables[0], g)) for g in groups)
    style.apply()
    size = style.row_figsize(rows * len(groups), per_row=.75 if exp == "exp1" else .30,
                             base=1.65 + .5 * (len(groups) - 1))
    fig, axes = plt.subplots(len(groups), len(panels), squeeze=False, sharey="row", figsize=size)
    seeds = set()
    for backbone, row in zip(groups, axes):
        for ax, (domain, frame, metric), table in zip(row, panels, tables):
            own = _own(table, backbone)
            seeds |= _forest(ax, frame, metric, own, wide=domain != "Credit", datasets=datasets and domain == "Credit",
                             labels=[paper._compact_label(c, backbone) for c in own.configuration])
            ax.set_title(f"{domain}, n={int(own.datasets.iloc[0])}")
        if backbone is not None:
            row[0].set_ylabel(BACKBONES[backbone], fontweight="bold")
    fig.suptitle("Change from released weights" if reference else "Change from the matched 0% control")
    handles = _handles(seeds, datasets=datasets)
    style.legend_below(fig, handles, ncol=min(4, len(handles)))
    return fig


def dataset_table(track, exp="exp1"):
    """Exact dataset-level changes from the matched 0% control behind the aggregate effects."""
    frame = paper.final_credit(track, exp)
    if frame is None:
        return pd.DataFrame()
    table = _own(paper._table(frame, headline(track), track), None)
    changes = dataset_changes(frame, headline(track), table).T
    changes.index = [display_name(s) for s in changes.index]
    changes.columns = [paper.label(c) for c in changes.columns]
    changes.index.name = "Dataset"
    return changes.round(5)


def dataset_map(track):
    """Dataset effects for both continued backbones, on shared rows and one colour scale."""
    frame = paper.final_credit(track, "exp2")
    if frame is None:
        return campaign.availability("Complete final benchmark cells are required for per-dataset effects.")
    metric = headline(track)
    table = paper._table(frame, metric, track)
    # Thousandths leave room for both backbones at print size without dropping a decimal.
    changes = 1000 * dataset_changes(frame, metric, table)
    order = changes.mean().sort_values(ascending=False).index
    limit = max(float(changes.abs().to_numpy().max()), 1e-3)
    style.apply()
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=style.row_figsize(len(order), per_row=.24, base=1.45))
    for (backbone, name), ax in zip(BACKBONES.items(), axes):
        own = _own(table, backbone)
        values = changes.loc[own.configuration, order].to_numpy().T
        image = ax.imshow(values, cmap=style.CMAP_DIV, vmin=-limit, vmax=limit, aspect="auto")
        for (i, j), value in np.ndenumerate(values):
            rounded = f"{value:+.1f}"
            ax.text(j, i, "0" if float(rounded) == 0 else rounded, ha="center", va="center",
                    fontsize=style.ANNOTATION_TEXT, color=style.LIGHT_INK if abs(value) > .6 * limit else style.INK)
        labels = [paper._compact_label(c, backbone).replace(" % credit · LR ", "%\n") for c in own.configuration]
        ax.set_xticks(range(len(labels)), labels, fontsize=style.ANNOTATION_TEXT)
        ax.set_yticks(range(len(order)), [display_name(s) for s in order])
        ax.set(title=name, xlabel="Credit share and peak rate")
        ax.grid(False)
    fig.colorbar(image, ax=axes, location="bottom", shrink=.6, aspect=40,
                 label=f"Δ {style.metric_label(metric)} × 1,000 vs matched 0% control")
    return fig


def _ood_changes(track, exp="exp2"):
    frame = analysis.load_ood_results(track, exp)
    if frame is None:
        return None
    table = paper._table(frame, headline(track), track, reference=True)
    return table, dataset_changes(frame, headline(track), table)


def ood_spread_table(track, exp="exp2"):
    """Mean, median, count of losses and extremes over all out-of-domain datasets."""
    found = _ood_changes(track, exp)
    if found is None:
        return pd.DataFrame()
    table, changes = found
    rows = []
    for name in _own(table, None).configuration:
        values = changes.loc[name]
        rows.append({"Configuration": paper.label(name), "Datasets": len(values), "Lower than released": int((values < 0).sum()),
                     "Mean": values.mean(), "Median": values.median(), "Lowest": values.min(),
                     "Lowest dataset": values.idxmin(), "Highest": values.max()})
    return pd.DataFrame(rows)


def ood_spread(track, exp="exp2"):
    """All out-of-domain datasets, so an average cannot hide or exaggerate a single failure."""
    found = _ood_changes(track, exp)
    if found is None:
        return campaign.availability("The dataset spread requires the complete final out-of-domain benchmark.")
    table, changes = found
    metric = headline(track)
    width = .001 if track == "pd" else .01
    jitter = np.random.default_rng(0).uniform(-.24, .24, changes.shape[1])
    style.apply()
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=style.row_figsize(len(table), per_row=.21, base=1.45))
    for (backbone, name), ax in zip(BACKBONES.items(), axes):
        own = _own(table, backbone)
        for i, configuration in enumerate(own.configuration):
            values = changes.loc[configuration]
            color = paper._mass_colour(configuration)
            ax.scatter(values, i + jitter, color=color, s=style.SEED_POINT * .6, alpha=.55, linewidths=0)
            ax.plot([values.median()] * 2, [i - .36, i + .36], color=style.INK, linewidth=style.EFFECT_LINE, zorder=4)
            ax.scatter(values.mean(), i, marker="D", s=style.EFFECT_POINT, color=color,
                       edgecolors=style.INK, linewidths=.8, zorder=5)
            ax.text(1.01, i, f"{int((values < 0).sum())}/{len(values)}", transform=ax.get_yaxis_transform(),
                    va="center", fontsize=style.PANEL_TEXT)
        ax.axvline(0, color=style.REFERENCE, linestyle=":")
        ax.set_yticks(range(len(own)), [paper._compact_label(c, backbone) for c in own.configuration])
        ax.set_ylim(len(own) - .5, -.5)
        ax.set_title(name)
        ax.set_title("lower", loc="right", fontsize=style.PANEL_TEXT, fontweight="normal")
    symlog_axis(axes[-1], width)
    axes[-1].set_xlabel(f"Δ {style.metric_label(metric)} vs released weights (symlog, linear to ±{width:g})")
    style.legend_below(fig, [Line2D([], [], color=style.MUTED, linestyle="none", marker="o", label="one dataset"),
                             Line2D([], [], color=style.INK, linestyle="none", marker="|", markersize=9,
                                    markeredgewidth=2, label="median"),
                             Line2D([], [], color=style.MUTED, linestyle="none", marker="D",
                                    markeredgecolor=style.INK, label="mean")], ncol=3)
    return fig


def component_effects(track):
    """Component removals, with dataset and training-seed variation in separate panels."""
    frame = paper._components(track)
    if frame is None:
        return campaign.availability("Component effects require all five removals and the full 50% package.")
    frame = paper._role(frame, track, "exp1")
    metric = headline(track)
    table = _own(paper._table(frame, metric, track, ablations=True), None)
    changes = dataset_changes(frame, metric, table)
    style.apply()
    fig, (left, right) = plt.subplots(1, 2, sharex=True, sharey=True,
                                      figsize=style.row_figsize(len(table), per_row=.63, base=1.35))
    seeds = set()
    for i, row in enumerate(table.itertuples()):
        values = changes.loc[row.configuration]
        left.plot([row.ci_low, row.ci_high], [i, i], color=style.CREDIT, linewidth=style.EFFECT_LINE)
        # Keep the mean and interval on the row centre. Stack nearby observations
        # vertically so coincident seed scores remain visible at print size.
        lanes = np.array([-.31, -.16, .16, .31])
        positions = np.empty(len(values))
        positions[np.argsort(values.to_numpy(), kind="stable")] = np.resize(lanes, len(values))
        left.scatter(values, i + positions, facecolors=style.LIGHT_INK, edgecolors=style.CREDIT,
                     s=style.SEED_POINT, linewidths=.8, zorder=3)
        for j, (seed, value) in enumerate(paper.seed_differences(frame, row.configuration, row.control, metric)):
            seeds.add(seed)
            right.scatter(value, i + lanes[j], color=style.MUTED, marker=style.SEED_MARKERS[seed % 3],
                          s=style.SEED_POINT, zorder=3)
        for ax in (left, right):
            ax.scatter(row.mean_difference, i, color=style.CREDIT, marker="D", s=style.EFFECT_POINT, zorder=4)
    left.set_yticks(range(len(table)), [paper.label(c) for c in table.configuration])
    left.set_ylim(len(table) - .5, -.5)
    left.set_title(f"Across {changes.shape[1]} datasets")
    right.set_title(f"Across {len(seeds)} training seeds")
    for ax in (left, right):
        ax.axvline(0, color=style.REFERENCE, linestyle=":")
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.set_xlabel(f"Δ {style.metric_label(metric)}, removed − full 50%")
    handles = [Line2D([], [], color=style.CREDIT, marker="D", label="mean, 95% dataset interval"),
               Line2D([], [], color=style.CREDIT, linestyle="none", marker="o",
                      markerfacecolor=style.LIGHT_INK, label="one dataset")]
    handles += [Line2D([], [], color=style.MUTED, linestyle="none", marker=style.SEED_MARKERS[s % 3],
                       label=f"seed {s}") for s in sorted(seeds)]
    style.legend_below(fig, handles, ncol=3)
    return fig
