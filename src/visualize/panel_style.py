"""Print refinements for the shared style, and the finishing pass for checkpoint grids.

Colours come from `style`; this module defines none. Importing it changes nothing.
"""

from __future__ import annotations

from typing import Any

import matplotlib as mpl
import numpy as np
from matplotlib.collections import PolyCollection
from matplotlib.patheffects import withStroke
from matplotlib.transforms import ScaledTranslation

# Solid traces go underneath: they stay visible through the gaps of broken ones.
_LINE_ORDER = {"-": 0, "--": 1, "-.": 2, ":": 3}
_HALO_POINTS = 1.2  # total extra stroke width, split over both sides of a trace
_BAND_ALPHA = 0.10
_BAND_EDGE_ALPHA = 0.35
_LABEL_GAP = 0.5  # minimum gap between tick labels, in multiples of their font size


def print_settings() -> dict[str, Any]:
    """Matplotlib settings applied last by `style.apply`, at final A4 size."""
    from src.visualize import style

    return {
        # Numbers are read, tick marks are scaffolding: only the former take full ink.
        "xtick.labelcolor": style.INK,
        "ytick.labelcolor": style.INK,
        "axes.titlesize": 9.5,
        "axes.titlepad": 5,
        "axes.labelpad": 3,
        # Show actual scores, never a residual plus a detached offset.
        "axes.formatter.useoffset": False,
        "lines.linewidth": 1.4,
        "lines.markersize": 4,
        # Long enough to show a dash pattern on both sides of the marker.
        "legend.handlelength": 2.8,
        "legend.handletextpad": 0.6,
        "legend.columnspacing": 1.4,
        "legend.labelspacing": 0.4,
    }


def _separate_tick_labels(ax: Any, milestones: Any) -> None:
    """Move only crowded neighbouring labels apart; ticks, text and limits stay fixed."""
    ax.get_xlim()  # resolve pending autoscaling before using the data transform
    labels = ax.get_xticklabels()
    if len(labels) != len(milestones):
        return
    fig = ax.figure
    points = np.column_stack([np.asarray(milestones, float), np.full(len(milestones), np.nan)])
    points[:, 1] = ax.get_ylim()[0]
    centres = ax.transData.transform(points)[:, 0]
    widths = [label.get_window_extent().width for label in labels]
    shifts = np.zeros(len(labels))
    for i in range(len(labels) - 1):
        clearance = _LABEL_GAP * labels[i].get_fontsize() * fig.dpi / 72
        needed = (widths[i] + widths[i + 1]) / 2 + clearance
        shortfall = needed - (centres[i + 1] - centres[i])
        if shortfall > 0:
            shifts[i] -= shortfall / 2
            shifts[i + 1] += shortfall / 2
    for label, shift in zip(labels, shifts):
        if shift:
            offset = ScaledTranslation(shift / fig.dpi, 0, fig.dpi_scale_trans)
            label.set_transform(label.get_transform() + offset)


def finish_checkpoints(axes: np.ndarray, milestones: Any) -> None:
    """Clarify a finished 2D grid of checkpoint curves without altering its data or scales.

    Call once, after all traces, ticks and reference lines have been drawn.
    """
    from src.visualize import style

    for ax in axes[:-1].flat:
        ax.set_xlabel("")
    for ax in axes.flat:
        for line in ax.lines:
            # The released-weights line has two endpoints and keeps its own styling.
            if not np.array_equal(line.get_xdata(), milestones):
                continue
            line.set_markersize(mpl.rcParams["lines.markersize"])
            line.set_zorder(2.1 + _LINE_ORDER.get(line.get_linestyle(), 0) / 10)
            line.set_path_effects(
                [
                    withStroke(
                        linewidth=line.get_linewidth() + _HALO_POINTS, foreground=style.LIGHT_INK
                    )
                ]
            )
        for band in ax.collections:
            if not isinstance(band, PolyCollection) or not len(band.get_facecolor()):
                continue
            rgb = tuple(band.get_facecolor()[0, :3])
            band.set_alpha(None)  # separate opacities for the fill and its boundary
            band.set_facecolor((*rgb, _BAND_ALPHA))
            band.set_edgecolor((*rgb, _BAND_EDGE_ALPHA))
            band.set_linewidth(style.TRACE_LINE)
        _separate_tick_labels(ax, milestones)
