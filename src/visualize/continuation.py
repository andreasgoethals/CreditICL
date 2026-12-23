"""Readable CPT/retention panels: never pool backbones or learning rates."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator, NullLocator

from src.experiments import results
from src.experiments.design import (
    MAIN_STEPS,
    MILESTONES,
    RATES,
    RETENTION_RECIPES,
    SEEDS,
    retention_baseline,
)
from src.utils import paths
from src.utils.config import expand_with_seeds, load
from src.visualize import campaign, style
from src.visualize import training_plots as training
from src.visualize.panel_style import finish_checkpoints

METHODS = {"full_wd": "Full CPT · primary LR", "full_wd_lower": "Full CPT · lower LR",
           "no_decay": "Full CPT · no decay", "l2sp": "L2-SP · alpha 0.003",
           "diagscale_low": "DiagScale · LR 1e-4", "diagscale_high": "DiagScale · LR 1e-3",
           "lora_low": "Q/V LoRA · LR 3e-6", "lora_high": "Q/V LoRA · LR 1e-5"}
RETENTION_PANELS = (("full_wd", "full_wd_lower", "no_decay", "l2sp"),
                    ("full_wd", "full_wd_lower", "diagscale_low", "diagscale_high"),
                    ("full_wd", "full_wd_lower", "lora_low", "lora_high"))
BACKBONES = {"tabicl": "TabICLv2", "tabpfn3": "TabPFN-3"}


def checkpoint_description():
    return ", ".join(f"{step:,}" for step in MILESTONES)


def trajectory_caption(track, metric, *, experiment=2):
    domains = ("credit benchmark only; OOD targets use training-fold ranges instead of loss fractions"
               if track == "lgd" and metric == "crps" else "credit benchmark and native OOD")
    groups = "four mixtures at each fixed peak rate" if experiment == 2 else "six recipes and both reused full-CPT rates, separated into full-update, DiagScale and LoRA panels"
    return (f"Full-table five-fold {style.metric_label(metric)} against optimizer updates {checkpoint_description()} "
            f"for {groups}, on the {domains}. Points average the {len(SEEDS)} registered training seeds; "
            "shading spans their dataset-mean scores; vertical bars give that range at isolated checkpoints. Missing checkpoints "
            "are not connected; the final update is the primary endpoint.")


def design_figure(experiment=2):
    """A registered design, explicitly separated from measured outcomes."""
    style.apply()
    fig, axes = plt.subplots(1, 2, figsize=style.figsize(style.WIDTH_FULL, .46))
    if experiment == 2:
        panels = [
            ("What varies?", ["2 released backbones", "PD and LGD", "0%, 25%, 50%, 100% credit", "2 predetermined learning rates", "2 paired training seeds", "64 runs; both rates reported"]),
            ("What is measured?", [f"{MAIN_STEPS:,} updates per run", f"{len(MILESTONES)} retained checkpoints", " → ".join(f"{s:,}" for s in MILESTONES), "Final step is the primary endpoint", "Full-table credit + native OOD", "Same five folds for every model"])]
    else:
        panels = [
            ("Fixed comparison", ["50% credit / 50% generic", "Same tables within each backbone", f"{MAIN_STEPS:,} updates; 2 paired seeds", "16 full-CPT baselines reused", "48 additional runs", "Both baseline rates reported"]),
            ("Six additional recipes", ["Full CPT without weight decay", "L2-SP: anchor to released weights", "DiagScale: LR 1e-4 and 1e-3", "Q/V LoRA: LR 3e-6 and 1e-5", "Compare with both full-CPT rates", f"Report credit + OOD at {len(MILESTONES)} steps"])]
    for ax, (title, lines) in zip(axes, panels):
        ax.axis("off")
        ax.set_title(title)
        for i, line in enumerate(lines):
            ax.text(0, .91-i*.145, line, transform=ax.transAxes, fontsize=style.PANEL_TEXT,
                    color=style.INK, va="top")
    fig.suptitle(f"Experiment {experiment} · registered design, not results")
    return fig


def loss_window_table(track, experiment):
    """Summarize recorded 100-update mean losses within each current model and mixture."""
    cfg = load(paths.config_path(f"Exp{experiment}_{track.upper()}"), allow_placeholders=True)
    traces = training.load_loss_logs(track, f"exp{experiment}")
    rows = []
    for run in expand_with_seeds(cfg):
        trace = traces.get(run["_run_name"])
        if trace is None:
            continue
        values = trace.train_loss.to_numpy()
        if not np.isfinite(values).all():
            raise ValueError("Non-finite recorded loss in " + run["_run_name"])
        above = int(np.count_nonzero(values > 1000))
        rows.append({"Model": BACKBONES[run["architecture"]], "Credit fraction": run["prior"]["credit_fraction"],
                     "Runs recorded": 1, "Runs affected": int(above > 0), "Windows": len(values),
                     "Windows > 1,000": above, "Maximum window mean": values.max()})
    if not rows:
        return pd.DataFrame()
    frame = pd.DataFrame(rows)
    return frame.groupby(["Model", "Credit fraction"]).agg(
        {"Runs recorded": "sum", "Runs affected": "sum", "Windows": "sum",
         "Windows > 1,000": "sum", "Maximum window mean": "max"}).reset_index()


def available_training_backbones(track, *, metric="loss"):
    """Export measured current traces only; unavailable arms are reported as text."""
    cfg = load(paths.config_path(f"Exp2_{track.upper()}"), allow_placeholders=True)
    runs = training.load_loss_logs(track, "exp2") if metric == "loss" else training.load_progress(track, "exp2")
    available = {r["architecture"] for r in expand_with_seeds(cfg)
                 if r["_run_name"] in runs and not runs[r["_run_name"]].empty}
    return [backbone for backbone in BACKBONES if backbone in available]


def monitoring_changes(track):
    """Final minus initial small-context scores, averaged only over complete seed pairs."""
    cfg = load(paths.config_path(f"Exp2_{track.upper()}"), allow_placeholders=True)
    traces = training.load_progress(track, "exp2")
    metric = "roc_auc" if track == "pd" else "r2"
    rows = []
    for backbone, label in BACKBONES.items():
        runs = [r for r in expand_with_seeds(cfg) if r["architecture"] == backbone and r["_run_name"] in traces]
        datasets, _ = training.comparable_datasets({r["_run_name"]: traces[r["_run_name"]] for r in runs}, metric)
        for run in runs:
            frame = traces[run["_run_name"]].set_index("step")
            if not datasets or not {0, MAIN_STEPS}.issubset(frame.index):
                continue
            scores = training._mean_metric(frame.loc[[0, MAIN_STEPS]], metric, datasets=datasets)
            if len(scores) == 2 and np.isfinite(scores).all():
                rows.append({"Backbone": label, "Peak LR": run["train"]["lr"], "Mixture": run["prior"]["credit_fraction"],
                             "Seed": run["seed"], "Change": scores.iloc[-1] - scores.iloc[0]})
    if not rows:
        return pd.DataFrame()
    groups = pd.DataFrame(rows).groupby(["Backbone", "Peak LR", "Mixture"])
    return groups.Change.mean().where(groups.Seed.nunique().eq(len(SEEDS))).unstack("Mixture")


def _loss_range(runs):
    """All recorded losses, their nonzero magnitudes and whether they need a signed log axis."""
    values = np.concatenate([f.train_loss.to_numpy() for f in runs.values()])
    if not np.isfinite(values).all():
        raise ValueError("Non-finite recorded loss cannot be silently removed from the training figure")
    magnitudes = np.abs(values[values != 0])
    return values, magnitudes, bool(len(magnitudes) and magnitudes.max() / magnitudes.min() > 1e4)


def _draw_traces(ax, runs, configs, lr_index, *, metric="loss", datasets=()):
    """Every seed at one fixed rate, plus the mean of complete seed pairs."""
    for fraction in (0, .25, .5, 1):
        curves = []
        color = style.credit_fraction_colour(fraction)
        for name, frame in runs.items():
            r = configs[name]
            if r["lr_index"] != lr_index or r["prior"]["credit_fraction"] != fraction:
                continue
            value = frame.train_loss if metric == "loss" else training._mean_metric(frame, metric, datasets=datasets)
            if len(value) != len(frame):
                continue
            series = pd.Series(value.to_numpy(), index=frame.step).dropna()
            if series.empty:
                continue
            ax.plot(series.index, series, color=color, alpha=.25, linewidth=style.TRACE_LINE,
                    linestyle=style.credit_fraction_line(fraction))
            curves.append(series.rename(r["seed"]))
        if len(curves) == len(SEEDS):
            common = pd.concat(curves, axis=1, join="inner").dropna()
            ax.plot(common.index, common.mean(axis=1), color=color, linewidth=style.EFFECT_LINE,
                    linestyle=style.credit_fraction_line(fraction))


def _loss_ticks(ax, values, magnitudes):
    if magnitudes.max() > 1e12:
        # The default symlog locator crowds -1/0/+1 into the same pixels when
        # finite tail losses span hundreds of decades. Keep zero and use a
        # sparse set of decades; retain every observation on the shared scale.
        exponent = int(np.ceil(np.log10(magnitudes.max())))
        spacing = max(1, int(np.ceil(exponent / 6)))
        powers = 10. ** np.arange(spacing, exponent + 1, spacing)
        ticks = (list(-powers[::-1]) if values.min() < 0 else []) + [0.]
        ticks += list(powers) if values.max() > 0 else []
        ax.set_yticks(ticks)
        if values.min() >= 0:
            ax.set_ylim(bottom=0)


def training_overview(track):
    """Both backbones' synthetic losses: rows are backbones, columns the two fixed rates."""
    configs = {r["_run_name"]: r for r in expand_with_seeds(
        load(paths.config_path(f"Exp2_{track.upper()}"), allow_placeholders=True))}
    runs = {n: d for n, d in training.load_loss_logs(track, "exp2").items() if n in configs and not d.empty}
    backbones = [b for b in BACKBONES if any(configs[n]["architecture"] == b for n in runs)]
    if not backbones:
        return campaign.availability("No training traces match the current fixed-rate design.")
    style.apply()
    fig, axes = plt.subplots(len(backbones), 2, squeeze=False, sharex=True, sharey="row",
                             figsize=style.grid_figsize(2, len(backbones), panel_ratio=.68))
    for backbone, row in zip(backbones, axes):
        own = {n: d for n, d in runs.items() if configs[n]["architecture"] == backbone}
        values, magnitudes, wide = _loss_range(own)
        for lr_index, ax in enumerate(row):
            _draw_traces(ax, own, configs, lr_index)
            ax.set_title(f"{BACKBONES[backbone]} · peak LR {RATES[backbone][lr_index]:g}")
            if wide:
                ax.set_yscale("symlog", linthresh=1)
        if wide:
            _loss_ticks(row[0], values, magnitudes)
        objective = ("Cross-entropy" if track == "pd" else
                     "Pinball loss" if backbone == "tabicl" else "CRPS + MSE")
        row[0].set_ylabel(objective + ("\n(symlog, linear to ±1)" if wide else ""))
    for ax in axes[-1]:
        ax.set_xlabel("Optimizer updates")
    style.legend_below(fig, [Line2D([], [], color=style.credit_fraction_colour(f),
                             linestyle=style.credit_fraction_line(f), label=style.prior_mix_label(f))
                             for f in (0, .25, .5, 1)], ncol=4)
    return fig


def training_curves(track, backbone, *, metric="loss"):
    """Separate predetermined rates; losses never mix architectures."""
    cfg = load(paths.config_path(f"Exp2_{track.upper()}"), allow_placeholders=True)
    configs = {r["_run_name"]: r for r in expand_with_seeds(cfg) if r["architecture"] == backbone}
    runs = training.load_loss_logs(track, "exp2") if metric == "loss" else training.load_progress(track, "exp2")
    if not runs:
        return campaign.availability("No training traces are available for this continuation recipe.")
    runs = {n: d for n, d in runs.items() if n in configs}
    if not runs:
        return campaign.availability("No training traces match the current fixed-rate design.")
    datasets = training.comparable_datasets(runs, metric)[0] if metric != "loss" else []
    log_loss_axis = False
    if metric == "loss":
        values, magnitudes, log_loss_axis = _loss_range(runs)
    style.apply()
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=style.figsize(style.WIDTH_FULL, .6))
    for lr_index, ax in enumerate(axes):
        _draw_traces(ax, runs, configs, lr_index, metric=metric, datasets=datasets)
        ax.set(xlabel="Optimizer updates", title=f"Fixed peak LR {RATES[backbone][lr_index]:g}")
        if log_loss_axis:
            ax.set_yscale("symlog", linthresh=1)
    if log_loss_axis:
        _loss_ticks(axes[0], values, magnitudes)
    axes[0].set_ylabel(("100-update mean query loss" + ("\n(symlog; linear within ±1)" if log_loss_axis else ""))
                      if metric == "loss" else f"Development {style.metric_label(metric)}")
    objective = ("query cross-entropy" if track == "pd" else
                 "quantile pinball loss" if backbone == "tabicl" else "bar CRPS + mean-prediction MSE")
    title = objective if metric == "loss" else "small-context monitoring"
    fig.suptitle(f"{track.upper()} · {BACKBONES[backbone]} · {title}")
    style.legend_below(fig, [Line2D([], [], color=style.credit_fraction_colour(f),
                             linestyle=style.credit_fraction_line(f), label=style.prior_mix_label(f))
                             for f in (0, .25, .5, 1)], ncol=4)
    return fig


def checkpoint_curves(track, backbone, *, experiment=2, metric=None):
    """Saved-checkpoint benchmarks; explicit steps and complete registered seed pairs."""
    metric = metric or ("roc_auc" if track == "pd" else "r2")
    # Keep CRPS trajectories on the loss-fraction scale. OOD normalization uses
    # each training fold's range and has a different interpretation.
    domains = ("credit",) if track == "lgd" and metric == "crps" else ("credit", "ood")
    frames = {d: results.benchmark_frames(track, experiment, domain=d) for d in domains}
    scores = {d: results.complete_scores(f, metric, experiment=experiment) for d, f in frames.items()}
    scores = {d: f[f.architecture.eq(backbone)] if not f.empty else f for d, f in scores.items()}
    if all(f.empty for f in scores.values()):
        return campaign.availability("Checkpoint curves require complete five-fold tables for both registered training seeds. "
                                     "Monitoring values do not populate these panels.")
    style.apply()
    nrows = 2 if experiment == 2 else 3
    fig, axes = plt.subplots(nrows, len(domains), squeeze=False, sharey="col",
                             figsize=style.grid_figsize(len(domains), nrows, panel_ratio=.78))
    labels = (0, .25, .5, 1) if experiment == 2 else tuple(METHODS)
    reference_present = False
    for i, row in enumerate(axes):
        panel_labels = labels if experiment == 2 else RETENTION_PANELS[i]
        for domain, ax in zip(domains, row):
            frame = scores[domain]
            if not frame.empty:
                frame = frame[frame.architecture.eq(backbone)]
                if experiment == 2:
                    frame = frame[frame.lr_index.eq(i)]
                for label in panel_labels:
                    part = frame[frame["mixture" if experiment == 2 else "treatment"].eq(label)]
                    # Reindex before plotting so absent milestones break the
                    # curve rather than implying unmeasured intermediate scores.
                    part = part.set_index("checkpoint_step").reindex(MILESTONES)
                    color = style.credit_fraction_colour(label) if experiment == 2 else style.METHOD_COLORS[label]
                    ax.plot(part.index, part["mean"], color=color,
                            marker=style.credit_fraction_marker(label) if experiment == 2 else style.METHOD_MARKERS[label],
                            linestyle=style.credit_fraction_line(label) if experiment == 2 else style.METHOD_LINES[label],
                            markersize=style.CURVE_MARKER, label=str(label))
                    ax.fill_between(part.index, part.minimum, part.maximum, color=color, alpha=.12)
                    measured = part["mean"].notna()
                    isolated = measured & ~measured.shift(fill_value=False) & ~measured.shift(-1, fill_value=False)
                    ax.vlines(part.index[isolated], part.minimum[isolated], part.maximum[isolated],
                              color=color, linewidth=style.TRACE_LINE, alpha=.8, zorder=1)
            if frame.empty:
                ax.text(.5, .5, "Complete seed pairs pending", ha="center", va="center",
                        transform=ax.transAxes, color=style.MUTED, fontsize=style.PANEL_TEXT)
            title = "Credit benchmark" if domain == "credit" else "Native OOD"
            if experiment == 2:
                title += f" · LR {RATES[backbone][i]:g}"
            if experiment == 3:
                title += " · " + ("Full updates", "DiagScale", "Q/V LoRA")[i]
            ax.set(title=title, xlabel="Optimizer updates", xscale="log")
            ax.set_xticks(MILESTONES, [f"{s:,}" for s in MILESTONES])
            ax.minorticks_off()
            reference = results.released_score(track, backbone, domain, metric) if not frame.empty else None
            if reference is not None:
                ax.axhline(reference, color=style.REFERENCE, linestyle="--")
                reference_present = True
        row[0].set_ylabel(style.metric_label(metric))
    finish_checkpoints(axes, MILESTONES)
    fig.suptitle(f"{track.upper()} · {BACKBONES[backbone]} · full-table five-fold {style.metric_label(metric)}")
    handles = [Line2D([], [], color=style.credit_fraction_colour(x) if experiment == 2 else style.METHOD_COLORS[x],
                      marker=style.credit_fraction_marker(x) if experiment == 2 else style.METHOD_MARKERS[x],
                      linestyle=style.credit_fraction_line(x) if experiment == 2 else style.METHOD_LINES[x],
                      label=style.prior_mix_label(x) if experiment == 2 else (f"Full CPT · LR {RATES[backbone][int(x == 'full_wd_lower')]:g}"
                            if x in {"full_wd", "full_wd_lower"} else METHODS[x])) for x in labels]
    if reference_present:
        handles.append(Line2D([], [], color=style.REFERENCE, linestyle="--", label="Released weights (step 0)"))
    style.legend_below(fig, handles,
                       ncol=3)
    return fig


def checkpoint_changes(track, backbone):
    """Benchmark trajectories as differences from the released model on the same datasets."""
    from src.visualize.evidence_plots import linear_width, symlog_axis

    metric = "roc_auc" if track == "pd" else "r2"
    scores = {}
    for domain in ("credit", "ood"):
        frame = results.complete_scores(results.benchmark_frames(track, 2, domain=domain), metric, experiment=2)
        frame = frame if frame.empty else frame[frame.architecture.eq(backbone)]
        released = results.released_score(track, backbone, domain, metric)
        if frame.empty or released is None:
            return campaign.availability("Changes from release require complete checkpoint and released-model "
                                         "benchmarks on credit and out-of-domain data.")
        columns = ["mean", "minimum", "maximum"]
        scores[domain] = frame.assign(**{c: frame[c] - released for c in columns})
    style.apply()
    fig, axes = plt.subplots(2, 2, sharey="col", figsize=style.grid_figsize(2, 2, panel_ratio=.78))
    for i, row in enumerate(axes):
        for (domain, frame), ax in zip(scores.items(), row):
            for fraction in (0, .25, .5, 1):
                part = frame[frame.lr_index.eq(i) & frame.mixture.eq(fraction)]
                part = part.set_index("checkpoint_step").reindex(MILESTONES)
                color = style.credit_fraction_colour(fraction)
                ax.plot(part.index, part["mean"], color=color, marker=style.credit_fraction_marker(fraction),
                        linestyle=style.credit_fraction_line(fraction))
                ax.fill_between(part.index, part.minimum, part.maximum, color=color, alpha=.12)
            ax.axhline(0, color=style.REFERENCE, linestyle="--")
            ax.set(title=("Credit" if domain == "credit" else "Outside credit") + f" · LR {RATES[backbone][i]:g}",
                   xlabel="Optimizer updates", xscale="log")
            ax.set_xticks(MILESTONES, [f"{s:,}" for s in MILESTONES])
            ax.xaxis.set_minor_locator(NullLocator())
        row[0].set_ylabel(f"Δ {style.metric_label(metric)}")
    # A few collapsed runs would otherwise flatten every other out-of-domain curve.
    extent = scores["ood"][["minimum", "maximum"]]
    width = linear_width(scores["ood"]["mean"], extent)
    if width is not None:
        for ax in axes[:, 1]:
            symlog_axis(ax, width, axis="y")
            ax.set_ylabel(f"symlog, linear to ±{width:g}")
    finish_checkpoints(axes, MILESTONES)
    fig.suptitle(f"{BACKBONES[backbone]} · change from released weights")
    style.legend_below(fig, [Line2D([], [], color=style.credit_fraction_colour(f), marker=style.credit_fraction_marker(f),
                                    linestyle=style.credit_fraction_line(f), label=style.prior_mix_label(f))
                             for f in (0, .25, .5, 1)]
                       + [Line2D([], [], color=style.REFERENCE, linestyle="--", label="released weights")], ncol=3)
    return fig


def trajectory_ready(track, backbone, *, experiment=2, metric=None):
    """A measured trajectory needs at least two checkpoints in a fixed group.

    One complete final endpoint is useful, but it cannot describe change with
    training time. Exp3's reused baselines alone are not retention-method results.
    """
    metric = metric or ("roc_auc" if track == "pd" else "r2")
    for domain in ("credit", "ood"):
        if track == "lgd" and domain == "ood" and metric == "crps":
            continue
        frame = results.complete_scores(results.benchmark_frames(track, experiment, domain=domain),
                                        metric, experiment=experiment)
        if frame.empty:
            continue
        frame = frame[frame.architecture.eq(backbone)]
        if experiment == 3:
            frame = frame[frame.treatment.isin(RETENTION_RECIPES)]
        groups = ["lr_index", "mixture"] if experiment == 2 else ["treatment"]
        if not frame.empty and frame.groupby(groups).checkpoint_step.nunique().ge(2).any():
            return True
    return False


def final_dataset_sensitivity(track):
    """Paired all-credit effects and their range after omitting one dataset at a time."""
    metric = "roc_auc" if track == "pd" else "r2"
    frame = results.benchmark_frames(track, 2, final_only=True)
    complete = results.complete_scores(frame, metric, experiment=2)
    rows = []
    if complete.empty:
        return pd.DataFrame()
    for (backbone, rate), recipes in complete.groupby(["architecture", "lr_index"]):
        if 0.0 not in recipes.mixture.values:
            continue
        part = frame[frame.architecture.eq(backbone) & frame.lr_index.eq(rate)]
        cells = part.groupby(["dataset", "training_seed", "mixture"])[metric].mean().unstack()
        for mix in sorted(set(recipes.mixture) - {0.0}):
            paired = cells[mix] - cells[0.0]
            if paired.isna().any():
                continue
            gaps = paired.groupby(level="dataset").mean()
            if len(gaps) < 2:
                continue
            leave_one_out = (gaps.sum() - gaps) / (len(gaps) - 1)
            rows.append({"Model": BACKBONES[backbone], "Peak LR": RATES[backbone][rate],
                         "Credit fraction": mix, "Datasets": len(gaps), "Improved": int((gaps > 0).sum()),
                         "Mean difference": gaps.mean(), "Median difference": gaps.median(),
                         "Omit-one min": leave_one_out.min(), "Omit-one max": leave_one_out.max()})
    return pd.DataFrame(rows)


def video_transcoding_audit():
    """Pair each corrected pure-credit TabPFN-3 prediction score with its released fold."""
    from src.eval.ood import list_ood_datasets

    datasets = [entry.name for entry in list_ood_datasets("regression")]
    if "video_transcoding" not in datasets:
        return pd.DataFrame(), pd.DataFrame()
    frame = results.benchmark_frames("lgd", 2, domain="ood")
    if frame.empty:
        return pd.DataFrame(), pd.DataFrame()
    frame = frame.loc[frame.architecture.eq("tabpfn3") & frame.mixture.eq(1.)]
    path = paths.benchmark_dir(paths.REFERENCE, "ood") / "ood_results_reference_lgd_tabpfn3.csv"
    released = results.read_cells(path, datasets, identity="tabpfn3")
    if frame.empty or released is None:
        return pd.DataFrame(), pd.DataFrame()
    keys = ["dataset", "fold"]
    columns = ["r2", "rmse"]
    counts = [c for c in ("n_train", "n_test") if c in frame and c in released]
    paired = frame.merge(released[keys + columns + counts], on=keys, how="left",
                         suffixes=("", "_released"), validate="many_to_one")
    if not np.isfinite(paired[columns + ["r2_released", "rmse_released"]]).all().all():
        raise ValueError("The OOD case study requires finite paired model and released scores")
    if any(not paired[c].eq(paired[f"{c}_released"]).all() for c in counts):
        raise ValueError("Adapted and released results must score the same folds")
    paired["delta_r2"] = paired.r2 - paired.r2_released
    case = paired.loc[paired.dataset.eq("video_transcoding")].copy()
    if (case.rmse_released <= 0).any() or (case.rmse <= 0).any():
        raise ValueError("A logarithmic RMSE multiple requires positive errors on the case-study folds")
    case["rmse_multiple"] = case.rmse / case.rmse_released
    groups = ["learning_rate", "training_seed", "checkpoint_step"]
    rest = paired.loc[~paired.dataset.eq("video_transcoding")]
    other_datasets = rest.groupby([*groups, "dataset"]).delta_r2.mean()
    # The case retains all five individual folds; the comparison gives each other table equal weight.
    summary = case.groupby(groups).agg(video_r2=("r2", "mean"), lowest_fold_r2=("r2", "min"),
                                        released_video_r2=("r2_released", "mean"))
    summary["other_datasets"] = other_datasets.groupby(level=groups).size()
    summary["other_mean_delta_r2"] = other_datasets.groupby(level=groups).mean()
    return case, summary.reset_index()


def video_transcoding_errors(case):
    """Paired RMSE multiples preserve positive and negative R² events on a readable scale."""
    style.apply()
    fig, axes = plt.subplots(len(SEEDS), len(RATES["tabpfn3"]), sharex=True, sharey=True,
                             figsize=style.grid_figsize(2, 2, panel_ratio=.70))
    for row, seed in enumerate(SEEDS):
        for col, rate in enumerate(RATES["tabpfn3"]):
            ax = axes[row, col]
            selected = case.loc[case.training_seed.eq(seed) & case.learning_rate.eq(rate)]
            if not selected.empty:
                wide = selected.pivot(index="checkpoint_step", columns="fold", values="rmse_multiple").reindex(MILESTONES)
                ax.plot(MILESTONES, wide, color=style.MUTED, alpha=.58, linewidth=style.TRACE_LINE,
                        marker=".", markersize=style.CURVE_MARKER)
                ax.plot(MILESTONES, wide.median(axis=1), color=style.CREDIT, linewidth=style.EFFECT_LINE,
                        marker=style.RATE_MARKERS[col], markersize=style.CURVE_MARKER)
            ax.axhline(1., color=style.REFERENCE, linestyle="--")
            ax.set(xscale="log", yscale="log", title=f"Seed {seed}  ·  peak LR {rate:g}")
            ax.set_xticks(MILESTONES, ["125", "250", "500", "1k", "1.5k"])
            ax.xaxis.set_minor_locator(NullLocator())
            if row == len(SEEDS) - 1:
                ax.set_xlabel("Optimizer updates")
        axes[row, 0].set_ylabel("RMSE / released RMSE")
    for ax in axes.flat:
        ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1,)))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}×"))
    fig.suptitle("TabPFN-3 on video_transcoding  ·  100% credit continuation")
    style.legend_below(fig, [Line2D([], [], color=style.MUTED, label="Individual test fold"),
                             Line2D([], [], color=style.CREDIT, label="Median of five folds"),
                             Line2D([], [], color=style.REFERENCE, linestyle="--", label="Released model")],
                       ncol=3)
    return fig


def retention_coverage():
    """Count new Exp3 model checkpoints with complete scores in both domains."""
    keys = ["architecture", "treatment", "training_seed", "checkpoint_step"]
    rows = []
    for track in ("pd", "lgd"):
        scored = []
        for domain in ("credit", "ood"):
            frame = results.benchmark_frames(track, 3, domain=domain)
            part = frame if frame.empty else frame[frame.treatment.isin(RETENTION_RECIPES)]
            scored.append(set() if part.empty else set(part[keys].itertuples(index=False, name=None)))
        valid = scored[0] & scored[1]
        for backbone, label in BACKBONES.items():
            counts = {step: sum(arch == backbone and s == step for arch, _, _, s in valid)
                      for step in MILESTONES}
            rows.append({"Task": track.upper(), "Backbone": label,
                         "Planned per update": len(RETENTION_RECIPES) * len(SEEDS), **counts})
    return pd.DataFrame(rows)


def retention_ready(track, backbone, *, metric=None):
    """A final retention panel needs both domains, not just a finished credit suite."""
    metric = metric or ("roc_auc" if track == "pd" else "r2")
    for domain in ("credit", "ood"):
        frame = results.benchmark_frames(track, 3, domain=domain, final_only=True)
        if not frame.empty:
            frame = frame[frame.architecture.eq(backbone)]
        if results.paired_retention(frame, metric).empty:
            return False
    return True


def retention_coverage_map(coverage):
    """Scored new checkpoints per task, backbone and update; gaps are missing evaluations."""
    style.apply()
    fig, ax = plt.subplots(figsize=style.row_figsize(len(coverage), per_row=.33, base=.95))
    counts = coverage[list(MILESTONES)].to_numpy(dtype=float)
    planned = coverage["Planned per update"].to_numpy(dtype=float)
    shares = counts / planned[:, None]
    ax.imshow(shares, cmap=style.CMAP_SEQ, vmin=0, vmax=1, aspect="auto")
    for (i, j), share in np.ndenumerate(shares):
        ax.text(j, i, f"{int(counts[i, j])}/{int(planned[i])}", ha="center", va="center",
                fontsize=style.PANEL_TEXT, color=style.LIGHT_INK if share < .5 else style.INK)
    ax.set_xticks(range(len(MILESTONES)), [f"{s:,}" for s in MILESTONES])
    ax.set_yticks(range(len(coverage)), [f"{t} · {b}" for t, b in zip(coverage.Task, coverage.Backbone)])
    ax.set(xlabel="Optimizer updates", title="Checkpoints scored on credit and OOD")
    ax.grid(False)
    return fig


def _released_cells(track, backbone, domain):
    """The released model's validated folds on the datasets used by the continuation runs."""
    model = "tabiclv2" if backbone == "tabicl" else "tabpfn3"
    if domain == "credit":
        cfg = load(paths.config_path(f"Exp2_{track.upper()}"), allow_placeholders=True)
        datasets = cfg["eval"]["dev_datasets"] + cfg["eval"]["holdout_datasets"]
        path = paths.benchmark_dir(paths.REFERENCE, track) / f"results_reference_{track}_{model}.csv"
    else:
        from src.eval.ood import list_ood_datasets
        datasets = [d.name for d in list_ood_datasets("classification" if track == "pd" else "regression")]
        path = paths.benchmark_dir(paths.REFERENCE, "ood") / f"ood_results_reference_{track}_{model}.csv"
    return results.read_cells(path, datasets, identity=model) if datasets else None


def released_retention(track, backbone):
    """Final change from released weights for both full-CPT rates and all six recipes.

    Returns {domain: (cells, effects)}, or an empty dict unless every recipe has both seeds
    and complete folds in both domains.
    """
    from src.eval.comparisons import paired_prior_effects

    metric = "roc_auc" if track == "pd" else "r2"
    model = "tabiclv2" if backbone == "tabicl" else "tabpfn3"
    output = {}
    for domain in ("credit", "ood"):
        frame = results.benchmark_frames(track, 3, domain=domain, final_only=True)
        frame = frame if frame.empty else frame[frame.architecture.eq(backbone)]
        if results.paired_retention(frame, metric).empty:
            return {}
        released = _released_cells(track, backbone, domain)
        if released is None:
            return {}
        own = frame.assign(info_run_name=[f"exp3_{m}__s{s}" for m, s in zip(frame.treatment, frame.training_seed)])
        cells = pd.concat([own, released.assign(info_run_name="")], ignore_index=True)
        effects = paired_prior_effects(cells, metric, pairs={f"exp3_{m}": model for m in METHODS})
        output[domain] = (cells, effects.set_index("configuration").loc[[f"exp3_{m}" for m in METHODS]].reset_index())
    return output


def retention_from_released(track, backbone):
    """Adaptation and retention against the starting model, including both full-CPT rates."""
    from src.visualize.paper_plots import seed_differences

    measured = released_retention(track, backbone)
    if not measured:
        return campaign.availability("Changes from release need all recipes, both seeds and complete credit/OOD folds.")
    metric = "roc_auc" if track == "pd" else "r2"
    style.apply()
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=style.row_figsize(len(METHODS), per_row=.29, base=1.4))
    for (domain, (cells, effects)), ax in zip(measured.items(), axes):
        for i, (method, row) in enumerate(zip(METHODS, effects.itertuples())):
            color = style.METHOD_COLORS[method]
            ax.plot([row.ci_low, row.ci_high], [i, i], color=color, linewidth=style.EFFECT_LINE)
            ax.scatter(row.mean_difference, i, color=color, s=style.EFFECT_POINT, zorder=4)
            for j, (seed, value) in enumerate(seed_differences(cells, row.configuration, row.control, metric)):
                ax.scatter(value, i + (j - .5) * .44, color=style.MUTED, marker=style.SEED_MARKERS[seed],
                           s=style.SEED_POINT * .7, zorder=3)
        ax.axvline(0, color=style.REFERENCE, linestyle="--")
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.set(title=("Credit" if domain == "credit" else "Outside credit") + f", n={int(effects.datasets.iloc[0])}",
               xlabel=f"Δ {style.metric_label(metric)}, higher is better")
    axes[0].set_yticks(range(len(METHODS)), [
        f"Full CPT · LR {RATES[backbone][int(m == 'full_wd_lower')]:g}" if m in {"full_wd", "full_wd_lower"}
        else METHODS[m] for m in METHODS])
    axes[0].set_ylim(len(METHODS) - .5, -.5)
    fig.suptitle(f"{track.upper()} · {BACKBONES[backbone]} · change from released weights")
    style.legend_below(fig, [Line2D([], [], color=style.INK, marker="o", label="mean, 95% dataset interval")]
                       + [Line2D([], [], color=style.MUTED, linestyle="none", marker=style.SEED_MARKERS[s],
                                 label=f"seed {s}") for s in SEEDS], ncol=3)
    return fig


def retention_effects(track, backbone, *, metric=None):
    from src.visualize.paper_plots import seed_differences

    metric = metric or ("roc_auc" if track == "pd" else "r2")
    raw = {}
    for domain in ("credit", "ood"):
        frame = results.benchmark_frames(track, 3, domain=domain, final_only=True)
        if not frame.empty:
            frame = frame[frame.architecture.eq(backbone)]
        if results.paired_retention(frame, metric).empty:
            return campaign.availability("Final comparisons need six recipes and both full-CPT rates, "
                                         "with both seeds and complete credit/OOD folds.")
        raw[domain] = frame.assign(info_run_name=[f"exp3_{m}__s{s}" for m, s in
                                                   zip(frame.treatment, frame.training_seed)])
    style.apply()
    fig, axes = plt.subplots(2, 2, sharey="row", sharex="col",
                             figsize=style.grid_figsize(2, 2, panel_ratio=.95))
    methods = list(RETENTION_RECIPES)
    for panel, ax in enumerate(axes.flat):
        domain = ("credit", "ood")[panel % 2]
        baseline = ("full_wd", "full_wd_lower")[panel // 2]
        pairs = results.retention_pairs(baseline)
        frame = results.paired_retention(raw[domain], metric, baseline=baseline)
        for i, method in enumerate(methods):
            row = frame[frame.configuration.eq(f"exp3_{method}")].iloc[0]
            ax.plot([row.ci_low, row.ci_high], [i, i], color=style.METHOD_COLORS[method], linewidth=style.EFFECT_LINE)
            ax.scatter(row.mean_difference, i, color=style.METHOD_COLORS[method],
                       marker=style.METHOD_MARKERS[method], s=style.EFFECT_POINT, zorder=4)
            for j, (seed, value) in enumerate(seed_differences(raw[domain], f"exp3_{method}", pairs[f"exp3_{method}"], metric)):
                ax.scatter(value, i + (j - .5) * .52, color=style.MUTED,
                           marker=style.SEED_MARKERS[seed], s=style.SEED_POINT, zorder=3)
        ax.axvline(0, color=style.MUTED, linestyle=":")
        ax.set(title="Credit benchmark" if domain == "credit" else "Native OOD",
               xlabel=f"Δ {style.metric_label(metric)} · " + ("primary contrasts" if panel < 2 else "vs lower-rate full CPT"))
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        # Keep small ROC-AUC deltas explicit beside the learning-rate label.
        ax.ticklabel_format(axis="x", style="plain", useOffset=False)
        labels = [METHODS[m] for m in methods]
        if panel < 2:
            labels[1] = "L2-SP vs no decay"
        ax.set_yticks(range(len(methods)), labels)
    axes[0, 0].invert_yaxis()
    axes[1, 0].invert_yaxis()
    fig.suptitle(f"{track.upper()} · {BACKBONES[backbone]} · retention methods at {MAIN_STEPS:,} updates")
    style.legend_below(fig, [Line2D([], [], color=style.MUTED, linestyle="none",
        marker=style.SEED_MARKERS[s], label=f"paired seed {s}") for s in SEEDS], ncol=len(SEEDS))
    return fig


def checkpoint_summary(track, *, experiment=2):
    """Primary trajectories tabulated once per group, across registered updates."""
    lines = [f"Retained updates: {checkpoint_description()}; final {MAIN_STEPS:,} is primary.",
             f"Each point requires all {len(SEEDS)} training seeds and complete five-fold dataset cells.",
             "Each column is an optimizer update. A dash marks a missing paired evaluation."]
    metric = "roc_auc" if track == "pd" else "r2"
    for domain in ("credit", "ood"):
        frame = results.benchmark_frames(track, experiment, domain=domain)
        table = results.complete_scores(frame, metric, experiment=experiment)
        if not table.empty:
            keys = ["architecture", "treatment"]
            if experiment == 2:
                table["peak_lr"] = [RATES[a][i] for a, i in zip(table.architecture, table.lr_index)]
                keys = ["architecture", "peak_lr", "mixture"]
            table = table.pivot(index=keys, columns="checkpoint_step", values="mean").reindex(columns=MILESTONES)
        lines.append(f"{domain} / {style.metric_label(metric)}: " +
                     ("no complete seed/fold groups" if table.empty else "\n" + table.round(5).to_string(na_rep="—")))
    if track == "lgd":
        lines.append("OOD CRPS uses training-fold ranges. CRPS trajectories cover credit loss fractions only.")
    return "\n".join(lines)


def results_summary(track, *, ood_case_summary=None):
    """Exp2's final cell follows its A/B/C/D/E section order exactly."""
    from src.visualize import paper_plots as paper

    lines = ["A · COMPLETE SCORES AND COMPARISON CONTRACT",
             "All four mixtures and both fixed rates are reported; development scores select no settings.",
             campaign.continuation_recipe(track).to_string(index=False),
             f"Complete final credit table available: {paper.final_ready(track, 'exp2')}.",
             "\nB · CREDIT EFFECTS"]
    absolute = paper.score_table(track, "exp2")
    if not absolute.empty:
        lines.insert(-1, "Final credit scores (equal dataset weights):\n" + absolute.to_string(index=False))
    credit = paper.final_credit(track, "exp2")
    metrics = ("roc_auc", "log_loss", "brier") if track == "pd" else ("r2",)
    for reference in (False, True):
        lines.append("Comparator: released weights" if reference else "Comparator: matched 0% continuation")
        for metric in metrics:
            table = pd.DataFrame() if credit is None else paper._table(credit, metric, track, reference=reference)
            lines.append(style.metric_label(metric) + ": " + ("not completely benchmarked" if table.empty
                                                                else "\n" + table.to_string(index=False)))
    from src.visualize.evidence_plots import dataset_table, ood_spread_table
    if credit is not None:
        lines.append(f"Dataset-level change in {style.metric_label(metrics[0])} from matched 0% continuation:\n" +
                     dataset_table(track, "exp2").T.to_string())
    lines += ["\nC · CHECKPOINT TRAJECTORIES", checkpoint_summary(track),
              "\nD · NATIVE OOD", f"Complete final OOD table available: {paper.ood_ready(track, 'exp2')}."]
    from src.eval import analysis
    ood = analysis.load_ood_results(track, "exp2")
    for metric in (("roc_auc", "log_loss") if track == "pd" else ("r2",)):
        table = pd.DataFrame() if ood is None else paper._table(ood, metric, track)
        lines.append(style.metric_label(metric) + ": " + ("not completely benchmarked" if table.empty
                                                            else "\n" + table.to_string(index=False)))
    if ood is not None:
        metric = "roc_auc" if track == "pd" else "r2"
        lines.append(f"{style.metric_label(metric)} change from released weights:\n" +
                     paper._table(ood, metric, track, reference=True).to_string(index=False))
        lines.append(f"Spread of the {style.metric_label(metric)} change from released weights over OOD datasets:\n" +
                     ood_spread_table(track).to_string(index=False, float_format="{:.5g}".format))
    if track == "lgd":
        if ood_case_summary is not None and not ood_case_summary.empty:
            lines.append("Post-hoc video_transcoding diagnostic, 100% credit TabPFN-3. "
                         "Each row gives one seed and rate. Other-dataset differences compare with released weights.\n" +
                         ood_case_summary.to_string(index=False, float_format="{:.5g}".format))
        lines.append("\nE · DISTRIBUTIONAL ENDPOINTS")
        for metric in ("crps", "boundary_mass_abs_err"):
            table = pd.DataFrame() if credit is None else paper._table(credit, metric, track)
            lines.append(style.metric_label(metric) + ": " + ("not completely benchmarked" if table.empty
                                                                else "\n" + table.to_string(index=False)))
        lines.append("Credit LGD shares the [0,1] scale. Endpoint-mass agreement is aggregate, not conditional calibration.")
    lines += ["Dataset-bootstrap intervals are descriptive; seeds and folds are not extra datasets.",
              "Historical benchmark exposure remains disclosed; no rate, mixture or checkpoint is selected here."]
    return "\n".join(lines)


def retention_recipe():
    """Fixed settings are descriptive metadata, never selected from benchmark scores."""
    rows = []
    for backbone in BACKBONES:
        baselines = [r for r in expand_with_seeds(load(paths.config_path("Exp2_PD")))
                        if r["architecture"] == backbone and r["seed"] == SEEDS[0]
                        and retention_baseline(r)]
        methods = [r for r in expand_with_seeds(load(paths.config_path("Exp3_PD")))
                   if r["architecture"] == backbone and r["seed"] == SEEDS[0]]
        for run in [*[dict(b, method="full_wd" if b["lr_index"] == 0 else "full_wd_lower") for b in baselines], *methods]:
            t = run["train"]
            rows.append({"Backbone": BACKBONES[backbone], "Method": METHODS[run["method"]],
                         "Peak LR": f"{t['lr']:g}", "Weight decay": t["weight_decay"],
                         "L2-SP alpha": t.get("l2sp_alpha", 0.), "Updates": t["max_steps"]})
    return pd.DataFrame(rows)


def retention_summary(coverage=None):
    lines = ["A · REGISTERED DESIGN", f"Fixed 50% mixture; 48 new {MAIN_STEPS:,}-update runs plus 16 reused Exp2 controls.",
             "B · FIXED ADAPTATION RECIPES", retention_recipe().to_string(index=False),
             "No benchmark-driven learning-rate or adapter selection.",
             "C · CREDIT AND OOD RETENTION", "Paired final contrasts use the same training seeds and five-fold assignments."]
    if coverage is not None:
        lines.append("New model checkpoints scored on both credit and OOD at each update:\n" +
                     coverage.to_string(index=False))
    trajectories = []
    for track in ("pd", "lgd"):
        comparisons = {b: released_retention(track, b) for b in BACKBONES}
        for domain in ("credit", "ood"):
            frame = results.benchmark_frames(track, 3, domain=domain)
            for backbone in BACKBONES:
                part = frame[frame.architecture.eq(backbone)] if not frame.empty else frame
                metric = "roc_auc" if track == "pd" else "r2"
                scores = results.complete_scores(part, metric, experiment=3)
                final = part[part.checkpoint_step.eq(MAIN_STEPS)] if not part.empty else part
                effects = pd.concat([results.paired_retention(final, metric, baseline=b)
                                     for b in ("full_wd", "full_wd_lower")], ignore_index=True)
                name = f"{track.upper()} / {BACKBONES[backbone]} / {domain}"
                lines.append(name + ": " + ("final paired results not complete" if effects.empty
                                           else "\n" + effects.to_string(index=False)))
                released = comparisons[backbone].get(domain)
                if released is not None:
                    lines.append(name + " versus released weights:\n" + released[1].to_string(index=False))
                trajectories.append(name + ": " + ("no complete two-seed checkpoint groups" if scores.empty
                                    else "\n" + scores.to_string(index=False)))
    lines += ["D · ADAPTATION TRAJECTORIES", f"{len(MILESTONES)} retained checkpoints; incomplete seed/fold groups are withheld.",
              *trajectories, "Settings and primary endpoint are fixed in advance; both credit and OOD outcomes are reported. Historical benchmark exposure is disclosed."]
    return "\n".join(lines)
