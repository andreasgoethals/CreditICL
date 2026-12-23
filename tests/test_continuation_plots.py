"""Nonempty continuation figures use paired seeds and keep rates/backbones separate."""
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from src.experiments.design import MAIN_STEPS, MILESTONES
from src.visualize import continuation as c


def test_retention_coverage_counts_only_new_checkpoints_scored_in_both_domains(monkeypatch):
    frame = curve_cells(3).query("checkpoint_step == 1500")
    incomplete = frame[~((frame.treatment == "l2sp") & (frame.training_seed == 1))]
    monkeypatch.setattr(c.results, "benchmark_frames",
                        lambda *args, domain: frame if domain == "credit" else incomplete)
    table = c.retention_coverage()
    assert table[1500].tolist() == [11] * 4
    assert table[500].eq(0).all()
    assert table["Planned per update"].eq(12).all()


def test_ood_case_error_uses_the_matching_released_fold_and_keeps_the_tail(monkeypatch):
    from src.eval import ood

    # The two folds have different released RMSEs. A ratio of unpaired means would be wrong.
    ref = pd.DataFrame({"dataset": ["other", "other", "video_transcoding", "video_transcoding"],
                        "fold": [0, 1, 0, 1], "rmse": [.1, .2, .01, .02], "r2": [.8, .7, .99, .98]})
    measured = ref.assign(rmse=[.1, .2, .05, 1.], r2=[.6, .5, .8, -101.],
                          learning_rate=1e-5, architecture="tabpfn3", training_seed=0,
                          checkpoint_step=500, mixture=1.)
    monkeypatch.setattr(ood, "list_ood_datasets", lambda kind: [SimpleNamespace(name=n) for n in ref.dataset.unique()])
    monkeypatch.setattr(c.results, "benchmark_frames", lambda *args, **kwargs: measured)
    monkeypatch.setattr(c.results, "read_cells", lambda *args, **kwargs: ref.iloc[::-1])
    folds, summary = c.video_transcoding_audit()
    assert folds.rmse_multiple.tolist() == [5, 50]
    assert summary.iloc[0].lowest_fold_r2 == -101
    assert summary.iloc[0].other_mean_delta_r2 == pytest.approx(-.2)
    assert summary.iloc[0].other_datasets == 1
    fig = c.video_transcoding_errors(folds)
    try:
        assert all(ax.get_yscale() == "log" for ax in fig.axes)
        line = fig.axes[0].lines[2]
        assert line.get_ydata()[2] == 27.5
        assert np.isnan(line.get_ydata()[[0, 1, 3, 4]]).all()
    finally:
        plt.close(fig)


def curve_cells(experiment=2):
    rows = []
    for backbone in ("tabicl", "tabpfn3"):
        for lr in ((0, 1) if experiment == 2 else (0,)):
            for method in (0., .25, .5, 1.) if experiment == 2 else tuple(c.METHODS):
                for step in MILESTONES:
                    for seed in (0, 1):
                        for dataset in ("a", "b", "c"):
                            for fold in range(5):
                                rows.append(dict(architecture=backbone, lr_index=lr, mixture=method if experiment == 2 else .5,
                                    treatment=method if experiment == 3 else "full_wd", checkpoint_step=step,
                                    training_seed=seed, dataset=dataset, seed=0, fold=fold, model="crediticl", status="ok",
                                    info_checkpoint_step=step, roc_auc=.6+step/100000+seed/1000+lr*.01))
    return pd.DataFrame(rows)


@pytest.mark.parametrize("experiment", [2, 3])
def test_checkpoint_curves_show_fixed_rate_and_shared_released_reference(monkeypatch, experiment):
    monkeypatch.setattr(c.results, "benchmark_frames", lambda *a, **k: curve_cells(experiment))
    monkeypatch.setattr(c.results, "released_score", lambda *a: .67)
    fig = c.checkpoint_curves("pd", "tabicl", experiment=experiment)
    fig.canvas.draw()
    assert len(fig.axes) == (4 if experiment == 2 else 6)
    for ax in fig.axes:
        assert ax.get_xscale() == "log"
        assert len(ax.get_xticks(minor=True)) == 0
        assert len(ax.lines) == 5
        assert all(list(line.get_xdata()) == list(MILESTONES) for line in ax.lines[:-1])
        ticks = ax.get_xticklabels()
        assert [t.get_text() for t in ticks] == [f"{step:,}" for step in MILESTONES]
        boxes = [t.get_window_extent() for t in ticks]
        assert all(a.x1 < b.x0 for a, b in zip(boxes, boxes[1:]))
        assert all(line.get_path_effects() for line in ax.lines[:-1])
        assert not ax.lines[-1].get_path_effects()
    assert [ax.get_xlabel() for ax in fig.axes[-2:]] == ["Optimizer updates"] * 2
    assert not any(ax.get_xlabel() for ax in fig.axes[:-2])
    legend = fig.legends[0].get_window_extent()
    assert 0 <= legend.x0 < legend.x1 <= fig.bbox.width
    assert "Released weights (step 0)" in [t.get_text() for t in fig.legends[0].texts]
    plt.close(fig)


def test_retention_effects_require_all_methods_and_pair_reused_control(monkeypatch):
    frame = curve_cells(3)
    frame = frame[frame.checkpoint_step.eq(MAIN_STEPS)].copy()
    frame.loc[frame.treatment.eq("l2sp"), "roc_auc"] += .025
    monkeypatch.setattr(c.results, "benchmark_frames", lambda *a, **k: frame)
    fig = c.retention_effects("pd", "tabicl")
    fig.canvas.draw()
    assert len(fig.axes) == 4
    assert any(float(collection.get_offsets()[0, 0]) == pytest.approx(.025) for collection in fig.axes[0].collections)
    plt.close(fig)

    monkeypatch.setattr(c.results, "benchmark_frames", lambda *a, **k: frame[frame.treatment.ne("lora_low")])
    fig = c.retention_effects("pd", "tabicl")
    assert not fig.axes[0].has_data()
    plt.close(fig)


def test_historical_training_traces_do_not_create_empty_current_panels(monkeypatch):
    monkeypatch.setattr(c.training, "load_loss_logs", lambda *a: {
        "exp2_old_design__s0": pd.DataFrame({"step": [1], "train_loss": [.5]})})
    fig = c.training_curves("pd", "tabicl")
    assert len(fig.axes) == 1 and not fig.axes[0].has_data()
    assert any("current fixed-rate design" in t.get_text() for t in fig.axes[0].texts)
    plt.close(fig)


def test_retired_backbone_is_not_exported_as_an_empty_figure(monkeypatch):
    from src.utils.config import expand_with_seeds, load
    run = next(r for r in expand_with_seeds(load("config/Exp2_LGD.yaml"))
               if r["architecture"] == "tabicl")
    traces = {run["_run_name"]: pd.DataFrame({"step": [100], "train_loss": [1.]}),
              "exp2_lgd_old_tabpfn3__s0": pd.DataFrame({"step": [100], "train_loss": [1e40]})}
    monkeypatch.setattr(c.training, "load_loss_logs", lambda *a: traces)
    assert c.available_training_backbones("lgd") == ["tabicl"]


def test_extreme_finite_loss_is_retained_on_an_explicit_log_axis(monkeypatch):
    from src.utils.config import expand_with_seeds, load
    cfg = expand_with_seeds(load("config/Exp2_LGD.yaml"))
    runs = {r["_run_name"]: pd.DataFrame({"step": [100, 200, 300], "train_loss": [1., 1e139, 2.]})
            for r in cfg if r["architecture"] == "tabpfn3"}
    monkeypatch.setattr(c.training, "load_loss_logs", lambda *a: runs)
    fig = c.training_curves("lgd", "tabpfn3")
    try:
        assert all(ax.get_yscale() == "symlog" for ax in fig.axes)
        assert "symlog" in fig.axes[0].get_ylabel()
        assert max(max(line.get_ydata()) for line in fig.axes[0].lines) == 1e139
        fig.canvas.draw()
        ticks = fig.axes[0].get_yticklabels()
        boxes = [t.get_window_extent() for t in ticks if t.get_visible()]
        assert all(a.y1 < b.y0 for a, b in zip(boxes, boxes[1:]))
    finally:
        plt.close(fig)
    for invalid in (np.inf, np.nan):
        next(iter(runs.values())).loc[1, "train_loss"] = invalid
        with pytest.raises(ValueError, match="Non-finite recorded loss"):
            c.training_curves("lgd", "tabpfn3")


@pytest.mark.parametrize("missing", ["credit", "ood", None])
def test_retention_publication_waits_for_both_domains(monkeypatch, missing):
    frame = curve_cells(3).query("checkpoint_step == 1500")
    monkeypatch.setattr(c.results, "benchmark_frames", lambda *a, domain, **k:
                        frame[frame.treatment.ne("lora_high")] if domain == missing else frame)
    assert c.retention_ready("pd", "tabicl") is (missing is None)


def test_another_backbones_results_do_not_populate_an_empty_curve(monkeypatch):
    frame = curve_cells()
    monkeypatch.setattr(c.results, "benchmark_frames", lambda *a, **k: frame[frame.architecture.eq("tabicl")])
    fig = c.checkpoint_curves("pd", "tabpfn3")
    assert len(fig.axes) == 1 and not fig.axes[0].has_data()
    plt.close(fig)


def test_missing_milestones_and_incomplete_seed_pairs_break_the_curve(monkeypatch):
    frame = curve_cells()
    frame = frame[~frame.checkpoint_step.eq(500)]
    frame = frame[~(frame.checkpoint_step.eq(1000) & frame.training_seed.eq(1))]
    monkeypatch.setattr(c.results, "benchmark_frames", lambda *a, **k: frame)
    monkeypatch.setattr(c.results, "released_score", lambda *a: None)
    fig = c.checkpoint_curves("pd", "tabicl")
    try:
        for ax in fig.axes:
            for line in ax.lines:
                assert list(line.get_xdata()) == list(MILESTONES)
                assert np.isnan(line.get_ydata()[2:4]).all()
                assert np.isfinite(line.get_ydata()[[0, 1, 4]]).all()
    finally:
        plt.close(fig)


def test_one_endpoint_or_two_unmatched_groups_do_not_imply_a_trajectory(monkeypatch):
    frame = curve_cells()
    final = frame[frame.checkpoint_step.eq(MAIN_STEPS)]
    monkeypatch.setattr(c.results, "benchmark_frames", lambda *a, **k: final)
    assert not c.trajectory_ready("pd", "tabicl")
    disjoint = frame[(frame.lr_index.eq(0) & frame.checkpoint_step.eq(125)) |
                     (frame.lr_index.eq(1) & frame.checkpoint_step.eq(1500))]
    monkeypatch.setattr(c.results, "benchmark_frames", lambda *a, **k: disjoint)
    assert not c.trajectory_ready("pd", "tabicl")
    monkeypatch.setattr(c.results, "benchmark_frames", lambda *a, **k: frame)
    assert c.trajectory_ready("pd", "tabicl")


def test_reused_full_cpt_results_are_not_retention_intervention_evidence(monkeypatch):
    frame = curve_cells(3)
    baselines = frame[frame.treatment.isin(["full_wd", "full_wd_lower"])]
    monkeypatch.setattr(c.results, "benchmark_frames", lambda *a, **k: baselines)
    assert not c.trajectory_ready("pd", "tabicl", experiment=3)
    monkeypatch.setattr(c.results, "benchmark_frames", lambda *a, **k: frame)
    assert c.trajectory_ready("pd", "tabicl", experiment=3)


@pytest.mark.parametrize("experiment", [2, 3])
def test_crps_trajectories_keep_the_loss_fraction_scale(monkeypatch, experiment):
    requested = []
    def frames(*a, domain, **k):
        requested.append(domain)
        return curve_cells(experiment).assign(crps=.12)
    monkeypatch.setattr(c.results, "benchmark_frames", frames)
    monkeypatch.setattr(c.results, "released_score", lambda *a: .13)
    fig = c.checkpoint_curves("lgd", "tabicl", experiment=experiment, metric="crps")
    try:
        assert requested == ["credit"]
        assert len(fig.axes) == (2 if experiment == 2 else 3)
        assert "training-fold ranges" in c.trajectory_caption("lgd", "crps", experiment=experiment)
    finally:
        plt.close(fig)


def test_pending_domain_has_a_notice_and_no_unmatched_released_line(monkeypatch):
    monkeypatch.setattr(c.results, "benchmark_frames", lambda *a, domain, **k:
                        curve_cells() if domain == "credit" else pd.DataFrame())
    monkeypatch.setattr(c.results, "released_score", lambda *a: .67)
    fig = c.checkpoint_curves("pd", "tabicl")
    try:
        for ax in (fig.axes[1], fig.axes[3]):
            assert not ax.lines
            assert any("pending" in t.get_text() for t in ax.texts)
    finally:
        plt.close(fig)


def test_retention_lines_and_legend_repeat_method_identity_with_shapes(monkeypatch):
    monkeypatch.setattr(c.results, "benchmark_frames", lambda *a, **k: curve_cells(3))
    monkeypatch.setattr(c.results, "released_score", lambda *a: None)
    fig = c.checkpoint_curves("pd", "tabicl", experiment=3)
    try:
        for ax in fig.axes:
            assert len({line.get_marker() for line in ax.lines}) == 4
            assert len({line.get_linestyle() for line in ax.lines}) > 1
    finally:
        plt.close(fig)


@pytest.mark.parametrize("track", ["pd", "lgd"])
def test_exp2_printed_summary_matches_section_order_and_registered_checkpoint_contract(monkeypatch, track):
    from src.visualize import paper_plots as paper
    monkeypatch.setattr(paper, "final_ready", lambda *a: False)
    monkeypatch.setattr(paper, "final_credit", lambda *a: None)
    monkeypatch.setattr(paper, "ood_ready", lambda *a: False)
    monkeypatch.setattr(paper.analysis, "load_ood_results", lambda *a: None)
    monkeypatch.setattr(c.results, "benchmark_frames", lambda *a, **k: pd.DataFrame())
    text = c.results_summary(track)
    headings = [line[0] for line in text.splitlines() if len(line) > 3 and line[1:4] == " · "]
    assert headings == list("ABCDE" if track == "lgd" else "ABCD")
    assert all(f"{step:,}" in text for step in MILESTONES)
    assert f"all {len(c.SEEDS)} training seeds" in text
    assert "not completely benchmarked" in text


def test_notebook_descriptions_keep_exp1_and_continuation_seed_counts_distinct():
    import json
    from pathlib import Path

    from src.utils.config import expand_with_seeds, load
    for path in Path("notebooks").rglob("*.ipynb"):
        source = "\n".join("".join(cell["source"]) for cell in json.loads(path.read_text(encoding="utf-8"))["cells"])
        if path.name.startswith(("2.", "3.")):
            assert "three training seeds" not in source and "three complete seeds" not in source
            assert "four checkpoint" not in source.lower() and "96 total" not in source
        if path.name.startswith(("2.1", "2.2")):
            total = 2 * len(expand_with_seeds(load("config/Exp2_PD.yaml")))
            assert f"{total} total" in source
            assert "Five checkpoint evaluations" in source
        if path.name.startswith("1."):
            assert "choosing an Experiment 3 mixture" not in source


def test_rate_panels_use_the_same_vertical_scale_within_each_domain(monkeypatch):
    monkeypatch.setattr(c.results, "benchmark_frames", lambda *a, **k: curve_cells())
    monkeypatch.setattr(c.results, "released_score", lambda *a: .67)
    fig = c.checkpoint_curves("pd", "tabicl")
    try:
        fig.canvas.draw()
        assert fig.axes[0].get_ylim() == fig.axes[2].get_ylim()
        assert fig.axes[1].get_ylim() == fig.axes[3].get_ylim()
    finally:
        plt.close(fig)


def test_recipe_table_includes_both_reused_rate_decay_baselines():
    frame = c.retention_recipe()
    assert frame.groupby("Backbone").size().tolist() == [8, 8]
    rows = frame[frame.Method.eq(c.METHODS["full_wd"])].set_index("Backbone")
    for backbone, label in c.BACKBONES.items():
        assert float(rows.loc[label, "Peak LR"]) == c.RATES[backbone][0]
        assert rows.loc[label, "Weight decay"] == .01
        assert rows.loc[label, "Updates"] == MAIN_STEPS


def test_early_loss_trace_is_reported_before_any_monitoring_csv(monkeypatch):
    from src.visualize import campaign, training_plots
    monkeypatch.setattr(campaign, "provenance", lambda *a: "local fixture")
    monkeypatch.setattr(training_plots, "load_progress", lambda *a: {})
    monkeypatch.setattr(training_plots, "load_loss_logs", lambda *a: {
        "early_run": pd.DataFrame({"step": [100, 125], "train_loss": [.8, .7]})})
    text = campaign.training_summary("pd", "exp2")
    assert "early_run: 125 updates recorded" in text and "loss 0.7" in text
    assert "No downloaded monitoring CSVs" in text
    assert "Training health is unavailable" not in text


def test_dataset_sensitivity_preserves_pairing_and_reports_influence(monkeypatch):
    frame = curve_cells().query("checkpoint_step == 1500 and lr_index == 0 and architecture == 'tabicl'").copy()
    frame.loc[frame.mixture.eq(1) & frame.dataset.eq("c"), "roc_auc"] += .12
    frame = frame[~(frame.mixture.eq(.25) & frame.training_seed.eq(1))]
    monkeypatch.setattr(c.results, "benchmark_frames", lambda *a, **kw: frame)
    table = c.final_dataset_sensitivity("pd").set_index("Credit fraction")
    assert set(table.index) == {.5, 1.}
    row = table.loc[1.]
    assert row["Datasets"] == 3 and row["Improved"] == 1
    assert row["Mean difference"] == pytest.approx(.04)
    assert row["Median difference"] == pytest.approx(0)
    assert row["Omit-one min"] == pytest.approx(0)
    assert row["Omit-one max"] == pytest.approx(.06)


def test_loss_windows_count_repeated_events_within_a_run_once(monkeypatch):
    runs = c.expand_with_seeds(c.load(c.paths.config_path("Exp2_LGD"), allow_placeholders=True))
    pair = [r for r in runs if r["architecture"] == "tabpfn3" and r["prior"]["credit_fraction"] == 0][:2]
    traces = {r["_run_name"]: pd.DataFrame({"train_loss": values}) for r, values in
              zip(pair, ([1001., 1e13, .1], [2., 1000., 3.]))}
    monkeypatch.setattr(c.training, "load_loss_logs", lambda *a: traces)
    row = c.loss_window_table("lgd", 2).iloc[0]
    assert (row["Runs recorded"], row["Runs affected"], row["Windows"], row["Windows > 1,000"]) == (2, 1, 6, 2)
    assert row["Maximum window mean"] == 1e13


def test_plotting_dose_order_is_numeric_without_changing_append_only_run_ids():
    from src.utils.config import expand_with_seeds, load
    from src.visualize import training_plots
    assert training_plots._value_order("credit_fraction", {"cf=1", "cf=0.25", "cf=0.5", "cf=0", "cf=0.75"}) == [
        "cf=0", "cf=0.25", "cf=0.5", "cf=0.75", "cf=1"]
    runs = expand_with_seeds(load("config/Exp1_PD.yaml"))
    assert all(r["prior"]["credit_fraction"] == .25 for r in runs[9:12])
