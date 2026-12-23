"""Regression cases for archive recovery, training, comparisons and notebook reporting."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest


def test_restore_can_retry_same_destination_after_late_corruption(tmp_path):
    from src.utils import snapshot

    source = tmp_path / "source" / "experiment_2"
    source.mkdir(parents=True)
    (source / "scores.csv").write_bytes(b"score\n1\n")
    (source / "run.log").write_bytes(b"completed")
    batch, dest = tmp_path / "batch", tmp_path / "restored"
    snapshot.publish(source.parent, batch, revision="test")
    part = batch / "evidence.zip"
    good = part.read_bytes()
    part.write_bytes(good[:-1])
    with pytest.raises(ValueError, match="hash mismatch"):
        snapshot.verify(batch, dest)
    assert not dest.exists()
    part.write_bytes(good)
    assert snapshot.verify(batch, dest) == snapshot.inventory(dest)


def test_failed_notebook_batch_clears_captures(isolated_output, monkeypatch):
    from src.utils import run_notebooks as rn

    def execute(name, timeout):
        folder = rn.figures_dir(name)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / rn.STDOUT_FILE).write_text("partial")
        raise RuntimeError("interruption")

    monkeypatch.setattr(rn, "run_one", execute)
    with pytest.raises(RuntimeError, match="interruption"):
        rn.run_all(("a",), max_workers=1)
    assert not (rn.figures_dir("a") / rn.STDOUT_FILE).exists()


def test_literal_vector_sweeps_and_structural_blocks():
    from src.utils.config import sweep_axes

    for name in ("blobs_mean_sd", "rho_range", "betas"):
        values = [[0.2, 0.3], [0.4, 0.5]]
        assert sweep_axes({name: values}) == [(name, values)]
        assert not sweep_axes({name: values[0]})
    assert sweep_axes({"blocks": [{"mode": [1, 2]}]}) == [("blocks[0].mode", [1, 2])]


def test_constant_extrema_and_economic_endpoints_are_distinct():
    from src.utils.target_stats import summarise, target_stats
    from src.visualize.data_plots import summary_table

    stats = target_stats([0.3] * 100)
    assert stats["boundary_mass"] == summarise([stats])["boundary_mass_mean"] == 1
    ds = SimpleNamespace(
        y=[0.00001, 0.2, 0.3, 0.9], n_rows=4, n_features=1, cat_indices=[], X=np.ones((4, 1))
    )
    row = summary_table({"sample": ds}, "lgd").iloc[0]
    assert row["within 1e-4 of 0"] == row["boundary mass"] == 0.25
    assert row["within 1e-4 of 1"] == 0


def test_no_mixing_checkpoint_steps():
    from src.eval.comparisons import paired_prior_effects

    rows = [
        dict(
            status="ok",
            model="m",
            info_run_name=f"exp_credit_fraction={c}__s0",
            info_checkpoint_step=step,
            dataset="a",
            seed=0,
            fold=fold,
            r2=0.5,
        )
        for c in (0, 1)
        for step in (250, 500)
        for fold in range(5)
    ]
    with pytest.raises(ValueError, match="one checkpoint"):
        paired_prior_effects(pd.DataFrame(rows), "r2")


def test_capped_reference_cannot_hide_complete_ood(tmp_path, monkeypatch):
    from src.eval import analysis

    monkeypatch.setattr(analysis.paths, "benchmark_dir", lambda *a: tmp_path)
    for suffix in ("", "_ctx1024"):
        (tmp_path / f"ood_results_reference_pd_tabiclV2{suffix}.csv".lower()).touch()

    class Captured(Exception):
        pass

    def capture(files, protocol):
        assert [f.name for f in files] == ["ood_results_reference_pd_tabiclv2.csv"]
        raise Captured

    monkeypatch.setattr(analysis, "_read_frames", capture)
    with pytest.raises(Captured):
        analysis.load_ood_results("pd")


def test_multiclass_rare_class_and_balanced_binary_cap():
    from src.eval.baselines import _TFMBaseline
    from src.eval.protocol import cv_folds

    with pytest.raises(ValueError, match="per class"):
        cv_folds(np.repeat([0, 1, 2], [20, 20, 2]), "pd")
    model = SimpleNamespace(
        seed=42, max_context_rows=8, task="pd", report=SimpleNamespace(extra={})
    )
    X = np.arange(12)[:, None]
    x, y = _TFMBaseline._cap_context(model, X, np.array([0] * 2 + [1] * 10))
    assert len(set(x[:, 0])) == 8 and sum(y) == 6
    _, labels = _TFMBaseline._cap_context(model, X, np.arange(12) % 3)
    assert sorted(np.bincount(labels)) == [2, 3, 3]
    model.max_context_rows = 2
    with pytest.raises(ValueError, match="every class"):
        _TFMBaseline._cap_context(model, X, np.arange(12) % 3)


def test_cohort_variance_enters_gaussian_threshold():
    from statistics import NormalDist

    import torch

    from src.prior.rng import PriorRNG
    from src.prior.targets.mechanisms import pd_vasicek

    cfg = dict(base_rate_range=[0.02, 0.02], rho_range=[0.24, 0.24], systematic_sd=0.2)
    _, meta = pd_vasicek(PriorRNG(0), torch.arange(100.0), cfg, torch.linspace(-0.2, 0.2, 100))
    assert meta["threshold"] == pytest.approx(
        NormalDist().inv_cdf(0.02) * np.sqrt(0.76 + 0.24 * 0.2**2), abs=0.0001
    )


def test_pruning_with_only_explicit_milestones(tmp_path):
    from src.train.checkpoint import prune_checkpoints

    for step in (10, 20, 30, 40):
        (tmp_path / f"step-{step}.ckpt").touch()
    prune_checkpoints(tmp_path, save_perm_every=0, max_temp=1, keep_steps=(20,))
    assert sorted(p.name for p in tmp_path.iterdir()) == ["step-20.ckpt", "step-40.ckpt"]


def test_loss_plot_skips_empty_or_malformed_progress(monkeypatch):
    import matplotlib.pyplot as plt

    from src.visualize import training_plots as tp

    monkeypatch.setattr(tp, "load_loss_logs", lambda *a: {})
    monkeypatch.setattr(
        tp,
        "load_progress",
        lambda *a: {
            "exp1_pd__missing": pd.DataFrame({"step": [1]}),
            "exp1_pd__bad": pd.DataFrame({"step": [1], "train_loss": [np.nan]}),
        },
    )
    fig = tp.training_loss("pd")
    assert fig.axes
    plt.close(fig)


def test_zero_penalty_labels():
    from src.visualize.style import arm_name

    for value in ("0", "0p0", "0.0", "0e0"):
        assert "no L2-SP" in arm_name(f"exp2__l2sp_alpha={value}-lr=1em5")
    assert "no L2-SP" not in arm_name("exp2__l2sp_alpha=0p01-lr=1em5")


def test_private_features_do_not_enter_diagnostic_summary(monkeypatch):
    from src.data import dataset_registry
    from src.visualize.summaries import data_story_summary

    monkeypatch.setattr(dataset_registry, "is_proprietary", lambda d: d == "hidden")
    screen = pd.DataFrame(
        {
            "dataset": ["hidden", "public"],
            "feature": ["secret", "safe"],
            "|corr with target|": [1, 0.8],
        }
    )
    text = data_story_summary({}, screen, screen, screen)
    assert "secret" not in text and "safe" in text
