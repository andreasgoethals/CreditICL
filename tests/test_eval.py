"""The eval pipeline: metrics, the protocol (folds, validation threshold), and baseline plumbing."""

from __future__ import annotations

import pytest

pytest.importorskip("torch", reason="torch not installed — run: pip install -e '.[dev]'")

from pathlib import Path

import numpy as np

from src.eval.baselines import BASELINES, availability_report, build
from src.eval.metrics import (
    boundary_mass_error,
    expected_calibration_error,
    lgd_metrics,
    pd_metrics,
    pinball_loss,
    recall_at_top_k,
)
from src.eval.protocol import PROTOCOL, checkpoint_steps, cv_folds, f1_optimal_threshold, validation_split
from src.eval.runner import check_split

ROOT = Path(__file__).resolve().parents[1]

# --- metrics: LGD ------------------------------------------------------------


def test_perfect_prediction_gives_r2_one():
    y = np.linspace(0, 1, 100)
    m = lgd_metrics(y, y.copy())
    assert m["r2"] == pytest.approx(1.0)
    assert m["rmse"] == pytest.approx(0.0)


def test_r2_can_go_negative():
    """A model worse than the mean must report negative R^2, not a clipped zero.
    On low-signal credit data that genuinely happens and it is informative."""
    y = np.array([0.0, 0.5, 1.0, 0.2])
    m = lgd_metrics(y, np.array([1.0, 0.0, 0.0, 1.0]))
    assert m["r2"] < 0


def test_boundary_mass_error_detects_the_real_failure():
    """Predictive distributions with no boundary support miss observed zero mass."""
    y_true = np.concatenate([np.zeros(20), np.linspace(0.1, 0.9, 80)])
    y_pred = np.linspace(0.1, 0.9, 100)  # never predicts exactly 0
    e = boundary_mass_error(y_true, np.tile(y_pred[:, None], (1, 3)), np.array([.1, .5, .9]))
    assert e["true_mass_at_0"] == pytest.approx(0.2)
    assert e["pred_mass_at_0"] == pytest.approx(0.0)
    assert e["boundary_mass_err_0"] == pytest.approx(-0.2)
    assert e["boundary_mass_abs_err"] == pytest.approx(0.2)


def test_pinball_zero_when_quantiles_are_the_truth():
    y = np.zeros(10)
    q = np.zeros((10, 5))
    assert pinball_loss(y, q, np.linspace(0.1, 0.9, 5)) == pytest.approx(0.0)


def test_out_of_unit_predictions_are_reported():
    m = lgd_metrics(np.array([0.5, 0.5]), np.array([-0.3, 1.4]))
    assert m["pred_out_of_unit"] == pytest.approx(1.0)


def test_decoding_rule_is_recorded():
    """A point prediction from a two-humped distribution depends entirely on the
    decoding rule, so the number is meaningless without it."""
    m = lgd_metrics(np.array([0.2, 0.8]), np.array([0.3, 0.7]), decoding="median")
    assert m["decoding"] == "median"


# --- metrics: PD -------------------------------------------------------------


def test_pd_reports_the_majority_baseline_next_to_accuracy():
    """At a 7% base rate, 0.93 accuracy is what predicting nothing scores. The two
    numbers must appear together or accuracy actively misleads."""
    y = np.zeros(100)
    y[:7] = 1
    m = pd_metrics(y, np.full(100, 0.07))
    assert m["base_rate"] == pytest.approx(0.07)
    assert m["majority_class_accuracy"] == pytest.approx(0.93)


def test_perfect_ranking_gives_auc_one():
    y = np.array([0, 0, 1, 1])
    m = pd_metrics(y, np.array([0.1, 0.2, 0.8, 0.9]))
    assert m["roc_auc"] == pytest.approx(1.0)


def test_ece_small_for_a_calibrated_model():
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 1, 20000)
    y = (rng.uniform(0, 1, 20000) < p).astype(float)
    assert expected_calibration_error(y, p) < 0.02


def test_ece_large_for_an_overconfident_model():
    y = np.zeros(1000)
    y[:100] = 1  # 10% base rate
    assert expected_calibration_error(y, np.full(1000, 0.9)) > 0.5


def test_recall_at_top_k():
    y = np.zeros(100)
    y[:10] = 1
    p = np.concatenate([np.linspace(0.9, 0.8, 10), np.zeros(90)])
    assert recall_at_top_k(y, p, 0.10) == pytest.approx(1.0)


def test_pr_auc_lift_is_relative_to_the_base_rate():
    y = np.zeros(200)
    y[:20] = 1
    m = pd_metrics(y, np.concatenate([np.full(20, 0.9), np.full(180, 0.1)]))
    assert m["pr_auc_lift"] > 1.0


def test_log_loss_baseline_is_reported():
    """Predicting the base rate for everyone is the floor. Without it you cannot
    tell whether a log-loss is good or worse than knowing nothing."""
    y = np.zeros(1000)
    y[:100] = 1
    m = pd_metrics(y, np.full(1000, 0.1))
    assert m["log_loss"] == pytest.approx(m["log_loss_base_rate"], abs=1e-6)


# --- splits ------------------------------------------------------------------


def test_folds_score_every_row_exactly_once():
    y = np.random.default_rng(0).random(103)
    folds = cv_folds(y, "lgd")
    assert len(folds) == 5
    tested = np.concatenate([te for _, te in folds])
    assert sorted(tested.tolist()) == list(range(103)), "each row is in exactly one test fold"
    for tr, te in folds:
        assert not set(tr) & set(te)


def test_folds_are_deterministic_and_shared_by_every_model():
    y = (np.random.default_rng(1).random(500) < 0.2).astype(float)
    a, b = cv_folds(y, "pd", seed=7), cv_folds(y, "pd", seed=7)
    assert all(np.array_equal(x[1], z[1]) for x, z in zip(a, b))


def test_stratified_folds_keep_defaults_in_every_fold():
    """Otherwise an imbalanced dataset can land a test fold with zero positives,
    which makes ROC-AUC undefined and wastes the run."""
    y = np.zeros(500)
    y[:15] = 1  # 3% positives
    for tr, te in cv_folds(y, "pd"):
        assert y[te].sum() == 3 and y[tr].sum() == 12


def test_the_validation_split_is_inside_the_training_pool_and_stratified():
    y = np.zeros(400)
    y[:40] = 1
    fit, val = validation_split(y, "pd")
    assert not set(fit) & set(val) and len(fit) + len(val) == 400
    assert y[val].sum() == 8, "20 % of the pool, with the pool's default rate"


def test_the_threshold_maximises_f1():
    y = np.array([0, 0, 0, 0, 1, 1, 0, 1])
    p = np.array([0.1, 0.2, 0.3, 0.4, 0.45, 0.6, 0.7, 0.9])
    thr, f1 = f1_optimal_threshold(y, p)
    best = max(
        (2 * ((p >= t) & (y == 1)).sum() / ((p >= t).sum() + (y == 1).sum()), t) for t in np.unique(p)
    )
    assert f1 == pytest.approx(best[0]) and thr == pytest.approx(best[1])


def test_every_saved_checkpoint_is_scored_final_first():
    cfg = {"train": {"max_steps": 12500, "save_perm_every": 2500}}
    assert checkpoint_steps(cfg) == [12500, 2500, 5000, 7500, 10000]
    assert checkpoint_steps({"train": {"max_steps": 600, "save_perm_every": 0}}) == [600]


def test_temporal_split_refuses_rather_than_faking_it():
    """Silently falling back to random would report a temporal result that was not
    temporal, which is worse than an error."""
    with pytest.raises(NotImplementedError, match="date column"):
        check_split("temporal")


def test_a_pd_fold_tunes_its_threshold_on_validation_and_reports_everything():
    """The protocol end to end on the linear floor: a validation-tuned threshold, the tuned
    hard-label family beside every threshold-free metric, and the whole pool as training set."""
    from src.eval.runner import score_fold

    rng = np.random.default_rng(0)
    X = rng.normal(size=(600, 4))
    y = (X[:, 0] + rng.normal(scale=1.0, size=600) > 1.0).astype(float)
    out = score_fold("pd", "linear", X[:480], y[:480], X[480:], y[480:], [], seed=0, fold=0)
    for key in ("roc_auc", "brier", "log_loss", "ece", "f1_tuned", "precision_tuned", "recall_tuned",
                "mcc_tuned", "threshold_tuned", "val_f1", "n_val"):
        assert key in out, key
    assert out["n_train_used"] == 480, "the refit uses the WHOLE training pool"
    assert out["n_val"] == 96
    assert 0.0 < out["threshold_tuned"] < 1.0


def test_a_dataset_is_scored_fold_by_fold_with_every_row_once(monkeypatch):
    from types import SimpleNamespace

    from src.eval import runner

    rng = np.random.default_rng(1)
    X = rng.normal(size=(250, 3))
    y = np.clip(0.5 + 0.2 * X[:, 0] + rng.normal(scale=0.1, size=250), 0, 1)
    ds = SimpleNamespace(X=X, y=y, n_rows=250, n_features=3, cat_indices=[])
    monkeypatch.setattr(runner, "load_processed", lambda task, name: ds)
    rows = runner.evaluate_dataset("lgd", "toy", ["linear"], 0)
    assert [r["fold"] for r in rows] == [0, 1, 2, 3, 4]
    assert all(r["status"] == "ok" and r["protocol"] == PROTOCOL for r in rows)
    assert sum(r["n_test"] for r in rows) == 250


# --- baselines ---------------------------------------------------------------


def test_all_baselines_registered():
    # Evaluation entry points may already have registered the optional checkpoint adapter.
    external = {"linear", "catboost", "tabpfn3", "tabiclv2"}
    assert set(BASELINES) - {"crediticl"} == external
    if "crediticl" in BASELINES:
        from src.eval.crediticl_baseline import CreditICLBaseline

        assert BASELINES["crediticl"] is CreditICLBaseline


def test_availability_report_explains_every_absence():
    for name, (ok, err) in availability_report().items():
        assert isinstance(ok, bool)
        assert ok or isinstance(err, str), f"{name}: unavailable must say why"


def test_linear_baseline_fits_and_clips_lgd():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 4))
    y = np.clip(0.5 + 0.3 * X[:, 0], 0, 1)
    m = build("linear", "lgd", seed=0)
    m.fit(X, y, [])
    p = m.predict(X)
    assert p.shape == (200,)
    assert p.min() >= 0.0 and p.max() <= 1.0, "LGD is a fraction; predictions must be clipped"


def test_logistic_baseline_returns_probabilities():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 4))
    y = (X[:, 0] > 0).astype(float)
    m = build("linear", "pd", seed=0)
    m.fit(X, y, [])
    p = m.predict(X)
    assert p.min() >= 0.0 and p.max() <= 1.0
    assert m.name == "logistic", "the PD variant renames itself so results are clear"


def test_baseline_handles_nans():
    """Credit data is full of them and several models cannot take NaN."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 4))
    X[::10, 0] = np.nan
    y = np.clip(rng.uniform(size=200), 0, 1)
    m = build("linear", "lgd", seed=0)
    m.fit(X, y, [])
    assert np.isfinite(m.predict(X)).all()


def test_imputation_uses_train_statistics_only():
    """Imputing from the test set is leakage. Verified by checking the stored
    statistic comes from the fitted data, not the data being predicted."""
    X_train = np.array([[1.0], [2.0], [3.0]])
    X_test = np.array([[np.nan]])
    m = build("linear", "lgd", seed=0)
    m.fit(X_train, np.array([0.1, 0.2, 0.3]), [])
    filled, _ = m._impute(X_test, m._impute_stats)
    assert filled[0, 0] == pytest.approx(2.0), "should use the TRAIN median"


def test_the_foundation_models_get_the_whole_training_pool():
    """Protocol 3: no row cap. Until 28-09-2026 TabPFN-3 and TabICLv2 saw at most 10,000 rows."""
    from src.eval.baselines import TFM_MAX_TRAIN_ROWS, _TFMBaseline

    assert TFM_MAX_TRAIN_ROWS is None

    class Dummy(_TFMBaseline):
        name = "dummy"

        def _fit(self, X, y, cat_indices):
            self.seen = X.shape

        def _predict(self, X):
            return np.zeros(X.shape[0])

    n = 25_000
    rep = Dummy(task="lgd", seed=0).fit(np.zeros((n, 3), dtype=np.float32), np.zeros(n, dtype=np.float32), [])
    assert rep.subsampled is False and rep.n_train_used == n


def test_a_debug_row_cap_is_stratified_for_pd_and_recorded(monkeypatch):
    """The cap survives as a debug hook; when used, a uniform draw from a 3%-positive dataset
    must not lose the positives, and the subsample is recorded."""
    from src.eval import baselines
    from src.eval.baselines import _TFMBaseline

    monkeypatch.setattr(baselines, "TFM_MAX_TRAIN_ROWS", 10_000)

    class Dummy(_TFMBaseline):
        name = "dummy"

        def _fit(self, X, y, cat_indices):
            self.y_seen = y

        def _predict(self, X):
            return np.zeros(X.shape[0])

    n = 30_000
    y = np.zeros(n, dtype=np.float32)
    y[: int(0.03 * n)] = 1.0
    m = Dummy(task="pd", seed=0)
    rep = m.fit(np.zeros((n, 3), dtype=np.float32), y, [])
    assert rep.subsampled is True and rep.n_train_used == 10_000
    assert rep.extra["subsample_strategy"] == "stratified"
    assert m.y_seen.sum() > 0, "positives must survive the subsample"


def test_tfm_wrapper_keeps_all_features_and_records_width():
    from src.eval.baselines import _TFMBaseline

    class Dummy(_TFMBaseline):
        name = "dummy"

        def _fit(self, X, y, cat_indices):
            self.n_seen = X.shape[1]
            assert cat_indices == [120, 299]

        def _predict(self, X):
            assert X.shape[1] == self.n_seen
            return np.zeros(X.shape[0])

    rng = np.random.default_rng(0)
    X = rng.normal(size=(100, 300)).astype(np.float32)
    y = np.zeros(100, dtype=np.float32)
    m = Dummy(task="lgd", seed=0)
    rep = m.fit(X, y, [120, 299])
    assert m.n_seen == rep.n_features == 300
    assert "features_capped_from" not in rep.extra
    assert m.predict(X).shape == (100,)


# -- one evaluation harness, shared by all three experiments -------------------


def test_our_own_checkpoints_are_scorable_like_any_other_model(monkeypatch):
    """The gap this closed: for a while nothing could score a checkpoint WE produced, so a
    finished run had no number attached to it. `CreditICLBaseline` puts our models in the same
    registry as CatBoost and TabPFN, which is what makes the comparison a single table."""
    from src.eval.baselines import BASELINES
    from src.eval.crediticl_baseline import register

    monkeypatch.setitem(BASELINES, "crediticl", None)
    register()
    assert BASELINES["crediticl"] is not None, "our own models must be a registered baseline"


def test_the_same_metrics_are_used_by_every_experiment():
    """Three experiments whose numbers are computed differently cannot be compared, and the
    whole point of Exp2 vs Exp3 is a comparison."""
    from src.utils.config import load

    # Metrics are computed centrally by the runner. The former YAML `metrics`
    # list was ignored and did not describe all the scores actually returned.
    for track in ("LGD", "PD"):
        for exp in ("Exp0", "Exp1", "Exp2", "Exp3"):
            evaluation = load(f"config/{exp}_{track}.yaml", allow_placeholders=True)["eval"]
            assert "metrics" not in evaluation, "do not reintroduce a non-functional metric override"
    from src.eval import runner, metrics
    assert runner.pd_metrics is metrics.pd_metrics
    assert runner.lgd_metrics is metrics.lgd_metrics


def test_the_same_dev_holdout_split_is_used_by_every_experiment():
    """A different split per experiment would let Exp2 look better than Exp3 purely by being
    scored on easier datasets."""
    from src.utils.config import load

    for track in ("LGD", "PD"):
        splits = {
            exp: (
                tuple(load(f"config/{exp}_{track}.yaml", allow_placeholders=True)["eval"]["dev_datasets"]),
                tuple(load(f"config/{exp}_{track}.yaml", allow_placeholders=True)["eval"]["holdout_datasets"]),
            )
            for exp in ("Exp1", "Exp2", "Exp3")
        }
        assert len(set(splits.values())) == 1, f"{track}: split differs between experiments"


def test_out_of_domain_is_measured_during_training_not_only_at_the_end():
    """A prior that helps credit by destroying generality must be visible while the run is
    still going, not discovered afterwards. `progress.n_ood` is what makes the OOD suites part
    of the training curve rather than a final afterthought."""
    from src.utils.config import load

    for exp in ("Exp1", "Exp2", "Exp3"):
        for track in ("LGD", "PD"):
            progress = load(f"config/{exp}_{track}.yaml", allow_placeholders=True)["progress"]
            assert progress["every_datasets"] > 0, f"{exp}_{track}: no progress curve"
            assert progress["n_ood"] > 0, f"{exp}_{track}: out-of-domain not scored during training"
            assert progress["n_datasets"] > 0, f"{exp}_{track}: credit data not scored during training"


def test_the_progress_tracker_records_both_credit_and_out_of_domain():
    """Both halves in one CSV, so the trade-off is one plot rather than a join."""
    import inspect

    from src.train import progress

    source = inspect.getsource(progress)
    assert "_ood_datasets" in source and "list_ood_datasets" in source
    assert "n_ood" in source


def test_nan_predictions_are_not_reported_as_constant_predictions():
    """`np.var` of an all-NaN array is NaN, which fails `> EPS` and lands in the CONSTANT
    branch — so a numerical blow-up was reported as a modelling quirk. Three out-of-domain
    datasets did exactly this on 14-08-2026."""
    import numpy as np

    from src.eval.metrics import lgd_metrics

    y_true = np.linspace(0.0, 1.0, 50)
    broken = lgd_metrics(y_true, np.full(50, np.nan))
    assert broken["pred_nonfinite_frac"] == 1.0
    assert broken.get("nan_predictions") == 1.0
    assert "constant_prediction" not in broken, "a NaN prediction is not a constant one"

    # a genuinely constant prediction still reports as constant, and as finite
    const = lgd_metrics(y_true, np.full(50, 0.3))
    assert const.get("constant_prediction") == 1.0
    assert const["pred_nonfinite_frac"] == 0.0
    assert "nan_predictions" not in const

    # and an ordinary prediction flags neither
    ok = lgd_metrics(y_true, y_true * 0.8 + 0.05)
    assert ok["pred_nonfinite_frac"] == 0.0
    assert "nan_predictions" not in ok and "constant_prediction" not in ok


def test_checkpoint_resolution_refuses_to_guess_between_arms(tmp_path):
    """Auto-discovery must not pick an arbitrary arm of a 96-run sweep: the number it
    produced would look exactly like a result."""
    from src.eval.crediticl_baseline import resolve_our_checkpoint

    for arm in ("exp1_lgd__credit_fraction=0__s0", "exp1_lgd__credit_fraction=0p3__s0"):
        d = tmp_path / arm / "checkpoints"
        d.mkdir(parents=True)
        (d / "step-1500.ckpt").write_bytes(b"")

    assert resolve_our_checkpoint(None, "lgd", root=tmp_path) is None, "must refuse two arms"
    assert resolve_our_checkpoint(None, "pd", root=tmp_path) is None, "no pd checkpoint exists"

    # an explicit path always wins, and a missing one is refused rather than invented
    explicit = tmp_path / "exp1_lgd__credit_fraction=0__s0" / "checkpoints" / "step-1500.ckpt"
    assert resolve_our_checkpoint(explicit, "lgd", root=tmp_path) == explicit
    assert resolve_our_checkpoint(tmp_path / "nope.ckpt", "lgd", root=tmp_path) is None


@pytest.mark.parametrize("task,architecture", [("pd", "nanotabicl"), ("lgd", "nanotabicl")])
def test_checkpoint_round_trip_uses_the_architecture_that_saved_it(tmp_path, task, architecture):
    """A checkpoint must load back into whatever architecture wrote it.

    `load_our_checkpoint` hard-coded `NanoTabICLv2`. That was correct only while training also
    used Nano; once training moved to upstream `TabICL`, every parameter name mismatched and
    every `crediticl` cell in both evaluations died with "does not match the architecture in
    its own config" — after the training had already finished. The round trip is the only
    thing that catches it, because each half works perfectly on its own.

    Parametrised on `nanotabicl` because it needs nothing installed; the `tabicl` case is
    covered by `test_tabicl_round_trip` below when the package is present.
    """
    import torch

    from src.eval.crediticl_baseline import load_our_checkpoint
    from src.train.loop import Trainer

    small = {"embed_dim": 32, "col_num_blocks": 1, "row_num_blocks": 1, "icl_num_blocks": 1,
             "col_nhead": 2, "row_nhead": 2, "icl_nhead": 2}
    cfg = {"task": task, "architecture": architecture, "model": small,
           "train": {"num_quantiles": 17}, "prior": {"n_classes": 2}}
    trainer = Trainer.__new__(Trainer)
    trainer.cfg, trainer.regression, trainer.num_quantiles = cfg, task == "lgd", 17
    trainer.task = task
    model = trainer._build_model()

    ckpt = tmp_path / "step-10.ckpt"
    torch.save({"step": 10, "config": cfg, "model": model.state_dict()}, ckpt)

    loaded, meta = load_our_checkpoint(ckpt, "cpu")   # raises on any key mismatch
    assert meta["architecture"] == architecture
    assert meta["task"] == task
    assert meta["regression"] is (task == "lgd")
    # the weights really arrived, not just the shapes
    a = dict(model.state_dict())
    b = dict(loaded.state_dict())
    assert set(a) == set(b) and a, "state dicts must have identical keys"
    for k in list(a)[:20]:
        assert torch.equal(a[k].cpu(), b[k].cpu()), f"{k} changed across the round trip"


@pytest.mark.parametrize("task", ["pd", "lgd"])
def test_tabicl_round_trip(tmp_path, task):
    """The architecture every real config uses — the exact case that broke on the cluster.

    The save side calls the actual production builder: a copied implementation previously
    forced two classes on BOTH sides and concealed the real trainer's ten-class mismatch.
    """
    import torch

    from src.eval.crediticl_baseline import load_our_checkpoint
    from src.models.architecture import is_available
    from src.train.loop import Trainer

    if not is_available("tabicl"):
        pytest.skip("upstream tabicl not installed here")

    cfg = {"task": task, "architecture": "tabicl", "model": {},
           "train": {"num_quantiles": 999}, "prior": {"n_classes": 2}}

    trainer = Trainer.__new__(Trainer)
    trainer.cfg, trainer.regression, trainer.num_quantiles = cfg, task == "lgd", 999
    trainer.task = task
    model = trainer._build_model()

    ckpt = tmp_path / "step-1500.ckpt"
    torch.save({"step": 1500, "config": cfg, "model": model.state_dict()}, ckpt)

    loaded, meta = load_our_checkpoint(ckpt, "cpu")   # raises on ANY key or shape mismatch
    assert meta["architecture"] == "tabicl"
    assert set(loaded.state_dict()) == set(model.state_dict())


def test_pd_head_is_tabiclv2s_own_ten_class_head():
    """The architecture is TabICLv2's, unchanged — so the PD head is TEN wide, not two.

    Every classifier stage script in the pinned dump passes `--max_classes 10`, and upstream's
    `_compute_batch_loss` slices `logits[..., :n_classes]` before cross-entropy: the head width
    is architecture, the class count is data. Building a 2-wide head made a
    27,538,938-parameter model where TabICLv2's is 27,552,258 — a DIFFERENT NETWORK, which
    voids the project's central claim to be testing only the prior, and left Exp2 unable to
    warm-start (4 head tensors mismatched on shape).
    """
    from src.models.architecture import build_model, is_available

    if not is_available("tabicl"):
        pytest.skip("upstream tabicl not installed here")

    n = sum(p.numel() for p in build_model("pd", architecture="tabicl").parameters())
    assert n == 27_552_258, (
        f"the PD model has {n:,} parameters; TabICLv2's classifier has 27,552,258. "
        f"27,538,938 means max_classes=2 has crept back in."
    )
    assert build_model("pd", architecture="tabicl").max_classes == 10


def test_trainer_does_not_narrow_the_head_to_the_priors_class_count():
    """`Trainer._build_model` used to do `mcfg.setdefault("max_classes", prior.n_classes)`.

    That silently made the architecture a function of the prior — the one thing this project
    varies — so an architecture difference could masquerade as a prior effect.
    """
    src = (ROOT / "src" / "train" / "loop.py").read_text(encoding="utf-8")
    assert 'setdefault("max_classes"' not in src, (
        "max_classes must not be set from the config: it is TabICLv2's architecture, fixed"
    )


def test_forward_width_follows_the_data_not_the_head():
    """MEASURED, because it decides whether the logit slice matters.

    `TabICL.forward` returns exactly the classes present in `y_train`, not `max_classes`: a
    10-wide head with binary y returns 2 columns, with 5 classes it returns 5. So the
    `logits[..., :n_classes]` slice — which upstream also does — is a NO-OP here, and there
    was never any probability mass leaking to classes the data does not contain.

    The slice stays because upstream keeps it and it costs nothing. This test is what makes
    that a measured statement rather than an assumption, and it will fail loudly if the
    convention ever changes.
    """
    import torch

    from src.models.architecture import build_model, is_available

    if not is_available("tabicl"):
        pytest.skip("upstream tabicl not installed here")

    torch.manual_seed(0)
    model = build_model("pd", architecture="tabicl").eval()
    assert model.max_classes == 10

    X = torch.randn(1, 300, 8)
    for k in (2, 3, 5):
        y = torch.randint(0, k, (1, 200)).float()
        with torch.no_grad():
            out = model(X, y)
        assert out.shape[-1] == k, (
            f"forward returned {out.shape[-1]} columns for {k} classes. If this is now "
            f"{model.max_classes}, the slice in Trainer._loss_for is load-bearing again."
        )


def test_the_classification_loss_runs_over_every_logit_as_upstream_does():
    """Upstream's `run_micro_batch` takes the cross-entropy over all `max_classes` logits the
    training-mode head returns; slicing to the classes present (as we did until 28-09-2026)
    trains a different objective. `tests/test_equivalence.py` checks the losses bit for bit."""
    src = (ROOT / "src" / "train" / "loop.py").read_text(encoding="utf-8")
    assert "flat = pred.flatten(end_dim=-2)" in src
    assert "pred[..., :n_classes]" not in src


def test_evaluation_row_cap_is_a_random_subsample_and_is_recorded():
    """Four debug arms died with OUT_OF_MEMORY once preprocessing succeeded: the 14 PD
    datasets are 2.4 GB and `0014.algorithmwatch` alone is 1.8 GB, which the loop then splits
    and imputes into several more copies.

    Two things must hold. The cap is a SEEDED RANDOM subsample, never the head — taking the
    head of a sorted file once misread a base rate as 49.5% against a true 37.8%. And it is
    recorded in the row, so a capped number can never be mistaken for a full-data one.
    """
    src = (ROOT / "src" / "eval" / "runner.py").read_text(encoding="utf-8")
    cap = src[src.index("if max_rows is not None"):]
    cap = cap[: cap.index("return X, y")]
    assert "default_rng(seed).choice" in cap, "must be a seeded random subsample"
    assert "[:max_rows]" not in cap, "must not take the head"
    assert 'info["row_cap"]' in cap and 'info["n_rows_full"]' in cap, "the cap must be recorded"

    # capping happens BEFORE the split, or a full-size copy is made anyway and the OOM stands
    body = src[src.index("def evaluate_dataset("):]
    assert body.index("load_arrays(") < body.index("cv_folds(")


def test_a_real_result_is_uncapped_by_default():
    """`max_rows=None` must stay the default: a capped evaluation is a plumbing test."""
    from src.eval.runner import EvalConfig

    assert EvalConfig(task="pd").max_rows is None


def test_no_config_caps_the_rows():
    """A row cap is a debugging hook of `scripts/evaluate.py`, never part of an experiment."""
    for cfg in (ROOT / "config").glob("Exp*.yaml"):
        assert "max_rows" not in cfg.read_text(encoding="utf-8"), (
            f"{cfg.name} must not cap rows — that would silently shrink a real result"
        )


def test_features_are_standardised_before_the_model_sees_them():
    """THE cause of the all-NaN LGD predictions, found by walking the network on a GPU.

    `col_embedder.in_linear` — the FIRST layer — went non-finite with an output `absmax` of
    exactly 6.550e+04, which is float16's largest finite value. The inputs were raw currency
    amounts: `PropLGD3` 1.98 and `PropLGD1` 820 worked, `PropLGD2` 2.4e6, `PropLGD5` 8.1e7 and
    `PropLGD4` 9.6e8 all overflowed. Upstream's `PreprocessingPipeline.fit` begins with
    `CustomStandardScaler().fit_transform(X)`; we skipped it entirely.
    """
    from src.eval.crediticl_baseline import standardise_from_context

    rng = np.random.default_rng(0)
    Xc = rng.normal(0.0, 1e8, (300, 40)).astype(np.float32)
    Xq = rng.normal(0.0, 1e8, (100, 40)).astype(np.float32)
    Xc[:, 3] = 7.0          # a constant column: dividing by its zero std is the other NaN route
    Xq[:, 3] = 7.0
    Xc[0, 7] = np.nan       # nan-robust statistics

    sc, sq = standardise_from_context(Xc, Xq)
    assert np.isfinite(sc[np.isfinite(Xc)]).all() and np.isfinite(sq).all()
    assert np.abs(sc[np.isfinite(Xc)]).max() < 65504, "must land well inside float16 range"
    assert np.abs(sq).max() < 65504
    assert np.isfinite(sc[:, 3]).all(), "a constant column must survive, not become NaN"

    # FITTED ON THE CONTEXT ONLY — query statistics are not ours to look at.
    shifted = Xq + 5e8
    context_shifted, s_shifted = standardise_from_context(Xc, shifted)
    np.testing.assert_array_equal(context_shifted, sc)
    assert not np.allclose(s_shifted, sq), (
        "shifting the query changed nothing, so the scaler is being fitted on the query too — "
        "that is leakage"
    )


def test_scoring_goes_through_upstreams_wrapper_not_our_own_code():
    """`crediticl` and `tabiclv2` must differ ONLY in the weights.

    Subclassing is what guarantees it: preprocessing, the 8-member ensemble, context
    construction and decoding are inherited, and the subclass overrides only the wrapper
    kwargs. A hand-rolled path scored -1.44..-0.25 against the released model's +0.22..+0.77
    on the same run, and there was no way to attribute that gap between the prior and our
    plumbing.
    """
    from src.eval.baselines import TabICLBaseline
    from src.eval.crediticl_baseline import CreditICLBaseline

    assert issubclass(CreditICLBaseline, TabICLBaseline)
    overrides = {k for k in CreditICLBaseline.__dict__ if not k.startswith("__")}
    assert overrides == {"name", "_fit", "_wrapper_kwargs"}, (
        f"crediticl overrides {sorted(overrides)}. Anything beyond the wrapper kwargs and "
        f"metadata is a difference in the inference pipeline, which the comparison cannot have."
    )
    # `_predict` in particular must be inherited, or the two columns decode differently
    assert "_predict" not in CreditICLBaseline.__dict__

    src = (ROOT / "src" / "eval" / "crediticl_baseline.py").read_text(encoding="utf-8")
    assert '"allow_auto_download": False' in src, (
        "auto-download must be off: an unreadable checkpoint would otherwise fetch the RELEASED "
        "model and report its numbers under our name"
    )


def test_the_progress_hook_scores_through_upstreams_wrapper_too():
    """Since 28-09-2026 the monitor puts the LIVE weights inside upstream's `TabICLClassifier` /
    `TabICLRegressor` (their `_load_model` is pointed at the in-memory model), so the curve and
    the benchmark are one measurement at two sizes — not a hand-rolled forward pass that skipped
    the outlier clip and the ensemble and fed the LGD model raw [0, 1] labels."""
    progress = (ROOT / "src" / "train" / "progress.py").read_text(encoding="utf-8")
    assert "TabICLClassifier" in progress and "TabICLRegressor" in progress
    assert "est._load_model = _use_training_weights" in progress
    assert "standardise_from_context(" not in progress


@pytest.mark.parametrize("task", ["pd", "lgd"])
@pytest.mark.parametrize("cap", [None, 200])
def test_all_tfm_wrappers_receive_the_same_context(monkeypatch, task, cap):
    """Check the rows actually passed to each estimator, including TabPFN's capped slot."""
    import sys
    from contextlib import nullcontext
    from types import SimpleNamespace

    from src.eval import baselines
    from src.eval.runner import _fit_predict
    from src.eval import tabicl_memory

    # This fake estimator measures row selection, not the real model's storage.
    monkeypatch.setattr(tabicl_memory, "install", lambda estimator: None)
    monkeypatch.setattr(tabicl_memory, "prediction_storage", lambda estimator: nullcontext())

    seen = {}

    class Estimator:
        def __init__(self, **kwargs):
            self.n_estimators = kwargs.get("n_estimators", 8)

        def fit(self, X, y):
            self.classes_ = np.unique(y)
            seen[name] = (X.copy(), y.copy())
            self.ensemble_preprocessor_ = SimpleNamespace(
                feature_schema=SimpleNamespace(num_columns=X.shape[1]),
                subsample_feature_indices=[None])

        def predict(self, X):
            return np.full(len(X), 0.5)

        def predict_proba(self, X):
            return np.full((len(X), 2), 0.5)

    monkeypatch.setitem(sys.modules, "tabicl", SimpleNamespace(
        TabICLClassifier=Estimator, TabICLRegressor=Estimator))
    monkeypatch.setitem(sys.modules, "tabpfn", SimpleNamespace(
        TabPFNClassifier=Estimator, TabPFNRegressor=Estimator))
    monkeypatch.setattr(baselines.TabICLBaseline, "_wrapper_kwargs", lambda self: {})
    monkeypatch.setattr(baselines, "find_local_tabpfn_checkpoint", lambda task: Path("offline-default.ckpt"))
    monkeypatch.setattr(baselines, "full_feature_tabpfn_config", lambda path, width: {})
    rng = np.random.default_rng(12)
    X = rng.normal(size=(5000, 3))
    y = (np.arange(len(X)) < 150).astype(float) if task == "pd" else rng.uniform(size=len(X))
    reports = {}
    for name in ("tabiclv2", "tabpfn3"):
        _, _, reports[name] = _fit_predict(name, task, 7, X, y, X[:17], [], None, cap)
    expected_rows = len(X) if cap is None else cap
    for name, (X_fit, _) in seen.items():
        assert len(X_fit) == expected_rows, f"{name} ignored the requested context cap"
    for name, (X_fit, y_fit) in seen.items():
        assert reports[name].n_train_used == expected_rows
        assert reports[name].n_train_available == len(X)
        if cap is not None:
            assert reports[name].extra["context_cap"] == cap
            assert reports[name].extra["n_context_full"] == len(X)
            assert reports[name].subsampled
        np.testing.assert_array_equal(X_fit, seen["tabiclv2"][0])
        np.testing.assert_array_equal(y_fit, seen["tabiclv2"][1])


def test_context_cap_lives_on_the_shared_base_class():
    """Both columns must be capped identically, or the cap becomes a handicap on one side.

    The wrapper does not limit context — TabICL scales to a million rows — so it hands the model
    the whole training split: a full restricted training split above the 1,024-row training ceiling.
    Upstream avoids that with stages 2-3 at 10,240 and 60,000 rows; measured against a quadratic
    row-attention cost, a proportionate curriculum would run 307x our entire stage 1, because
    stage 1 is only 0.3 % of upstream's compute. So the evaluation is matched to the training
    instead — for every model at once.
    """
    from src.eval.baselines import TabICLBaseline, TabPFNBaseline, _TFMBaseline
    from src.eval.crediticl_baseline import CreditICLBaseline

    for cls in (TabICLBaseline, TabPFNBaseline, CreditICLBaseline):
        assert cls.max_context_rows is None, "uncapped by default"
        assert cls._cap_context is _TFMBaseline._cap_context


def test_context_cap_is_stratified_for_pd_and_recorded():
    """A 3 %-positive dataset cut uniformly to 1,024 rows can arrive with almost no defaults,
    and then the model has nothing to learn the positive class from — Tanna et al. 2026 measure
    balanced context at 3-4 AUC points on credit data, more than most model-family gaps."""
    m = build("tabiclv2", "pd", seed=0)
    m.max_context_rows = 200
    m.report = type("R", (), {"extra": {}})()

    rng = np.random.default_rng(0)
    X = rng.normal(size=(5000, 6))
    y = np.zeros(5000)
    y[:150] = 1.0                      # 3 % positives
    Xc, yc = m._cap_context(X, y)

    assert len(Xc) == 200 == len(yc)
    assert yc.sum() >= 50, f"only {yc.sum():.0f} positives survived — not stratified"
    assert m.report.extra["context_cap"] == 200
    assert m.report.extra["n_context_full"] == 5000

    # LGD needs no stratification, only the cap
    m2 = build("tabiclv2", "lgd", seed=0)
    m2.max_context_rows = 100
    m2.report = type("R", (), {"extra": {}})()
    Xl, yl = m2._cap_context(X, rng.uniform(size=5000))
    assert len(Xl) == 100

    # under the cap, nothing is touched
    m2.max_context_rows = 99_999
    same, _ = m2._cap_context(X, y)
    assert same is X


def test_crediticl_refuses_the_released_checkpoint(tmp_path):
    """The worst failure this project could have: the RELEASED TabICLv2 weights scored in the
    `crediticl` column, reporting the baseline's numbers under our own name.

    `allow_auto_download=False` stops the wrapper fetching them when a file is unreadable, but
    nothing stopped someone pointing `--checkpoint` at `checkpoints/tabiclv2-reg.ckpt`.
    `crediticl_config` is written by `src/train/checkpoint.py` and appears in no upstream
    artefact, so its presence is the signature of a checkpoint we trained.
    """
    import torch

    from src.eval.crediticl_baseline import CreditICLBaseline, checkpoint_metadata

    released = tmp_path / "tabiclv2-reg.ckpt"
    torch.save({"config": {"max_classes": 0}, "state_dict": {}}, released)
    assert checkpoint_metadata(released)["ours"] is False
    with pytest.raises(ValueError, match="NOT produced by this project"):
        CreditICLBaseline(task="pd", seed=0, checkpoint=released)

    ours = tmp_path / "step-500.ckpt"
    torch.save(
        {"config": {"max_classes": 0}, "state_dict": {}, "step": 500,
         "crediticl_config": {"task": "pd", "_run_name": "x", "prior": {"credit_fraction": 0.2}}},
        ours,
    )
    meta = checkpoint_metadata(ours)
    assert meta["ours"] is True and meta["credit_fraction"] == 0.2
    CreditICLBaseline(task="pd", seed=0, checkpoint=ours)  # must not raise


def test_the_benchmark_reports_every_metric_a_credit_table_needs():
    """AUC, Brier, ECE **and MCE**, F1, MCC, accuracy — plus fit and predict seconds."""
    import numpy as np

    from src.eval.metrics import pd_metrics

    rng = np.random.default_rng(0)
    y = (rng.random(2000) < 0.05).astype(float)
    p = np.clip(y * 0.4 + rng.random(2000) * 0.4, 0.01, 0.99)
    m = pd_metrics(y, p)
    for key in ("roc_auc", "pr_auc", "gini", "brier", "brier_skill_score", "ece", "mce",
                "log_loss", "ks", "calibration_slope", "accuracy_at_0.5", "balanced_accuracy",
                "f1", "precision", "recall", "specificity", "mcc"):
        assert key in m, f"missing {key}"
    # MCE >= ECE by construction: the worst bin cannot beat the weighted average of all bins.
    assert m["mce"] >= m["ece"]
