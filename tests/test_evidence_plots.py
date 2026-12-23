"""Selection and meaning of the aligned evidence figures; synthetic scores only."""
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from test_continuation_plots import curve_cells
from test_paper_visuals import _cells

from src.experiments.design import MAIN_STEPS, MILESTONES
from src.visualize import continuation, exposure
from src.visualize import evidence_plots as evidence


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def _exp2(track="pd", shift=.03):
    rows = _cells("tabiclv2", .6) + _cells("tabpfn3", .6)
    for arm in ("tabicl", "tabpfn3"):
        for rate in (0, 1):
            for fraction in (0, .25, .5, 1):
                tag = str(fraction).replace(".", "p")
                name = f"exp2_{track}__arm={arm}__lr_index={rate}__prior-credit_fraction={tag}"
                rows += _cells(name, .65 + shift * fraction + .01 * rate, seeds=(0, 1))
    return pd.DataFrame(rows)


def _use(monkeypatch, credit, ood=None):
    monkeypatch.setattr(evidence.paper, "final_credit", lambda *a, **k: credit)
    monkeypatch.setattr(evidence.analysis, "load_ood_results", lambda *a, **k: credit if ood is None else ood)


def test_aligned_effects_keep_backbones_and_released_generic_arms_separate(monkeypatch):
    _use(monkeypatch, _exp2())
    fig = evidence.aligned_effects("pd", "exp2")
    assert len(fig.axes) == 6
    assert [len(ax.get_yticks()) for ax in fig.axes] == [6] * 6
    assert "lower is better" in fig.axes[1].get_xlabel()
    fig = evidence.aligned_effects("pd", "exp2", reference=True)
    assert len(fig.axes) == 4
    labels = [t.get_text() for t in fig.axes[0].get_yticklabels()]
    assert len(labels) == 8 and sum(label.startswith("0 % credit") for label in labels) == 2


def test_missing_domain_withholds_aligned_effects(monkeypatch):
    monkeypatch.setattr(evidence.paper, "final_credit", lambda *a, **k: _exp2())
    monkeypatch.setattr(evidence.analysis, "load_ood_results", lambda *a, **k: None)
    for fig in (evidence.aligned_effects("pd", "exp2"), evidence.ood_spread("pd")):
        assert len(fig.axes) == 1 and not fig.axes[0].has_data()


def test_symlog_is_reserved_for_a_tail_that_would_hide_typical_effects():
    assert evidence.linear_width([.001, .002, .003], [-.01, .01]) is None
    assert evidence.linear_width([.0005, .0007, .122], [-.164, .001]) == pytest.approx(.001)
    fig, ax = plt.subplots()
    ax.plot([-3.2, .02], [0, 1])
    evidence.symlog_axis(ax, .01)
    assert ax.get_xscale() == "symlog"
    assert {-1., -.1, 0.}.issubset(np.round(ax.get_xticks(), 6))
    # A margin in raw units almost vanishes at the negative extreme on this scale.
    x, _ = ax.transAxes.inverted().transform(ax.transData.transform((-3.2, 0)))
    assert .03 < x < .09


def test_dataset_map_prints_thousandths_on_one_shared_scale(monkeypatch):
    _use(monkeypatch, _exp2())
    fig = evidence.dataset_map("pd")
    left, right = fig.axes[:2]
    assert left.images[0].get_clim() == right.images[0].get_clim() == pytest.approx((-30, 30))
    assert {t.get_text() for t in left.texts} == {"+7.5", "+15.0", "+30.0"}


def test_ood_spread_counts_every_dataset_below_release(monkeypatch):
    frame = _exp2()
    worst = frame.info_run_name.str.contains("arm=tabpfn3__lr_index=0__prior-credit_fraction=1__") & frame.dataset.eq("b")
    frame.loc[worst, "roc_auc"] = .1
    _use(monkeypatch, frame)
    table = evidence.ood_spread_table("pd")
    row = table[table["Lower than released"].eq(1)]
    assert len(table) == 16 and len(row) == 1
    assert row.iloc[0]["Lowest dataset"] == "b" and row.iloc[0]["Datasets"] == 3
    assert "1/3" in [t.get_text() for t in evidence.ood_spread("pd").axes[1].texts]


def test_component_panels_separate_datasets_from_training_seeds(monkeypatch):
    frame = pd.DataFrame(_cells("exp1_pd__prior-credit_fraction=0p5", .75)
                         + _cells("exp1ablations_pd__arm=no_shift", .70))
    monkeypatch.setattr(evidence.paper, "_components", lambda track: frame)
    monkeypatch.setattr(evidence.paper, "_role", lambda frame, *a: frame)
    fig = evidence.component_effects("pd")
    left, right = fig.axes
    assert len(left.collections[0].get_offsets()) == 3
    assert len(right.collections) == 4  # three seed marks and the shared mean
    assert len({c.get_offsets()[0, 1] for c in right.collections}) == 4
    assert left.get_xlim() == right.get_xlim()
    assert "3 datasets" in left.get_title(loc="left") and "3 training seeds" in right.get_title(loc="left")


def test_checkpoint_changes_subtract_the_released_score(monkeypatch):
    monkeypatch.setattr(continuation.results, "benchmark_frames", lambda *a, **k: curve_cells())
    monkeypatch.setattr(continuation.results, "released_score", lambda *a: .6)
    fig = continuation.checkpoint_changes("pd", "tabicl")
    line = fig.axes[0].lines[0]
    assert list(line.get_xdata()) == list(MILESTONES)
    assert line.get_ydata()[-1] == pytest.approx(MAIN_STEPS / 100000 + .0005)
    monkeypatch.setattr(continuation.results, "released_score", lambda *a: None)
    assert not continuation.checkpoint_changes("pd", "tabicl").axes[0].has_data()


def test_released_retention_includes_both_full_rates_and_requires_every_recipe(monkeypatch):
    frame = curve_cells(3).query("checkpoint_step == @MAIN_STEPS")
    released = pd.DataFrame(_cells("tabiclv2", .5))
    monkeypatch.setattr(continuation.results, "benchmark_frames", lambda *a, **k: frame)
    monkeypatch.setattr(continuation, "_released_cells", lambda *a: released)
    effects = continuation.released_retention("pd", "tabicl")["credit"][1]
    assert effects.configuration.tolist() == [f"exp3_{m}" for m in continuation.METHODS]
    assert effects.control.eq("tabiclv2").all()
    # Trained seed means are .615 and .616. Released dataset scores are .500, .505 and .510.
    np.testing.assert_allclose(effects.mean_difference, .6155 - .505)
    assert len(continuation.retention_from_released("pd", "tabicl").axes) == 2
    monkeypatch.setattr(continuation.results, "benchmark_frames", lambda *a, **k: frame[frame.treatment.ne("l2sp")])
    assert continuation.released_retention("pd", "tabicl") == {}


def test_coverage_map_prints_gaps_as_zero_counts():
    coverage = pd.DataFrame([{"Task": "PD", "Backbone": "TabPFN-3", "Planned per update": 12,
                              **dict(zip(MILESTONES, (0, 0, 0, 0, 5)))}])
    fig = continuation.retention_coverage_map(coverage)
    assert [t.get_text() for t in fig.axes[0].texts] == ["0/12"] * 4 + ["5/12"]


def test_benchmark_tables_join_the_balance_comparison_with_equal_votes():
    task = SimpleNamespace(y=np.array([0, 0, 0, 1]))
    real = {"a": SimpleNamespace(y=np.array([1., 1., 1., 1., 0.])), "b": SimpleNamespace(y=np.array([0., 1.]))}
    table = exposure.binary_exposure_table({"credit": [task]}, real).set_index("Generator")
    assert table.loc["PD benchmark", "Tables"] == 2
    assert table.loc["PD benchmark", "Minority share median"] == pytest.approx(.35)
    labels = [t.get_text() for t in exposure.imbalance_vs_benchmark({"credit": [task]}, real).legends[0].texts]
    assert any("PD benchmark: 2 tables" in label for label in labels)


def test_missing_one_ood_seed_withholds_the_joint_release_panel(monkeypatch):
    frame = curve_cells(3).query("checkpoint_step == @MAIN_STEPS")
    missing = (frame.treatment == "l2sp") & (frame.training_seed == 1)
    released = pd.DataFrame(_cells("tabiclv2", .5))

    def frames(*args, domain, **kwargs):
        return frame if domain == "credit" else frame.loc[~missing]

    monkeypatch.setattr(continuation.results, "benchmark_frames", frames)
    monkeypatch.setattr(continuation, "_released_cells", lambda *a: released)
    assert continuation.released_retention("pd", "tabicl") == {}


def test_spread_uses_released_weights_even_when_generic_continuation_improves(monkeypatch):
    frame = _exp2(shift=-.02)
    _use(monkeypatch, frame)
    # Even pure credit loses .020 vs generic but gains .0305 vs the released .60.
    spread = evidence.ood_spread_table("pd")
    assert spread["Lower than released"].eq(0).all()
    assert spread["Mean"].min() == pytest.approx(.0305)
    np.testing.assert_allclose(evidence.dataset_table("pd", "exp2").min().min(), -.02)
