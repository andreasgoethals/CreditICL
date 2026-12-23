"""Exercise scheduling with controllable futures, without launching overlapping kernels."""

from concurrent.futures import Future

import pandas as pd
import pytest

from src.experiments import results
from src.utils import notebook_schedule as schedule
from src.utils import run_notebooks as runner


def test_capacity_backfills_and_never_oversubscribes():
    plan = schedule.Capacity(4, 17)
    assert plan.choose(["0.1", "1.1"], ["0.2"]) == "1.1"
    assert plan.choose(["0.1"], ["0.2"]) is None
    assert plan.choose(["1.1"], ["a", "b", "c", "d"]) is None
    assert schedule.Capacity(2, 8).choose(["0.2"], []) == "0.2"
    assert schedule.capacity(12, 1).workers == 1
    with pytest.raises(ValueError):
        schedule.capacity(12, 0)


def test_capacity_honours_scheduler_limits(monkeypatch):
    import psutil

    monkeypatch.setattr(psutil, "virtual_memory", lambda: type("VM", (), {"available": 40 * 2**30}))
    monkeypatch.setattr(schedule.os, "cpu_count", lambda: 12)
    monkeypatch.setattr(psutil, "Process", lambda: object())
    monkeypatch.setenv("SLURM_JOB_ID", "1")
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "3")
    monkeypatch.setenv("SLURM_MEM_PER_NODE", "10240")
    assert schedule.capacity(12).workers == 3
    assert schedule.capacity(12, 2).workers == 2
    monkeypatch.setenv("SLURM_MEM_PER_NODE", "4096")
    assert schedule.capacity(12).workers == 1


@pytest.mark.parametrize("fail", [False, True])
def test_one_call_plans_long_jobs_first_and_publishes_only_on_success(monkeypatch, fail):
    names = ("0.1", "0.2", "0.3", "1.1")
    started, published = [], []

    class Pool:
        def __init__(self, max_workers):
            assert max_workers == 3

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def submit(self, fn, name, timeout):
            assert fn is runner.run_one
            started.append(name)
            future = Future()
            if fail and name == "0.3":
                future.set_exception(ValueError("failed kernel"))
            else:
                future.set_result(runner.NotebookResult(name, True, 1, 0))
            return future

    monkeypatch.setattr(runner, "discover", lambda *args: names)
    monkeypatch.setattr(runner, "previous_blocks", dict)
    monkeypatch.setattr(runner, "capacity", lambda *_: schedule.Capacity(3, 22))
    monkeypatch.setattr(runner, "ProcessPoolExecutor", Pool)
    monkeypatch.setattr(runner, "write_captions", published.append)
    monkeypatch.setattr(
        runner, "write_all_results", lambda sequence, **kwargs: published.append(sequence)
    )
    monkeypatch.setattr(runner, "_cleanup", lambda _: None)
    completed = runner.run_all()
    assert [r.name for r in completed] == list(names)
    assert started == ["0.2", "0.3", "1.1", "0.1"]
    assert completed[2].ok != fail
    assert published == ([] if fail else [names, names])


def test_frame_cache_is_scoped_to_immutable_kernel_view(tmp_path, monkeypatch):
    seen = []

    def load(*args):
        seen.append(args)
        return pd.DataFrame({"score": [0.71]})

    monkeypatch.setattr(results, "_load_frames", load)
    monkeypatch.setattr(results.paths, "outputs_dir", lambda: tmp_path)
    monkeypatch.setenv("CREDITICL_NOTEBOOK_BATCH", "1")
    monkeypatch.setenv("CREDITICL_ANALYSIS_VIEW", "fixture")
    marker = tmp_path / ".verified.json"
    marker.write_text("first")
    results.benchmark_frames("pd", 2).loc[0, "score"] = -1
    assert results.benchmark_frames("pd", 2).loc[0, "score"] == 0.71
    assert len(seen) == 1
    marker.write_text("second")
    results.benchmark_frames("pd", 2)
    results.benchmark_frames("pd", 2, domain="ood")
    monkeypatch.delenv("CREDITICL_NOTEBOOK_BATCH")
    results.benchmark_frames("pd", 2)
    results.benchmark_frames("pd", 2)
    assert len(seen) == 5
    results._frozen_frames.cache_clear()


@pytest.mark.parametrize("task", ["PD", "LGD"])
def test_scoring_fresh_prefix_is_identical_to_regeneration(monkeypatch, task):
    from src.visualize import exposure, mechanism_plots

    config = f"config/Exp1_{task}.yaml"
    monkeypatch.setenv("CREDITICL_DRAW_WORKERS", "1")
    draws, _ = exposure.illustrative_variants(config, n=3, seed=7)
    expected = mechanism_plots.predictability_scores(config, n=2, seed=7)
    calls = []
    generate = mechanism_plots._generate

    def trace(*args):
        calls.append(True)
        return generate(*args)

    monkeypatch.setattr(mechanism_plots, "_generate", trace)
    actual = mechanism_plots.predictability_scores(config, n=2, seed=7, illustrations=draws)
    pd.testing.assert_frame_equal(actual, expected, check_exact=True)
    assert not calls
    mechanism_plots.predictability_scores(config, n=1, seed=8, illustrations=draws)
    assert len(calls) == 2
