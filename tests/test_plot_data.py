"""Bounded visual reads must match the evaluation loader, even at group boundaries."""

import json
from dataclasses import asdict

import numpy as np
import pandas as pd
import pytest

from src.data import pipeline
from src.visualize import data_plots, plot_data, summaries


def test_plot_data_matches_training_cache_across_batches(tmp_path, monkeypatch):
    frame = pd.DataFrame({f"x{i}": [i, np.nan, -i, 1.125] for i in range(65)})
    frame.insert(1, "label", pd.Categorical(["z", None, "a", "m"]))
    frame["other"] = pd.Categorical([1, 0, 0, 1])
    frame[pipeline.GROUP_COLUMN] = [8, 8, 7, 9]
    frame[pipeline.TARGET_COLUMN] = [0, 1, 1, 0]
    frame.to_parquet(tmp_path / "data.parquet", index=False, row_group_size=2)
    meta = pipeline.DatasetMeta("fixture", "pd", 4, 67, pipeline.TARGET_COLUMN)
    (tmp_path / "meta.json").write_text(json.dumps(asdict(meta)))
    monkeypatch.setattr(pipeline, "find_processed_dir", lambda *_: tmp_path)
    expected = pipeline._load_cached.__wrapped__("pd", "fixture")
    actual = plot_data.load_plot_data("pd", "fixture")
    pd.testing.assert_frame_equal(actual.frame, expected.frame)
    for field in ("X", "y", "groups"):
        np.testing.assert_array_equal(getattr(actual, field), getattr(expected, field), strict=True)
    assert actual.cat_indices == expected.cat_indices
    assert actual.feature_names == expected.feature_names

    matrix = plot_data.load_plot_matrix("pd", "fixture")
    for field in ("X", "y", "groups"):
        np.testing.assert_array_equal(getattr(matrix, field), getattr(expected, field), strict=True)
    assert matrix.cat_indices == expected.cat_indices
    assert matrix.feature_names == expected.feature_names
    assert (matrix.n_rows, matrix.n_features) == (expected.n_rows, expected.n_features)
    assert data_plots._missing_share(matrix.X) == np.isnan(expected.X).mean()
    assert not hasattr(matrix, "frame")

    sample = plot_data.load_plot_matrix("pd", "fixture", max_rows=2)
    reference = summaries._cap_rows(expected, 2)
    np.testing.assert_array_equal(sample.X, reference.X, strict=True)
    np.testing.assert_array_equal(sample.y, reference.y, strict=True)
    indices = np.sort(np.random.default_rng(0).choice(4, size=2, replace=False))
    np.testing.assert_array_equal(sample.groups, expected.groups[indices])
    assert sample.feature_names == expected.feature_names
    assert sample.cat_indices == expected.cat_indices


def test_allocation_failure_cannot_silently_change_the_panel(monkeypatch):
    from src.data import loaders

    def exhausted(*args):
        raise MemoryError

    monkeypatch.setattr(data_plots, "datasets_for_task", lambda _: ["fixture"])
    monkeypatch.setattr(loaders, "list_datasets", lambda _: ["fixture"])
    monkeypatch.setattr(data_plots, "load_plot_data", exhausted)
    monkeypatch.setattr(plot_data, "load_plot_data", exhausted)
    with pytest.raises(MemoryError):
        data_plots.load_all("pd")
    with pytest.raises(MemoryError):
        summaries.load_real_datasets("pd")
