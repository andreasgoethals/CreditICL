"""Read wide processed tables for figures without multiple dense copies."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.data.dataset_registry import canonical_slug
from src.data.pipeline import GROUP_COLUMN, TARGET_COLUMN, ProcessedDataset, processed_source


def _columns(source):
    """Read whole columns so categorical dictionaries agree across row groups."""
    with pq.ParquetFile(source) as parquet:
        names = parquet.schema_arrow.names
        for start in range(0, len(names), 32):
            table = parquet.read(columns=names[start : start + 32], use_threads=False)
            yield from table.to_pandas(split_blocks=True, use_threads=False).items()


@dataclass
class PlotMatrix:
    """Full feature matrix for inventory plots that do not need a second, typed frame."""

    X: np.ndarray
    y: np.ndarray
    cat_indices: list[int]
    feature_names: list[str]
    groups: np.ndarray | None

    @property
    def n_rows(self) -> int:
        return self.X.shape[0]

    @property
    def n_features(self) -> int:
        return self.X.shape[1]


def load_plot_matrix(task: str, dataset: str, *, max_rows: int = 0) -> PlotMatrix:
    """Stream numeric columns into their final positions and append categorical codes."""
    source, meta = processed_source(task, canonical_slug(dataset) or dataset)
    # Match _RowCapped's deterministic draw, using the same indices for every column.
    # Convert categorical values to codes before selection to keep the full dictionary.
    if max_rows < 0:
        raise ValueError("max_rows must be non-negative")
    rows = min(max_rows or meta.n_rows, meta.n_rows)
    selected = slice(None)
    if rows < meta.n_rows:
        selected = np.random.default_rng(0).choice(meta.n_rows, size=rows, replace=False)
        selected.sort()
    matrix = np.empty((rows, meta.n_features), dtype=np.float32, order="F")
    numeric, categorical = [], {}
    y = groups = None
    for name, column in _columns(source):
        if len(column) != meta.n_rows:
            raise ValueError("Processed cache dimensions disagree with its metadata")
        if name == TARGET_COLUMN:
            y = column.to_numpy(dtype=np.float32)[selected].copy()
        elif name == GROUP_COLUMN:
            groups = column.to_numpy()[selected].copy()
        elif isinstance(column.dtype, pd.CategoricalDtype):
            categorical[name] = column.cat.codes.to_numpy()[selected].copy()
        else:
            if len(numeric) >= meta.n_features:
                raise ValueError("Processed cache dimensions disagree with its metadata")
            matrix[:, len(numeric)] = column.to_numpy(dtype=np.float32)[selected]
            numeric.append(name)
    if y is None or len(numeric) + len(categorical) != meta.n_features:
        raise ValueError("Processed cache dimensions disagree with its metadata")
    indices = list(range(len(numeric), meta.n_features))
    for j, codes in zip(indices, categorical.values()):
        matrix[:, j] = codes
    return PlotMatrix(matrix, y, indices, [str(c) for c in (*numeric, *categorical)], groups)


def load_plot_data(task: str, dataset: str) -> ProcessedDataset:
    """Match load_processed ordering and float32 values, without filling its training cache.

    Read full columns in small groups so Parquet can unify categorical dictionaries
    across row groups. Keep each original Series and populate one matrix column by
    column. A dense float64 copy of a wide table can cost several GiB.
    """
    dataset = canonical_slug(dataset) or dataset
    source, meta = processed_source(task, dataset)
    columns = dict(_columns(source))

    y = columns.pop(TARGET_COLUMN).to_numpy(dtype=np.float32)
    groups = columns.pop(GROUP_COLUMN, None)
    numeric, categorical = [], []
    for name, column in columns.items():
        target = categorical if isinstance(column.dtype, pd.CategoricalDtype) else numeric
        target.append(name)

    ordered = numeric + categorical
    if (len(y), len(ordered)) != (meta.n_rows, meta.n_features):
        raise ValueError("Processed cache dimensions disagree with its metadata")
    matrix = np.empty((len(y), len(ordered)), dtype=np.float32, order="F")
    for j, name in enumerate(ordered):
        column = columns[name]
        if j >= len(numeric):
            column = column.cat.codes
        matrix[:, j] = column.to_numpy(dtype=np.float32)

    return ProcessedDataset(
        task=task,
        dataset=dataset,
        frame=pd.DataFrame({name: columns[name] for name in ordered}, copy=False),
        X=matrix,
        y=y,
        cat_indices=list(range(len(numeric), len(ordered))),
        feature_names=[str(c) for c in ordered],
        meta=meta,
        groups=groups.to_numpy() if groups is not None else None,
    )
