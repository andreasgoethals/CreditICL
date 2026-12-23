"""Read wide processed tables for figures without multiple dense copies."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.data.dataset_registry import canonical_slug
from src.data.pipeline import GROUP_COLUMN, TARGET_COLUMN, ProcessedDataset, processed_source


def load_plot_data(task: str, dataset: str) -> ProcessedDataset:
    """Match load_processed ordering and float32 values, without filling its training cache.

    Read full columns in small groups so Parquet can unify categorical dictionaries
    across row groups. Keep each original Series and populate one matrix column by
    column. A dense float64 copy of a wide table can cost several GiB.
    """
    dataset = canonical_slug(dataset) or dataset
    source, meta = processed_source(task, dataset)
    columns = {}
    with pq.ParquetFile(source) as parquet:
        names = parquet.schema_arrow.names
        for start in range(0, len(names), 32):
            table = parquet.read(columns=names[start : start + 32], use_threads=False)
            block = table.to_pandas(split_blocks=True, use_threads=False)
            columns.update(block.items())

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
