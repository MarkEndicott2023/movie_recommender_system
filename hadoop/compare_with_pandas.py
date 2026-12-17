"""Check the Hadoop similarity tables against the pandas ones from the report notebook.

Rebuilds the notebook's two tables from the same training file,
    item_S = R.corr(min_periods=5)       (movie-to-movie)
    S      = R.T.corr(min_periods=5)     (user-to-user)
then, for each, reports how many pairs each side produced and the largest difference.
"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent

train = pd.read_csv(HERE / "input" / "train.csv", names=["userId", "movieId", "rating"])
R = train.pivot(index="userId", columns="movieId", values="rating")


def compare(name, pandas_table, hadoop_file):
    hadoop = pd.read_csv(hadoop_file, sep="\t", names=["pair", "sim", "n"])
    ids = hadoop["pair"].str.split(",", expand=True).astype(int)

    # Look up each Hadoop pair in the pandas table.
    row = pandas_table.index.get_indexer(ids[0])
    col = pandas_table.columns.get_indexer(ids[1])
    pandas_values = pandas_table.to_numpy()[row, col]

    # Pairs pandas produced: filled cells above the diagonal (each pair once, no self-pairs).
    filled = pandas_table.notna().to_numpy()
    pandas_pairs = int(np.triu(filled, k=1).sum())

    missing_in_pandas = int(np.isnan(pandas_values).sum())
    diff = np.abs(hadoop["sim"].to_numpy() - pandas_values)

    print(f"{name}")
    print(f"  pairs from Hadoop:           {len(hadoop):,}")
    print(f"  pairs from pandas:           {pandas_pairs:,}")
    print(f"  Hadoop pairs not in pandas:  {missing_in_pandas:,}")
    print(f"  largest difference:          {np.nanmax(diff):.2e}")
    print(f"  possible pairs:              {len(pandas_table) * (len(pandas_table) - 1) // 2:,}")


compare("Movie-to-movie", R.corr(min_periods=5), HERE / "output" / "item_similarity" / "part-00000")
compare("User-to-user", R.T.corr(min_periods=5), HERE / "output" / "user_similarity" / "part-00000")
