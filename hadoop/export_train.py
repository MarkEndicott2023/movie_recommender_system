"""Write the training ratings to a plain file for Hadoop.

Uses the same 80/20 split as the report notebook (same code, same random_state),
so Hadoop and pandas see exactly the same training ratings.

Output: hadoop/input/train.csv, one rating per line, no header:  userId,movieId,rating
"""
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ratings_df = pd.read_csv(HERE.parent / "data" / "ml-latest-small" / "ratings.csv")

# Same two lines as the notebook's split cell.
test_df = ratings_df.groupby("userId").sample(frac=0.2, random_state=42)
train_df = ratings_df.drop(test_df.index)

out = HERE / "input" / "train.csv"
out.parent.mkdir(exist_ok=True)
train_df[["userId", "movieId", "rating"]].to_csv(out, header=False, index=False)
print(f"wrote {len(train_df)} training ratings to {out}")
