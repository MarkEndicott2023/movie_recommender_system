# Movie Recommender (CSE 482, Topic A)

Predicts how a person would rate unseen movies from the MovieLens small dataset, using user-based and item-based collaborative filtering.

- `reports/first_report.ipynb`: analysis and accuracy comparison (pandas).
- `reports/final_report.ipynb`: final report.
- `hadoop/`: MapReduce jobs (Hadoop Streaming, Python) that compute both similarity tables.
- `webapp/`: Flask page that logs a user in, shows their ratings, recommends movies and lists similar users.

## Run

Needs Python with pandas and Flask, and Hadoop (`brew install hadoop`).

```
python hadoop/export_train.py
./hadoop/run_similarity.sh
python hadoop/compare_with_pandas.py
python webapp/app.py
```

Then open http://127.0.0.1:5001.
