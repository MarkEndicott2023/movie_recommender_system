#!/bin/bash
# Compute both similarity tables with Hadoop MapReduce (Hadoop Streaming, Python scripts).
#
#   ./run_similarity.sh
#
# Needs hadoop/input/train.csv (make it with: python export_train.py).
# Each table takes two MapReduce jobs:
#   Round 1: pile the ratings (per user or per movie), emit side-by-side rating pairs
#   Round 2: pile the pairs, compute one Pearson similarity per pair (5+ shared ratings)
# Results: hadoop/output/item_similarity/part-00000 and hadoop/output/user_similarity/part-00000
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
STREAMING="$(ls "$(brew --prefix hadoop)"/libexec/share/hadoop/tools/lib/hadoop-streaming-*.jar)"
INPUT="$HERE/input/train.csv"
WORK="$HERE/work"
OUT="$HERE/output"

run_table () {
  local group_by="$1"   # "user" piles give movie pairs; "movie" piles give user pairs
  local name="$2"       # output folder name

  rm -rf "$WORK/${name}_pairs" "$OUT/$name"

  # Round 1
  hadoop jar "$STREAMING" \
    -D mapreduce.job.name="${name}-round1-pairs" \
    -input "$INPUT" \
    -output "$WORK/${name}_pairs" \
    -mapper "python3 $HERE/group_mapper.py $group_by" \
    -reducer "python3 $HERE/pairs_reducer.py"

  # Round 2 (the mapper passes lines through unchanged; the shuffle does the grouping)
  hadoop jar "$STREAMING" \
    -D mapreduce.job.name="${name}-round2-pearson" \
    -input "$WORK/${name}_pairs" \
    -output "$OUT/$name" \
    -mapper /bin/cat \
    -reducer "python3 $HERE/pearson_reducer.py 5"

  rm -rf "$WORK/${name}_pairs"   # the pair lists are large and only needed between rounds
}

run_table user  item_similarity
run_table movie user_similarity

wc -l "$OUT/item_similarity/part-00000" "$OUT/user_similarity/part-00000"
