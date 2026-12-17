#!/usr/bin/env python3
"""Round 2 reducer: one similarity per pair.

Input (sorted by key):   idA,idB <tab> ratingA,ratingB     (one line per shared rater)
Output:                  idA,idB <tab> similarity <tab> number_of_shared_ratings

The similarity is the Pearson correlation of the two lined-up rating lists.
A pair is skipped if it has fewer than MIN_SHARED lines (the "at least five
shared ratings" rule), or if either list never varies (correlation undefined).
"""
import math
import sys

MIN_SHARED = int(sys.argv[1]) if len(sys.argv) > 1 else 5


def emit(key, n, sx, sy, sxx, syy, sxy):
    if n < MIN_SHARED:
        return
    var_x = n * sxx - sx * sx
    var_y = n * syy - sy * sy
    if var_x <= 0 or var_y <= 0:  # one side gave the same rating every time
        return
    similarity = (n * sxy - sx * sy) / math.sqrt(var_x * var_y)
    print(f"{key}\t{similarity:.10f}\t{n}")


current_key = None
n = sx = sy = sxx = syy = sxy = 0

for line in sys.stdin:
    key, value = line.rstrip("\n").split("\t")
    if key != current_key:  # a new pair starts
        if current_key is not None:
            emit(current_key, n, sx, sy, sxx, syy, sxy)
        current_key = key
        n = sx = sy = sxx = syy = sxy = 0
    x, y = map(float, value.split(","))
    n += 1
    sx += x
    sy += y
    sxx += x * x
    syy += y * y
    sxy += x * y

if current_key is not None:
    emit(current_key, n, sx, sy, sxx, syy, sxy)
