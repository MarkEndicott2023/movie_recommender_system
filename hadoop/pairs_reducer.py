#!/usr/bin/env python3
"""Round 1 reducer: turn one pile into side-by-side rating pairs.

Input (sorted by key, one pile at a time):   key <tab> id:rating
Output, one line per pair of ids in the pile: idA,idB <tab> ratingA,ratingB

With piles per user, the ids are movies, so each line says
"one person gave movie A this rating and movie B that rating".
The smaller id always comes first so that (3,47) and (47,3) are the same key.
"""
import sys


def emit_pairs(pile):
    pile.sort()  # by id, so the smaller id is always first
    for i in range(len(pile)):
        id_a, rating_a = pile[i]
        for j in range(i + 1, len(pile)):
            id_b, rating_b = pile[j]
            print(f"{id_a},{id_b}\t{rating_a},{rating_b}")


current_key = None
pile = []

for line in sys.stdin:
    key, value = line.rstrip("\n").split("\t")
    if key != current_key:  # a new pile starts
        if pile:
            emit_pairs(pile)
        current_key = key
        pile = []
    other_id, rating = value.split(":")
    pile.append((int(other_id), rating))

if pile:
    emit_pairs(pile)
