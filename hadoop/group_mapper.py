#!/usr/bin/env python3
"""Round 1 mapper: decide whose ratings get piled together.

Input line:   userId,movieId,rating
Usage:        group_mapper.py user     -> key = userId,  value = movieId:rating
              group_mapper.py movie    -> key = movieId, value = userId:rating

Grouping by user gathers each person's ratings, which is what movie-to-movie
similarity needs. Grouping by movie gathers each movie's ratings, which is what
user-to-user similarity needs.
"""
import sys

group_by = sys.argv[1]  # "user" or "movie"

for line in sys.stdin:
    user, movie, rating = line.strip().split(",")
    if group_by == "user":
        print(f"{user}\t{movie}:{rating}")
    else:
        print(f"{movie}\t{user}:{rating}")
