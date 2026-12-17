"""Bare-bones movie recommender web page.

Run:   python webapp/app.py      then open http://127.0.0.1:5001

Covers the four functions in the project handout:
  1. log in / log out            (pick a MovieLens user ID, or start as a new user; no passwords)
  2. show the movies you rated   (and add or change ratings)
  3. recommend unrated movies    (item-based prediction, using Hadoop's movie-to-movie table)
  4. show similar users          (from Hadoop's user-to-user table)
"""
import csv
import heapq
from collections import defaultdict
from pathlib import Path

import pandas as pd
from flask import Flask, redirect, render_template_string, request, session, url_for

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "ml-latest-small"
HADOOP = ROOT / "hadoop"
NEW_RATINGS = Path(__file__).resolve().parent / "new_ratings.csv"  # ratings made on the site

K = 20             # neighbors per prediction, as in the report
MIN_NEIGHBORS = 5  # only recommend a movie if at least this many of your rated movies are similar to it
TOP_N = 10

# ---------- load everything once at startup ----------

titles = pd.read_csv(DATA / "movies.csv").set_index("movieId")["title"].to_dict()

# Each user's ratings: {userId: {movieId: rating}}
ratings_df = pd.read_csv(DATA / "ratings.csv")
user_ratings = {
    int(user): dict(zip(group["movieId"], group["rating"]))
    for user, group in ratings_df.groupby("userId")
}
LAST_DATASET_USER = max(user_ratings)

# Ratings made on the site are replayed on top of the dataset.
if NEW_RATINGS.exists():
    with open(NEW_RATINGS) as f:
        for user, movie, rating in csv.reader(f):
            user_ratings.setdefault(int(user), {})[int(movie)] = float(rating)

# Each movie's average rating, from the same training ratings Hadoop used.
train = pd.read_csv(HADOOP / "input" / "train.csv", names=["userId", "movieId", "rating"])
item_mean = train.groupby("movieId")["rating"].mean().to_dict()


def load_similarity(folder):
    """Read a Hadoop output file into {id: [(similarity, other_id, shared_ratings), ...]}, positive only."""
    table = pd.read_csv(HADOOP / "output" / folder / "part-00000", sep="\t", names=["pair", "sim", "n"])
    table = table[table["sim"] > 0]
    ids = table["pair"].str.split(",", expand=True).astype(int)
    neighbors = defaultdict(list)
    for a, b, sim, n in zip(ids[0], ids[1], table["sim"], table["n"]):
        neighbors[a].append((sim, b, n))
        neighbors[b].append((sim, a, n))
    return neighbors


movie_neighbors = load_similarity("item_similarity")
user_neighbors = load_similarity("user_similarity")

# ---------- the two things the page computes ----------


def recommend(user):
    """Top unrated movies by item-based prediction: movie's average + weighted offset."""
    mine = user_ratings.get(user, {})

    # For every unrated movie, collect (similarity, my offset) from each similar movie I rated.
    evidence = defaultdict(list)
    for rated_movie, rating in mine.items():
        if rated_movie not in item_mean:
            continue
        offset = rating - item_mean[rated_movie]
        for sim, other_movie, _ in movie_neighbors.get(rated_movie, ()):
            if other_movie not in mine:
                evidence[other_movie].append((sim, offset))

    predictions = []
    for movie, pairs in evidence.items():
        if len(pairs) < MIN_NEIGHBORS:
            continue
        top = heapq.nlargest(K, pairs)  # the K most similar
        weighted_offset = sum(sim * offset for sim, offset in top) / sum(sim for sim, _ in top)
        predictions.append((item_mean[movie] + weighted_offset, len(top), movie))

    # Rank on the raw number so generous raters don't get a ten-way tie at 5.0,
    # then show it kept within the 0.5-5 scale.
    best = heapq.nlargest(TOP_N, predictions)
    return [
        {"title": titles.get(m, m), "predicted": min(5.0, max(0.5, p)), "neighbors": n}
        for p, n, m in best
    ]


def similar_users(user):
    """Most similar users, ties broken by how many movies both rated."""
    best = heapq.nlargest(TOP_N, user_neighbors.get(user, ()), key=lambda t: (t[0], t[2]))
    return [{"user": other, "sim": sim, "shared": n} for sim, other, n in best]


def search_movies(query):
    query = query.lower()
    hits = [(m, t) for m, t in titles.items() if query in t.lower()]
    return hits[:20]


# ---------- pages ----------

app = Flask(__name__)
app.secret_key = "local-demo-only"  # signs the login cookie; fine for a demo on your own machine

PAGE = """
<!doctype html>
<title>Movie Recommender</title>
<style>
  body { font-family: sans-serif; max-width: 760px; margin: 2rem auto; padding: 0 1rem; }
  table { border-collapse: collapse; width: 100%; margin-bottom: 1.5rem; }
  td, th { text-align: left; padding: 4px 8px; border-bottom: 1px solid #ddd; }
  form.inline { display: inline; }
  .error { color: #b00; }
</style>
<h1>Movie Recommender</h1>

{% if not user %}
  <p>Log in with a MovieLens user ID (1-{{ last_user }}), or start as a new user.</p>
  {% if error %}<p class="error">{{ error }}</p>{% endif %}
  <form method="post" action="{{ url_for('login') }}">
    <input name="user_id" placeholder="User ID" size="8">
    <button name="action" value="existing">Log in</button>
    <button name="action" value="new">New user</button>
  </form>
{% else %}
  <p>Logged in as user {{ user }}.
    <form class="inline" method="post" action="{{ url_for('logout') }}"><button>Log out</button></form>
  </p>

  <h2>Movies you'll like</h2>
  {% if recommendations %}
    <table>
      <tr><th>Movie</th><th>Predicted rating</th><th>Based on</th></tr>
      {% for r in recommendations %}
        <tr><td>{{ r.title }}</td><td>{{ "%.2f"|format(r.predicted) }}</td><td>{{ r.neighbors }} similar movies you rated</td></tr>
      {% endfor %}
    </table>
  {% else %}
    <p>Not enough ratings yet. Rate more movies below.</p>
  {% endif %}

  <h2>Users with similar taste</h2>
  {% if similar %}
    <table>
      <tr><th>User</th><th>Similarity</th><th>Movies you both rated</th></tr>
      {% for s in similar %}
        <tr><td>{{ s.user }}</td><td>{{ "%.2f"|format(s.sim) }}</td><td>{{ s.shared }}</td></tr>
      {% endfor %}
    </table>
  {% else %}
    <p>None available. Similar users are precomputed, so they exist only for the original dataset users.</p>
  {% endif %}

  <h2>Rate a movie</h2>
  <form method="get" action="{{ url_for('home') }}">
    <input name="q" value="{{ query }}" placeholder="Search by title" size="30">
    <button>Search</button>
  </form>
  {% if results %}
    <table>
      {% for movie_id, title in results %}
        <tr><td>{{ title }}</td><td>
          <form class="inline" method="post" action="{{ url_for('rate') }}">
            <input type="hidden" name="movie_id" value="{{ movie_id }}">
            <select name="rating">
              {% for value in ["5.0","4.5","4.0","3.5","3.0","2.5","2.0","1.5","1.0","0.5"] %}<option>{{ value }}</option>{% endfor %}
            </select>
            <button>Rate</button>
          </form>
        </td></tr>
      {% endfor %}
    </table>
  {% elif query %}
    <p>No titles match.</p>
  {% endif %}

  <h2>Movies you rated ({{ rated|length }})</h2>
  <table>
    <tr><th>Movie</th><th>Your rating</th></tr>
    {% for title, rating in rated %}
      <tr><td>{{ title }}</td><td>{{ rating }}</td></tr>
    {% endfor %}
  </table>
{% endif %}
"""


@app.get("/")
def home():
    user = session.get("user")
    if user is None:
        return render_template_string(PAGE, user=None, last_user=LAST_DATASET_USER, error=request.args.get("error"))
    query = request.args.get("q", "").strip()
    mine = user_ratings.get(user, {})
    rated = sorted(((titles.get(m, m), r) for m, r in mine.items()), key=lambda t: (-t[1], str(t[0])))
    return render_template_string(
        PAGE,
        user=user,
        recommendations=recommend(user),
        similar=similar_users(user),
        rated=rated,
        query=query,
        results=search_movies(query) if query else [],
    )


@app.post("/login")
def login():
    if request.form.get("action") == "new":
        user = max(user_ratings) + 1
        user_ratings[user] = {}
    else:
        text = request.form.get("user_id", "").strip()
        if not text.isdigit() or int(text) not in user_ratings:
            return redirect(url_for("home", error="No such user ID."))
        user = int(text)
    session["user"] = user
    return redirect(url_for("home"))


@app.post("/logout")
def logout():
    session.clear()
    return redirect(url_for("home"))


@app.post("/rate")
def rate():
    user = session.get("user")
    if user is None:
        return redirect(url_for("home"))
    movie = int(request.form["movie_id"])
    rating = float(request.form["rating"])
    if movie in titles and 0.5 <= rating <= 5.0:
        user_ratings.setdefault(user, {})[movie] = rating
        with open(NEW_RATINGS, "a", newline="") as f:
            csv.writer(f).writerow([user, movie, rating])
    return redirect(url_for("home"))


if __name__ == "__main__":
    app.run(port=5001, debug=False)
