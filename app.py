"""
Web server for the music recommender.

Run:   python app.py
Open:  http://localhost:5000
"""
import os
import time

from flask import Flask, jsonify, request, send_from_directory
from scipy.sparse import load_npz

from hybrid import HybridRecommender, load_weights
from recommender import Recommender

DATASET_PATH = os.environ.get("DATASET_PATH", "dataset.csv")
MAX_SEEDS = 5
MAX_TOP_N = 30
MOODS = ("happy", "calm", "sad", "energetic")
MIN_MOOD_WEIGHT = 0.35   # a chosen mood always gets at least this share of the score

app = Flask(__name__, static_folder="static", static_url_path="/static")

print(f"Loading {DATASET_PATH} and training the model...")
_start = time.time()
engine = Recommender(DATASET_PATH)
hybrid = HybridRecommender(engine, load_npz("data/full.npz"), weights=load_weights())
print(f"Ready: {engine.size:,} unique tracks in {time.time() - _start:.1f}s")


@app.get("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.get("/api/health")
def health():
    return jsonify({"status": "ok", "tracks": engine.size})


@app.get("/api/search")
def search():
    query = request.args.get("q", "")
    limit = min(request.args.get("limit", 8, type=int), 20)
    return jsonify({
        "results": engine.search(query, limit),
        "artists": engine.search_artists(query, 3),
    })


@app.get("/api/artist/top")
def artist_top():
    name = request.args.get("name", "").strip()
    limit = max(1, min(request.args.get("limit", 10, type=int), 50))
    if not name:
        return jsonify({"error": "Enter an artist name."}), 400
    data = engine.artist_top_tracks(name, limit)
    if data is None:
        return jsonify({"error": f"No artist named “{name}” in the dataset."}), 404
    return jsonify(data)


@app.post("/api/recommend")
def recommend():
    body = request.get_json(silent=True) or {}
    track_ids = body.get("track_ids")

    if not isinstance(track_ids, list) or not track_ids:
        return jsonify({"error": "Pick at least one song first."}), 400
    if len(track_ids) > MAX_SEEDS:
        return jsonify({"error": f"Pick up to {MAX_SEEDS} songs."}), 400

    try:
        top_n = int(body.get("top_n", 10))
    except (TypeError, ValueError):
        return jsonify({"error": "top_n must be a number."}), 400
    top_n = max(1, min(top_n, MAX_TOP_N))

    mood = body.get("mood") or None
    if mood not in MOODS:
        mood = None

    weights = None
    if mood:
        a, b, g = hybrid.weights
        g = max(g, MIN_MOOD_WEIGHT)
        total = a + b + g
        weights = (a / total, b / total, g / total)

    try:
        results = hybrid.recommend_from_seeds(
            [str(t) for t in track_ids],
            top_n=top_n,
            mood=mood,
            exclude_same_artist=bool(body.get("exclude_same_artist", False)),
            weights=weights,
        )
    except ValueError as err:
        return jsonify({"error": str(err)}), 404

    return jsonify({"results": results})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 5000)), debug=False)
