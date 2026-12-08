# Music recommender

Flask backend + single-page frontend around your KNN model.

## Run it

1. Put your `dataset.csv` (the Spotify tracks dataset) in this folder.
2. Install and start:
   ```
   pip install -r requirements.txt
   python app.py
   ```
3. Open http://localhost:5000

Startup takes a few seconds to tens of seconds on the full dataset while the model trains.
Use another file or port with `DATASET_PATH=path/to.csv PORT=8000 python app.py`.

## API

| Endpoint | Purpose |
|---|---|
| `GET /api/search?q=perfect ed sheeran&limit=8` | Find tracks by title and/or artist |
| `POST /api/recommend` | Body: `{"track_ids": ["..."], "top_n": 10, "exclude_same_artist": false}` |
| `GET /api/health` | Check the server is up |

## Files

- `recommender.py`: your notebook logic as a class (preprocessing, weights, cosine KNN)
- `app.py`: Flask routes and validation
- `static/index.html`: the whole frontend (no build step)
