"""
Step 1 (playlist version): match the Spotify Playlists dataset to your Kaggle
catalogue and build the CF matrices.

Run once:  python prepare_playlists.py
Needs:     data/spotify_dataset.csv   (columns: user_id, artistname, trackname, playlistname)
           dataset.csv
Makes:     data/full.npz   (users x tracks, 1 = user has the track in a playlist)
           data/train.npz  (80% of each user's tracks -> used for tuning)
           data/test.pkl   ({user: set(track indices)} hidden 20%)

Columns of the matrices are row numbers of Recommender.df, so they line up with
the content features. Same output files as prepare_lastfm.py, so evaluate.py,
hybrid.py and app.py work unchanged.
"""
import pickle
import re
import sys
import unicodedata
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, save_npz

from recommender import Recommender

PLAYLISTS = "data/spotify_dataset.csv"
DATASET = "dataset.csv"
MIN_USER_TRACKS = 10   # drop users with fewer matched tracks
MIN_TRACK_USERS = 3    # drop tracks kept by fewer users
TEST_FRAC = 0.2
SEED = 42
CHUNK = 2_000_000


def _fold(text):
    text = unicodedata.normalize("NFKD", str(text))
    return "".join(c for c in text if not unicodedata.combining(c)).casefold()


@lru_cache(maxsize=None)
def norm(text):
    """'Song (feat. X) - Remastered 2011' and 'song' give the same key."""
    text = _fold(text)
    text = re.sub(r"[\(\[].*?[\)\]]", "", text)   # (feat. x), [remix]
    text = re.sub(r"\s-\s.*$", "", text)          # " - remastered 2011"
    return re.sub(r"[\W_]+", "", text)


@lru_cache(maxsize=None)
def first_artist(text):
    """'Elvis Costello & The Attractions' -> 'elvis costello'."""
    return re.split(r"\s*(?:&|,|;|\bfeat\.?\b|\bfeaturing\b|\bwith\b|\bx\b)\s*",
                    _fold(text), maxsplit=1)[0]


# ---- 1. catalogue lookup: key -> row number (artist FIRST, then track) ----
print("Loading catalogue...")
engine = Recommender(DATASET)
df = engine.df
cat = pd.DataFrame({
    "idx": df.index,
    "pop": df["popularity"].to_numpy(),
    "key": df["_first_artist"].map(norm) + "|" + df["track_name"].map(norm),
})
cat = cat.sort_values("pop", ascending=False).drop_duplicates("key")   # most popular version
key_to_idx = dict(zip(cat["key"], cat["idx"]))
print(f"  {engine.size:,} catalogue tracks, {len(key_to_idx):,} distinct keys")


def to_idx(artist, track):
    t = norm(track)
    i = key_to_idx.get(norm(artist) + "|" + t)
    if i is None:
        i = key_to_idx.get(norm(first_artist(artist)) + "|" + t)
    return i


# ---- 2. read the playlists in chunks, keep only rows that match the catalogue ----
print("Reading playlists (a few minutes)...")
parts, total_rows, matched_rows = [], 0, 0
unique_pairs, matched_pairs = set(), set()
reader = pd.read_csv(
    PLAYLISTS, dtype=str, skipinitialspace=True, quotechar='"',
    on_bad_lines="skip", usecols=["user_id", "artistname", "trackname"],
    chunksize=CHUNK, encoding_errors="replace",
)
for chunk in reader:
    chunk = chunk.dropna()
    total_rows += len(chunk)
    pairs = chunk[["artistname", "trackname"]].drop_duplicates()
    pair_idx = {(a, t): to_idx(a, t) for a, t in zip(pairs["artistname"], pairs["trackname"])}
    unique_pairs.update(pair_idx)
    matched_pairs.update(k for k, v in pair_idx.items() if v is not None)
    idx = [pair_idx[(a, t)] for a, t in zip(chunk["artistname"], chunk["trackname"])]
    chunk = chunk.assign(idx=pd.array(idx, dtype="Int64")).dropna(subset=["idx"])
    matched_rows += len(chunk)
    parts.append(chunk[["user_id", "idx"]].drop_duplicates())
    print(f"  {total_rows:,} rows read, {matched_rows:,} matched", end="\r")
print()

if not parts:
    sys.exit("Nothing matched. Check that data/spotify_dataset.csv has the expected columns.")

m = pd.concat(parts).drop_duplicates()
m["idx"] = m["idx"].astype(int)

print("\nMATCH RATE")
print(f"  Playlist unique songs matched : {len(matched_pairs) / len(unique_pairs):.1%}")
print(f"  Playlist rows matched         : {matched_rows / total_rows:.1%}")
print(f"  Catalogue songs matched       : {m['idx'].nunique():,} of {engine.size:,}")

# ---- 3. filter sparse users / tracks until stable ----
for _ in range(5):
    m = m[m.groupby("idx")["user_id"].transform("nunique") >= MIN_TRACK_USERS]
    m = m[m.groupby("user_id")["idx"].transform("nunique") >= MIN_USER_TRACKS]
n_users, n_items = m["user_id"].nunique(), m["idx"].nunique()
print(f"\nAfter filtering: {n_users:,} users, {n_items:,} tracks, {len(m):,} interactions")
if n_users < 50 or n_items < 500:
    sys.exit("Too little overlap to train on. Lower MIN_* above.")

u_codes, _ = pd.factorize(m["user_id"])
full = csr_matrix((np.ones(len(m), np.float32), (u_codes, m["idx"].to_numpy())),
                  shape=(n_users, engine.size))
full.sum_duplicates()

# ---- 4. hold out 20% of every user's tracks ----
rng = np.random.default_rng(SEED)
rows, cols_out, vals, test = [], [], [], {}
for u in range(n_users):
    s, e = full.indptr[u], full.indptr[u + 1]
    cols, v = full.indices[s:e], full.data[s:e]
    perm = rng.permutation(len(cols))
    n_test = max(1, int(len(cols) * TEST_FRAC))
    test[u] = set(cols[perm[:n_test]].tolist())
    keep = perm[n_test:]
    rows += [u] * len(keep)
    cols_out += cols[keep].tolist()
    vals += v[keep].tolist()
train = csr_matrix((vals, (rows, cols_out)), shape=full.shape)

save_npz("data/full.npz", full)
save_npz("data/train.npz", train)
with open("data/test.pkl", "wb") as f:
    pickle.dump(test, f)
print("Saved data/full.npz, data/train.npz, data/test.pkl")