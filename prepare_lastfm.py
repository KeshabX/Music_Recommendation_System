"""
Step 1: match Last.fm 1K listening history to the Spotify catalogue and
write the files evaluate.py needs:

    data/train.npz   users x catalogue-tracks (80% of each user's tracks)
    data/full.npz    users x catalogue-tracks (everything)
    data/test.pkl    {user_row: [held-out track columns]}

Run:  python prepare_lastfm.py      (from the project folder)

MODE = "song"   -> match on (first artist, track title). Most accurate.
MODE = "artist" -> if song overlap is too small, match on artist only: a user
                   who played an artist is credited with that artist's
                   catalogue tracks. Weaker signal, but gives you data.
"""
import os
import pickle
import re
import unicodedata
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, save_npz

from recommender import Recommender

LASTFM = "data/userid-timestamp-artid-artname-traid-traname.tsv"
CATALOGUE = "dataset.csv"

MODE = "song"            # "song" or "artist"
MIN_USER_TRACKS = 10     # a user needs at least this many matched tracks
MIN_TRACK_USERS = 2      # a track needs at least this many listeners
TEST_FRAC = 0.2          # share of each user's tracks hidden for testing
BINARY = False           # True -> store 1 instead of play counts
SEED = 42
CHUNK = 2_000_000


# ---------- name normalisation (applied identically to both datasets) ----------
def _fold(text):
    text = unicodedata.normalize("NFKD", str(text))
    text = "".join(c for c in text if not unicodedata.combining(c))
    return text.casefold()


@lru_cache(maxsize=None)
def norm_artist(text):
    s = _fold(text)
    s = re.sub(r"^the\s+", "", s)
    return re.sub(r"[\W_]+", "", s)


@lru_cache(maxsize=None)
def norm_track(text):
    s = _fold(text)
    s = re.sub(r"\(.*?\)|\[.*?\]", " ", s)       # (feat. X), (Remastered 2011)
    s = re.split(r"\s-\s", s)[0]                 # "Song - Remastered 2011"
    s = re.sub(r"\b(feat|ft|featuring)\b.*$", "", s)
    return re.sub(r"[\W_]+", "", s)


# ---------- catalogue ----------
print("Loading catalogue...")
df = Recommender(CATALOGUE).df
n_tracks = len(df)
if not (df.index == np.arange(n_tracks)).all():
    print("WARNING: catalogue index is not 0..n-1; columns use row position.")

title_col = next((c for c in df.columns
                  if c.lower() in ("track_name", "name", "title", "song", "track")), None)
if title_col is None:
    raise SystemExit(f"Can't find the track title column. Columns are: {list(df.columns)}")

cat = pd.DataFrame({
    "a": df["_first_artist"].map(norm_artist).values,
    "t": df[title_col].map(norm_track).values,
    "idx": np.arange(n_tracks),
})
cat = cat[(cat.a != "") & (cat.t != "")]

if MODE == "song":
    cat["key"] = cat.a + "|" + cat.t
    lookup = cat.drop_duplicates("key")[["key", "idx"]]   # one column per song
else:
    lookup = cat.rename(columns={"a": "key"})[["key", "idx"]]
valid = set(lookup["key"])
print(f"  {n_tracks:,} catalogue tracks, {len(valid):,} distinct {MODE} keys")

# ---------- Last.fm ----------
print("Reading Last.fm (a few minutes)...")
frames, total_rows, kept_rows = [], 0, 0
reader = pd.read_csv(LASTFM, sep="\t", header=None, quoting=3, on_bad_lines="skip",
                     dtype=str, usecols=[0, 3, 5], chunksize=CHUNK,
                     encoding_errors="replace")
for chunk in reader:
    chunk = chunk.dropna()
    total_rows += len(chunk)
    art = chunk[3].map(norm_artist)
    key = art + "|" + chunk[5].map(norm_track) if MODE == "song" else art
    keep = key.isin(valid)
    kept_rows += int(keep.sum())
    if keep.any():
        part = pd.DataFrame({"user": chunk[0][keep], "key": key[keep]})
        frames.append(part.groupby(["user", "key"]).size().rename("n").reset_index())
    print(f"  {total_rows:,} rows read, {kept_rows:,} matched", end="\r")
print()

if not frames:
    raise SystemExit("Nothing matched at all. Try MODE = 'artist', or send me the "
                     "first rows of both files.")

plays = pd.concat(frames).groupby(["user", "key"], as_index=False)["n"].sum()
plays = plays.merge(lookup, on="key")            # -> user, key, n, idx

print("\nMATCH RATE")
print(f"  Last.fm plays matched        : {kept_rows / total_rows:.1%}")
print(f"  Catalogue songs matched      : {plays.idx.nunique():,} of {n_tracks:,}")

# ---------- filter ----------
for _ in range(3):
    uc = plays.groupby("user")["idx"].nunique()
    plays = plays[plays.user.isin(uc[uc >= MIN_USER_TRACKS].index)]
    tc = plays.groupby("idx")["user"].nunique()
    plays = plays[plays.idx.isin(tc[tc >= MIN_TRACK_USERS].index)]

n_users = plays.user.nunique()
print(f"\nAfter filtering: {n_users:,} users, {plays.idx.nunique():,} tracks, "
      f"{len(plays):,} interactions")
if n_users == 0:
    raise SystemExit("Too little overlap. Set MODE = 'artist' or lower MIN_USER_TRACKS.")

# ---------- matrices ----------
rows = pd.factorize(plays.user)[0]
cols = plays.idx.to_numpy()
vals = np.ones(len(plays), np.float32) if BINARY else plays.n.to_numpy(np.float32)
full = csr_matrix((vals, (rows, cols)), shape=(n_users, n_tracks))
full.sum_duplicates()
full.sort_indices()

# hide TEST_FRAC of every user's tracks
rng = np.random.default_rng(SEED)
mask = np.ones(full.nnz, bool)
test = {}
for u in range(n_users):
    s, e = full.indptr[u], full.indptr[u + 1]
    n_u = e - s
    n_test = max(1, int(round(n_u * TEST_FRAC)))
    pick = rng.choice(n_u, size=n_test, replace=False)
    mask[s + pick] = False
    test[u] = [int(c) for c in full.indices[s + pick]]

train = full.copy()
train.data[~mask] = 0
train.eliminate_zeros()

os.makedirs("data", exist_ok=True)
save_npz("data/train.npz", train)
save_npz("data/full.npz", full)
with open("data/test.pkl", "wb") as f:
    pickle.dump(test, f)

print(f"\nSaved data/train.npz ({train.nnz:,} interactions), "
      f"data/full.npz ({full.nnz:,}), data/test.pkl ({len(test):,} users)")
print("Now run:  python evaluate.py")