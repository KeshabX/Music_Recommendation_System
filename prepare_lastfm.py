"""
Step 1: match Last.fm 1K to your Kaggle catalogue and build the CF matrices.

Run once:  python prepare_lastfm.py
Needs:     data/userid-timestamp-artid-artname-traid-traname.tsv  and  dataset.csv
Makes:     data/full.npz   (users x tracks, play counts, all data -> used by the app)
           data/train.npz  (80% of each user's tracks -> used for tuning)
           data/test.pkl   ({user: set(track indices)} hidden 20%)

Columns of the matrices are row numbers of Recommender.df, so they line up
with your content features without any extra mapping.
"""
import pickle
import re
import sys

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, save_npz

from recommender import Recommender

LASTFM = "data/userid-timestamp-artid-artname-traid-traname.tsv"
DATASET = "dataset.csv"
MIN_USER_TRACKS = 10   # drop users with fewer matched tracks
MIN_TRACK_USERS = 3    # drop tracks heard by fewer users
TEST_FRAC = 0.2
SEED = 42


def norm(text: str) -> str:
    """Make 'Song (feat. X) - Remastered 2011' and 'song' produce the same key."""
    text = str(text).casefold()
    text = re.sub(r"[\(\[].*?[\)\]]", "", text)   # (feat. x), [remix]
    text = re.sub(r"\s-\s.*$", "", text)          # " - remastered 2011"
    return re.sub(r"[^a-z0-9]+", "", text)


# ---- 1. read Last.fm in chunks and count plays per (user, artist, track) ----
print("Reading Last.fm (a few minutes)...")
parts = []
reader = pd.read_csv(
    LASTFM, sep="\t", header=None, quoting=3, on_bad_lines="skip", dtype=str,
    names=["user", "ts", "mb_artist", "artist", "mb_track", "track"],
    usecols=["user", "artist", "track"], chunksize=2_000_000,
)
for chunk in reader:
    parts.append(chunk.dropna().groupby(["user", "artist", "track"]).size())
plays = pd.concat(parts).groupby(level=[0, 1, 2]).sum().rename("plays").reset_index()
print(f"  {len(plays):,} distinct (user, artist, track) rows")

plays["key"] = plays["artist"].map(norm) + "|" + plays["track"].map(norm)

# ---- 2. build the same key for the Kaggle catalogue ----
print("Loading catalogue...")
engine = Recommender(DATASET)
df = engine.df
cat = pd.DataFrame({
    "idx": df.index,
    "pop": df["popularity"].to_numpy(),
    "key": df["track_name"].map(norm) + "|" + df["_first_artist"].map(norm),
})
cat = cat.sort_values("pop", ascending=False).drop_duplicates("key")  # keep the most popular version

# ---- 3. join and report the match rate (the important check) ----
m = plays.merge(cat[["key", "idx"]], on="key")
print("\nMATCH RATE")
print(f"  Last.fm unique songs matched : {m['key'].nunique() / plays['key'].nunique():.1%}")
print(f"  Last.fm plays matched        : {m['plays'].sum() / plays['plays'].sum():.1%}")
print(f"  Catalogue songs matched      : {m['idx'].nunique():,} of {engine.size:,}")

m = m.groupby(["user", "idx"], as_index=False)["plays"].sum()

# ---- 4. filter sparse users / tracks until stable ----
for _ in range(5):
    m = m[m.groupby("idx")["user"].transform("nunique") >= MIN_TRACK_USERS]
    m = m[m.groupby("user")["idx"].transform("nunique") >= MIN_USER_TRACKS]
n_users, n_items = m["user"].nunique(), m["idx"].nunique()
print(f"\nAfter filtering: {n_users:,} users, {n_items:,} tracks, {len(m):,} interactions")
if n_users < 50 or n_items < 500:
    sys.exit("Too little overlap to train on. Lower MIN_* above, or try Playlist2vec.")

u_codes, _ = pd.factorize(m["user"])
full = csr_matrix((m["plays"].to_numpy(np.float32), (u_codes, m["idx"].to_numpy())),
                  shape=(n_users, engine.size))

# ---- 5. hold out 20% of every user's tracks ----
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
