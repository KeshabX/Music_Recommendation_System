"""Run:  python check_overlap.py   (from the project folder)
Shows how many catalogue songs have an artist that Last.fm 1K users listened to."""
import re

import pandas as pd

from recommender import Recommender

LASTFM = "data/userid-timestamp-artid-artname-traid-traname.tsv"


def norm(text):
    return re.sub(r"[^a-z0-9]+", "", str(text).casefold())


artists = set()
reader = pd.read_csv(LASTFM, sep="\t", header=None, quoting=3, on_bad_lines="skip",
                     dtype=str, usecols=[3], chunksize=2_000_000)
for chunk in reader:
    artists.update(chunk[3].dropna().unique())
lastfm = {norm(a) for a in artists}
print(f"Last.fm artists: {len(lastfm):,}")

df = Recommender("dataset.csv").df
first = df["_first_artist"].map(norm)
hit = first.isin(lastfm)
print(f"Catalogue songs whose first artist is in Last.fm: {hit.sum():,} of {len(df):,} ({hit.mean():.1%})")
print(f"Catalogue artists matched: {first[hit].nunique():,} of {first.nunique():,}")
