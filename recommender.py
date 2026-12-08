"""
Recommendation engine.

This is the logic from your notebook (same preprocessing, same feature
weights, same cosine KNN), wrapped in a class so the web server can load it
once at startup and reuse it for every request.
"""
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import MultiLabelBinarizer, OneHotEncoder, RobustScaler

NUMERIC_FEATURES = [
    "danceability", "energy", "loudness", "speechiness", "acousticness",
    "instrumentalness", "liveness", "valence", "tempo",
]
CATEGORICAL_FEATURES = ["explicit", "key", "mode", "time_signature"]

NUMERIC_WEIGHT = 1.0
CATEGORICAL_WEIGHT = 0.5
GENRE_WEIGHT = 1.5


def _clean_artists(value: str) -> str:
    """The dataset separates artists with ';'. Show them as 'A, B'."""
    return ", ".join(part.strip() for part in str(value).split(";"))


class Recommender:
    def __init__(self, csv_path: str):
        df = pd.read_csv(csv_path)
        df = df.drop(columns=["Unnamed: 0"], errors="ignore")
        df = df.dropna(subset=["track_id", "track_name", "artists"]).copy()
        df["track_genre"] = df["track_genre"].astype(str)

        # One row per track_id, with all of its genres collected in a list
        aggregation = {
            col: "first" for col in df.columns if col not in ["track_id", "track_genre"]
        }
        aggregation["track_genre"] = lambda x: sorted(set(x))
        df = df.groupby("track_id", as_index=False).agg(aggregation)
        df = df.rename(columns={"track_genre": "genres"}).reset_index(drop=True)

        df["duration_log"] = np.log1p(df["duration_ms"] / 60000)

        numeric_cols = NUMERIC_FEATURES + ["duration_log"]
        numeric = csr_matrix(RobustScaler().fit_transform(df[numeric_cols]))
        categorical = OneHotEncoder(handle_unknown="ignore", sparse_output=True).fit_transform(
            df[CATEGORICAL_FEATURES].astype(str)
        )
        genres = MultiLabelBinarizer(sparse_output=True).fit_transform(df["genres"])

        self.features = hstack([
            numeric * NUMERIC_WEIGHT,
            categorical * CATEGORICAL_WEIGHT,
            genres * GENRE_WEIGHT,
        ]).tocsr()

        self.knn = NearestNeighbors(metric="cosine", algorithm="brute", n_jobs=-1)
        self.knn.fit(self.features)

        # Lookup helpers
        df["artists_display"] = df["artists"].map(_clean_artists)
        df["_name"] = df["track_name"].astype(str).str.casefold()
        df["_search"] = (df["track_name"].astype(str) + " " + df["artists_display"]).str.casefold()
        df["_first_artist"] = df["artists"].astype(str).str.split(";").str[0].str.strip().str.casefold()
        df["_key"] = df["_name"] + "|" + df["_first_artist"]

        self.df = df
        self.id_to_index = {tid: i for i, tid in enumerate(df["track_id"])}

        # Artist index: one entry per artist, including features on other people's songs
        pairs = pd.DataFrame({"idx": df.index, "artist": df["artists"].astype(str).str.split(";")})
        pairs = pairs.explode("artist")
        pairs["artist"] = pairs["artist"].str.strip()
        pairs = pairs[pairs["artist"] != ""]
        pairs["_a"] = pairs["artist"].str.casefold()
        self.artist_tracks = pairs.groupby("_a")["idx"].apply(list).to_dict()
        self.artist_table = (
            pairs.groupby("_a")
            .agg(name=("artist", "first"), tracks=("idx", "size"))
            .reset_index()
        )

    # ------------------------------------------------------------------ utils
    def _row_to_dict(self, i: int, similarity: float | None = None) -> dict:
        row = self.df.iloc[i]
        out = {
            "id": row["track_id"],
            "name": row["track_name"],
            "artists": row["artists_display"],
            "genres": list(row["genres"]),
            "popularity": int(row["popularity"]),
            "spotify_url": f"https://open.spotify.com/track/{row['track_id']}",
        }
        if similarity is not None:
            out["similarity"] = round(float(similarity), 4)
        return out

    @property
    def size(self) -> int:
        return len(self.df)

    # ----------------------------------------------------------------- search
    def search(self, query: str, limit: int = 8) -> list[dict]:
        """Find tracks whose title or artist contains every word in the query."""
        query = query.strip().casefold()
        if len(query) < 2:
            return []

        mask = pd.Series(True, index=self.df.index)
        for token in query.split():
            mask &= self.df["_search"].str.contains(token, regex=False)

        hits = self.df[mask].copy()
        if hits.empty:
            return []

        # exact title first, then titles that start with the query, then the rest
        hits["_rank"] = 2
        hits.loc[hits["_name"].str.startswith(query), "_rank"] = 1
        hits.loc[hits["_name"] == query, "_rank"] = 0
        hits = hits.sort_values(["_rank", "popularity"], ascending=[True, False])

        # the same song often appears on several albums: keep the most popular
        hits = hits.drop_duplicates("_key").head(limit)
        return [self._row_to_dict(i) for i in hits.index]

    # ----------------------------------------------------------------- artists
    def search_artists(self, query: str, limit: int = 3) -> list[dict]:
        """Find artists whose name contains every word in the query."""
        query = query.strip().casefold()
        if len(query) < 2:
            return []

        table = self.artist_table
        mask = pd.Series(True, index=table.index)
        for token in query.split():
            mask &= table["_a"].str.contains(token, regex=False)

        hits = table[mask].copy()
        if hits.empty:
            return []

        hits["_rank"] = 2
        hits.loc[hits["_a"].str.startswith(query), "_rank"] = 1
        hits.loc[hits["_a"] == query, "_rank"] = 0
        hits = hits.sort_values(["_rank", "tracks"], ascending=[True, False]).head(limit)
        return [{"name": r["name"], "tracks": int(r["tracks"])} for _, r in hits.iterrows()]

    def artist_top_tracks(self, name: str, limit: int = 10) -> dict | None:
        """Most popular songs by (or featuring) an artist, without repeat versions."""
        indices = self.artist_tracks.get(name.strip().casefold())
        if not indices:
            return None

        songs = self.df.loc[indices].sort_values("popularity", ascending=False)
        songs = songs.drop_duplicates("_key").head(limit)
        display_name = self.artist_table.loc[
            self.artist_table["_a"] == name.strip().casefold(), "name"
        ].iloc[0]
        return {
            "artist": display_name,
            "total_tracks": len(set(self.df.loc[indices, "_key"])),
            "results": [self._row_to_dict(i) for i in songs.index],
        }

    # -------------------------------------------------------------- recommend
    def recommend(
        self,
        track_ids: list[str],
        top_n: int = 10,
        exclude_same_artist: bool = False,
    ) -> list[dict]:
        """Recommend songs closest to the average of the given tracks."""
        indices = [self.id_to_index[t] for t in track_ids if t in self.id_to_index]
        if not indices:
            raise ValueError("None of the selected tracks were found in the dataset.")

        profile = csr_matrix(np.asarray(self.features[indices].mean(axis=0)).reshape(1, -1))

        # Ask for plenty of neighbours: some get dropped as duplicates or same-artist
        k = min(max(top_n * 10, 100) + len(indices), self.size)
        distances, neighbours = self.knn.kneighbors(profile, n_neighbors=k)

        seed_keys = {self.df.at[i, "_key"] for i in indices}
        seed_artists = {self.df.at[i, "_first_artist"] for i in indices}
        seen = set(seed_keys)
        results = []

        for distance, idx in zip(distances[0], neighbours[0]):
            if idx in indices:
                continue
            key = self.df.at[idx, "_key"]
            if key in seen:  # same song re-released on another album
                continue
            if exclude_same_artist and self.df.at[idx, "_first_artist"] in seed_artists:
                continue
            seen.add(key)
            results.append(self._row_to_dict(idx, 1 - distance))
            if len(results) == top_n:
                break

        return results