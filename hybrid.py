"""
Hybrid recommender:  score = alpha*CF + beta*Content + gamma*Sent

It wraps your existing Recommender (for the content features and track table)
and adds a Neural Collaborative Filtering model (see ncf.py) trained on user-song data.
"""
import json
import os

import numpy as np
from sklearn.preprocessing import normalize

from ncf import NCF

# (target valence, target energy) for each mood the user can pick
MOODS = {
    "happy": (0.85, 0.75),
    "calm": (0.50, 0.25),
    "sad": (0.20, 0.30),
    "energetic": (0.70, 0.95),
}
DEFAULT_WEIGHTS = (0.5, 0.3, 0.2)


def load_weights(path: str = "weights.json"):
    if os.path.exists(path):
        with open(path) as f:
            d = json.load(f)
        return (d["alpha"], d["beta"], d["gamma"])
    return DEFAULT_WEIGHTS


def minmax(x: np.ndarray) -> np.ndarray:
    lo, hi = float(x.min()), float(x.max())
    return (x - lo) / (hi - lo) if hi > lo else np.zeros_like(x, dtype=float)


def combine(cf, content, sent, has_cf, weights):
    """Blend three already-normalised score arrays (all over the same pool).

    Tracks nobody in the training data listened to have no CF signal, so they
    are scored by content + sentiment alone (weights rescaled to sum to 1).
    With no CF at all (cold start), everything is scored that way.
    """
    a, b, g = weights
    rest = b * content + g * sent
    if b + g < 0.05:
        # weights are (almost) CF-only, so there is nothing to score unseen tracks with.
        # Fall back to content + mood, otherwise every such track scores exactly 0.
        cold = 0.7 * content + 0.3 * sent
    else:
        cold = rest / (b + g)
    if cf is None:
        return cold
    return np.where(has_cf, a * cf + rest, cold)


class HybridRecommender:
    def __init__(self, engine, interactions, weights=DEFAULT_WEIGHTS,
                 pool=None, factors=32, epochs=15):
        self.engine = engine
        self.X = interactions.tocsr()                       # users x tracks (plays)
        self.weights = weights
        self.Xn = normalize(engine.features)                # unit-length content vectors
        self.valence = engine.df["valence"].to_numpy(float)
        self.energy = engine.df["energy"].to_numpy(float)

        self.has_data = np.asarray((self.X > 0).sum(axis=0)).ravel() > 0

        # collaborative filtering: neural CF (NeuMF) trained on the user-track matrix
        self.ncf = NCF(factors=factors, epochs=epochs).fit(self.X)
        item_vecs = self.ncf.item_embeddings()

        self.item_f = normalize(item_vecs)
        self.item_f[~self.has_data] = 0                      # untouched items: no signal
        # candidate tracks: everything by default, or a fixed set (used in evaluation)
        self.pool = np.arange(engine.size) if pool is None else np.asarray(pool)

    # ---------------------------------------------------------- the 3 signals
    def _content(self, idx, w):
        feats = self.engine.features[idx]
        p = np.asarray(feats.multiply(w[:, None]).sum(axis=0)).ravel()
        n = np.linalg.norm(p)
        return self.Xn @ (p / n) if n else np.zeros(self.engine.size)

    def _sent(self, idx, w, mood):
        if mood in MOODS:
            tv, te = MOODS[mood]
        else:  # no mood chosen: stay close to the valence/energy of what they like
            tv = np.average(self.valence[idx], weights=w)
            te = np.average(self.energy[idx], weights=w)
        dist = np.sqrt(((self.valence - tv) ** 2 + (self.energy - te) ** 2) / 2)
        return 1.0 - dist

    def _components(self, idx, w, cf_vec, mood):
        pool = self.pool
        cf = None if cf_vec is None else minmax(cf_vec[pool])
        return (cf, minmax(self._content(idx, w)[pool]),
                minmax(self._sent(idx, w, mood)[pool]), self.has_data[pool])

    def _user_cf(self, u):
        """NCF score for every track for known user u."""
        return self.ncf.score_user(u, self.has_data)

    # ------------------------------------------------------------- for users
    def user_components(self, u, mood=None):
        """Normalised (cf, content, sent, has_cf) for a known Last.fm user, plus their tracks."""
        s, e = self.X.indptr[u], self.X.indptr[u + 1]
        idx = self.X.indices[s:e]
        w = 1.0 + np.log1p(self.X.data[s:e])
        cf_vec = self._user_cf(u)
        cf_vec[~self.has_data] = cf_vec[self.has_data].min()
        return self._components(idx, w, cf_vec, mood), idx

    def recommend_for_user(self, u, top_n=10, mood=None, weights=None):
        (cf, ct, se, has), idx = self.user_components(u, mood)
        score = combine(cf, ct, se, has, weights or self.weights)
        return self._top(score, set(idx.tolist()), top_n)

    # ------------------------------------------------- for songs picked in UI
    def recommend_from_seeds(self, track_ids, top_n=10, mood=None,
                             exclude_same_artist=False, weights=None):
        """New user with no history: they pick songs, we treat them as their taste.

        Content and Sent use the picked songs' features. CF becomes item-item:
        tracks whose listener-pattern vectors are close to the picked tracks.
        """
        idx = [self.engine.id_to_index[t] for t in track_ids if t in self.engine.id_to_index]
        if not idx:
            raise ValueError("None of the selected tracks were found in the dataset.")
        idx_arr = np.array(idx)
        with_cf = [i for i in idx if self.has_data[i]]
        cf_vec = self.item_f[with_cf].mean(axis=0) @ self.item_f.T if with_cf else None

        cf, ct, se, has = self._components(idx_arr, np.ones(len(idx)), cf_vec, mood)
        score = combine(cf, ct, se, has, weights or self.weights)
        df = self.engine.df
        skip = {df.at[i, "_first_artist"] for i in idx} if exclude_same_artist else set()
        return self._top(score, set(idx), top_n, skip)

    # ------------------------------------------------------------------ rank
    def _top(self, score, exclude, top_n, skip_artists=()):
        df = self.engine.df
        seen_keys = {df.at[i, "_key"] for i in exclude}
        out = []
        for j in np.argsort(-score):
            i = int(self.pool[j])
            key = df.at[i, "_key"]
            if i in exclude or key in seen_keys:
                continue
            if df.at[i, "_first_artist"] in skip_artists:
                continue
            seen_keys.add(key)
            out.append(self.engine._row_to_dict(i, float(score[j])))  # "similarity" = blended score
            if len(out) == top_n:
                break
        return out
