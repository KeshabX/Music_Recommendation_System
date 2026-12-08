"""
Step 2: tune alpha/beta/gamma on the hidden 20% of each user's tracks.

Run:  python evaluate.py
Makes weights.json (best weights by NDCG@10), which app.py loads.
"""
import json
import pickle

import numpy as np
from scipy.sparse import load_npz

from hybrid import HybridRecommender, combine
from recommender import Recommender

K = 10

train = load_npz("data/train.npz")
full = load_npz("data/full.npz")
with open("data/test.pkl", "rb") as f:
    test = pickle.load(f)

# candidate pool = every track that appears anywhere in the matched data,
# so a hidden test track is always a possible answer
pool = np.flatnonzero(np.asarray((full > 0).sum(axis=0)).ravel() > 0)
pos = {int(t): i for i, t in enumerate(pool)}
print(f"{train.shape[0]} users, candidate pool of {len(pool):,} tracks")

engine = Recommender("dataset.csv")
model = HybridRecommender(engine, train, pool=pool)

# compute each user's three score arrays once, then reuse them for every weight combo
cache = []
for u in sorted(test):
    (cf, ct, se, has), seen = model.user_components(u)
    seen_mask = np.zeros(len(pool), bool)
    seen_mask[[pos[int(i)] for i in seen if int(i) in pos]] = True
    hidden = np.array([pos[t] for t in test[u] if t in pos])
    cache.append((cf, ct, se, has, seen_mask, hidden, len(test[u])))

DISCOUNT = 1.0 / np.log2(np.arange(2, K + 2))


def evaluate(w):
    p, r, n = [], [], []
    for cf, ct, se, has, seen_mask, hidden, n_test in cache:
        score = combine(cf, ct, se, has, w)
        score[seen_mask] = -np.inf                      # don't recommend what they already played
        top = np.argpartition(-score, K)[:K]
        top = top[np.argsort(-score[top])]
        hit = np.isin(top, hidden)
        p.append(hit.sum() / K)
        r.append(hit.sum() / n_test)
        ideal = DISCOUNT[: min(n_test, K)].sum()
        n.append((hit * DISCOUNT).sum() / ideal)
    return np.mean(p), np.mean(r), np.mean(n)


rows = []
for a in range(11):
    for b in range(11 - a):
        w = (a / 10, b / 10, (10 - a - b) / 10)
        rows.append((w, *evaluate(w)))
rows.sort(key=lambda x: -x[3])

print(f"\n{'alpha':>6}{'beta':>6}{'gamma':>6}   P@{K}    R@{K}    NDCG@{K}")
for w, p, r, n in rows[:8]:
    print(f"{w[0]:6.1f}{w[1]:6.1f}{w[2]:6.1f}   {p:.4f}  {r:.4f}  {n:.4f}")

print("\nSingle signals, for comparison:")
for name, w in [("CF only", (1, 0, 0)), ("Content only", (0, 1, 0)), ("Sent only", (0, 0, 1))]:
    p, r, n = evaluate(w)
    print(f"{name:>13}   {p:.4f}  {r:.4f}  {n:.4f}")

best = rows[0][0]
with open("weights.json", "w") as f:
    json.dump({"alpha": best[0], "beta": best[1], "gamma": best[2]}, f)
print(f"\nSaved weights.json -> alpha={best[0]}, beta={best[1]}, gamma={best[2]}")
