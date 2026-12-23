"""
Neural Collaborative Filtering (NeuMF, He et al. 2017) for the Last.fm matrix.

Two paths run side by side and are fused at the end:
  * GMF : element-wise product of user and item embeddings (a learned dot product)
  * MLP : user and item embeddings concatenated, passed through dense layers
The model is trained on implicit feedback: every (user, track) with plays is a
positive, and random tracks the user never played are sampled as negatives.

Used by hybrid.py when CF_BACKEND=ncf. Needs:  pip install torch
"""
import numpy as np
import torch
import torch.nn as nn


class _NeuMF(nn.Module):
    def __init__(self, n_users, n_items, k=32, hidden=(64, 32, 16)):
        super().__init__()
        self.user_gmf = nn.Embedding(n_users, k)
        self.item_gmf = nn.Embedding(n_items, k)
        self.user_mlp = nn.Embedding(n_users, k)
        self.item_mlp = nn.Embedding(n_items, k)
        layers, d = [], 2 * k
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        self.mlp = nn.Sequential(*layers)
        self.out = nn.Linear(k + d, 1)
        for emb in (self.user_gmf, self.item_gmf, self.user_mlp, self.item_mlp):
            nn.init.normal_(emb.weight, std=0.05)

    def forward(self, u, i):
        gmf = self.user_gmf(u) * self.item_gmf(i)
        mlp = self.mlp(torch.cat([self.user_mlp(u), self.item_mlp(i)], dim=-1))
        return self.out(torch.cat([gmf, mlp], dim=-1)).squeeze(-1)


class NCF:
    def __init__(self, factors=32, epochs=15, neg_ratio=4, lr=1e-3, batch=4096,
                 weight_decay=1e-6, seed=42, verbose=True):
        self.factors, self.epochs, self.neg_ratio = factors, epochs, neg_ratio
        self.lr, self.batch, self.wd = lr, batch, weight_decay
        self.seed, self.verbose = seed, verbose
        self.model = None
        self.n_items = 0

    # ---------------------------------------------------------------- train
    def fit(self, X):
        """X: scipy sparse users x tracks matrix (play counts)."""
        X = X.tocsr()
        n_users, self.n_items = X.shape
        coo = X.tocoo()
        pos_u, pos_i = coo.row.astype(np.int64), coo.col.astype(np.int64)

        # negatives are drawn only from tracks somebody played, so the model
        # does not just learn "tracks with no data are bad"
        pool = np.flatnonzero(np.asarray((X > 0).sum(axis=0)).ravel() > 0)
        keys = np.sort(pos_u * self.n_items + pos_i)

        def is_positive(u, i):
            k = u * self.n_items + i
            j = np.minimum(np.searchsorted(keys, k), len(keys) - 1)
            return keys[j] == k

        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        self.model = _NeuMF(n_users, self.n_items, self.factors)
        opt = torch.optim.Adam(self.model.parameters(), lr=self.lr, weight_decay=self.wd)
        loss_fn = nn.BCEWithLogitsLoss()

        for epoch in range(self.epochs):
            neg_u = np.repeat(pos_u, self.neg_ratio)
            neg_i = rng.choice(pool, size=len(neg_u))
            bad = is_positive(neg_u, neg_i)                 # re-draw negatives that were real plays
            if bad.any():
                neg_i[bad] = rng.choice(pool, size=int(bad.sum()))

            users = np.concatenate([pos_u, neg_u])
            items = np.concatenate([pos_i, neg_i])
            labels = np.concatenate([np.ones(len(pos_u)), np.zeros(len(neg_u))]).astype(np.float32)
            order = rng.permutation(len(users))
            users, items, labels = users[order], items[order], labels[order]

            self.model.train()
            total = 0.0
            for s in range(0, len(users), self.batch):
                u = torch.from_numpy(users[s:s + self.batch])
                i = torch.from_numpy(items[s:s + self.batch])
                y = torch.from_numpy(labels[s:s + self.batch])
                opt.zero_grad()
                loss = loss_fn(self.model(u, i), y)
                loss.backward()
                opt.step()
                total += loss.item() * len(u)
            if self.verbose:
                print(f"  NCF epoch {epoch + 1}/{self.epochs}  loss {total / len(users):.4f}")
        self.model.eval()
        return self

    # ------------------------------------------------------------ inference
    def item_embeddings(self):
        """GMF item vectors (dot-product space): used for item-item similarity."""
        return self.model.item_gmf.weight.detach().numpy().copy()

    def score_user(self, u, mask):
        """Predicted preference of user u for every track.
        mask: boolean array, True for tracks that have training data.
        Tracks outside the mask get the lowest score."""
        idx = np.flatnonzero(mask)
        with torch.no_grad():
            users = torch.full((len(idx),), int(u), dtype=torch.long)
            items = torch.from_numpy(idx.astype(np.int64))
            s = self.model(users, items).numpy()
        out = np.full(self.n_items, s.min(), dtype=np.float32)
        out[idx] = s
        return out
