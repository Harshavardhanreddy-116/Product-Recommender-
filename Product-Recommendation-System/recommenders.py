"""Four recommenders with the same interface:

    model.fit(train_df)
    model.recommend(user_id, k) -> list of item_ids the user has not rated yet

- Popularity             : most-liked items overall (the baseline to beat)
- ItemKNN                : item-item cosine similarity on the rating matrix
- MatrixFactorization    : explicit-feedback MF with biases, trained by SGD
- Hybrid                 : rank blend of ItemKNN and MF
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix


class _Base:
    def fit(self, train: pd.DataFrame):
        self.users = np.sort(train["user_id"].unique())
        self.items = np.sort(train["item_id"].unique())
        self.u_index = {u: i for i, u in enumerate(self.users)}
        self.i_index = {it: j for j, it in enumerate(self.items)}
        rows = train["user_id"].map(self.u_index).to_numpy()
        cols = train["item_id"].map(self.i_index).to_numpy()
        self.R = csr_matrix((train["rating"].astype(float).to_numpy(), (rows, cols)),
                            shape=(len(self.users), len(self.items)))
        self.seen = {u: set(g) for u, g in train.groupby("user_id")["item_id"]}
        self._fit(train)
        return self

    def _fit(self, train):  # pragma: no cover - overridden
        pass

    def scores(self, user_id) -> np.ndarray:
        raise NotImplementedError

    def recommend(self, user_id, k: int = 10) -> list[int]:
        if user_id not in self.u_index:
            return []
        s = self.scores(user_id).astype(float).copy()
        seen = [self.i_index[i] for i in self.seen.get(user_id, ()) if i in self.i_index]
        s[seen] = -np.inf
        top = np.argpartition(-s, min(k, len(s) - 1))[:k]
        top = top[np.argsort(-s[top])]
        return [int(self.items[j]) for j in top if np.isfinite(s[j])]  # never return already-seen items


class Popularity(_Base):
    """Score = number of 4-5 star ratings."""

    def _fit(self, train):
        liked = (self.R >= 4).astype(float)
        self.pop = np.asarray(liked.sum(axis=0)).ravel()

    def scores(self, user_id):
        return self.pop


class ItemKNN(_Base):
    """Cosine similarity between items (mean-centred per user), keep top-n neighbours."""

    def __init__(self, neighbours: int = 50):
        self.neighbours = neighbours

    def _fit(self, train):
        R = self.R.toarray()
        mask = R > 0
        user_mean = np.where(mask.any(1), R.sum(1) / np.maximum(mask.sum(1), 1), 0)
        C = np.where(mask, R - user_mean[:, None], 0.0)
        norms = np.linalg.norm(C, axis=0) + 1e-9
        S = (C.T @ C) / np.outer(norms, norms)
        np.fill_diagonal(S, 0)
        if self.neighbours < S.shape[0]:  # keep only the strongest neighbours per item
            cut = np.partition(S, -self.neighbours, axis=1)[:, -self.neighbours][:, None]
            S = np.where(S >= cut, S, 0.0)
        self.S = S
        self.C = C

    def scores(self, user_id):
        return self.C[self.u_index[user_id]] @ self.S


class MatrixFactorization(_Base):
    """r_hat(u, i) = mu + b_u + b_i + p_u . q_i, trained by SGD with L2 regularisation."""

    def __init__(self, factors: int = 32, epochs: int = 30, lr: float = 0.01, reg: float = 0.05, seed: int = 42):
        self.factors, self.epochs, self.lr, self.reg, self.seed = factors, epochs, lr, reg, seed

    def _fit(self, train):
        rng = np.random.default_rng(self.seed)
        u = train["user_id"].map(self.u_index).to_numpy()
        i = train["item_id"].map(self.i_index).to_numpy()
        r = train["rating"].astype(float).to_numpy()
        self.mu = r.mean()
        self.bu = np.zeros(len(self.users))
        self.bi = np.zeros(len(self.items))
        self.P = rng.normal(0, 0.1, (len(self.users), self.factors))
        self.Q = rng.normal(0, 0.1, (len(self.items), self.factors))
        self.loss_history = []
        for _ in range(self.epochs):
            order = rng.permutation(len(r))
            sq = 0.0
            for idx in order:
                uu, ii = u[idx], i[idx]
                err = r[idx] - (self.mu + self.bu[uu] + self.bi[ii] + self.P[uu] @ self.Q[ii])
                sq += err * err
                self.bu[uu] += self.lr * (err - self.reg * self.bu[uu])
                self.bi[ii] += self.lr * (err - self.reg * self.bi[ii])
                pu = self.P[uu].copy()
                self.P[uu] += self.lr * (err * self.Q[ii] - self.reg * pu)
                self.Q[ii] += self.lr * (err * pu - self.reg * self.Q[ii])
            self.loss_history.append(np.sqrt(sq / len(r)))

    def predict(self, user_id, item_id) -> float:
        uu, ii = self.u_index.get(user_id), self.i_index.get(item_id)
        if uu is None or ii is None:
            return float(self.mu)
        return float(np.clip(self.mu + self.bu[uu] + self.bi[ii] + self.P[uu] @ self.Q[ii], 1, 5))

    def scores(self, user_id):
        uu = self.u_index[user_id]
        return self.mu + self.bu[uu] + self.bi + self.Q @ self.P[uu]


class Hybrid(_Base):
    """Blend the rank positions of two fitted models (reciprocal-rank style)."""

    def __init__(self, a: _Base, b: _Base, weight_a: float = 0.5):
        self.a, self.b, self.w = a, b, weight_a

    def _fit(self, train):
        self.a.fit(train)
        self.b.fit(train)

    def scores(self, user_id):
        def rank_score(s):
            ranks = np.empty(len(s))
            ranks[np.argsort(-s)] = np.arange(len(s))
            return 1.0 / (ranks + 60)
        return self.w * rank_score(self.a.scores(user_id)) + (1 - self.w) * rank_score(self.b.scores(user_id))
