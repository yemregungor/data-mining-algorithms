"""K-Means clustering written from scratch with NumPy (Lloyd's algorithm).

Steps, as described in the book (chapter 11):

1. choose K starting centroids,
2. assign every point to its nearest centroid,
3. move every centroid to the mean of the points assigned to it,
4. repeat 2-3 until the centroids stop moving (or ``max_iter`` is reached).

Starting centroids can be picked at random or with k-means++ (Arthur &
Vassilvitskii, 2007), which spreads them out and usually converges faster to a
better solution. Because the result depends on the start, the algorithm is run
``n_init`` times and the run with the lowest inertia (within-cluster sum of
squares, the "WCSS" of the elbow method) is kept.
"""

from __future__ import annotations

import numpy as np

__all__ = ["KMeans", "elbow"]


def _sq_distances(X: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """Squared Euclidean distances, shape (n_samples, n_centers)."""
    d = (X ** 2).sum(axis=1)[:, None] - 2.0 * X @ centers.T + (centers ** 2).sum(axis=1)[None, :]
    return np.maximum(d, 0.0)


class KMeans:
    """K-Means clustering.

    Parameters
    ----------
    n_clusters : int
        Number of clusters K.
    init : {"k-means++", "random"} or array of shape (K, n_features)
        How to choose the starting centroids.
    n_init : int
        Number of runs with different starts; the best (lowest inertia) is kept.
        Ignored (set to 1) when ``init`` is an array.
    max_iter : int
        Maximum number of assign / update iterations per run.
    tol : float
        Stop when no centroid moves more than ``tol`` (squared distance, relative to
        the data's variance, like scikit-learn).
    random_state : int or None
        Seed for reproducible results.
    record_history : bool
        Keep the centroids and labels of every iteration of the best run in
        ``history_`` (used for the animation).
    """

    def __init__(self, n_clusters: int = 3, init="k-means++", n_init: int = 10,
                 max_iter: int = 300, tol: float = 1e-4, random_state=None,
                 record_history: bool = False):
        self.n_clusters = n_clusters
        self.init = init
        self.n_init = n_init
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.record_history = record_history

    # ------------------------------------------------------------------ init
    def _init_centers(self, X: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        n, k = len(X), self.n_clusters
        if isinstance(self.init, str) and self.init == "random":
            return X[rng.choice(n, size=k, replace=False)].copy()
        if isinstance(self.init, str) and self.init == "k-means++":
            centers = np.empty((k, X.shape[1]))
            centers[0] = X[rng.integers(n)]
            closest = _sq_distances(X, centers[:1]).ravel()
            n_trials = 2 + int(np.log(k))          # greedy k-means++, as in scikit-learn
            for c in range(1, k):
                total = closest.sum()
                if total == 0:                      # all points already sit on a center
                    centers[c:] = X[rng.choice(n, size=k - c)]
                    break
                candidates = rng.choice(n, size=n_trials, p=closest / total)
                cand_dist = np.minimum(closest[None, :], _sq_distances(X, X[candidates]).T)
                best = int(np.argmin(cand_dist.sum(axis=1)))
                centers[c] = X[candidates[best]]
                closest = cand_dist[best]
            return centers
        centers = np.asarray(self.init, dtype=float)
        if centers.shape != (k, X.shape[1]):
            raise ValueError(f"init array must have shape {(k, X.shape[1])}, got {centers.shape}")
        return centers.copy()

    # ------------------------------------------------------------------- fit
    def fit(self, X):
        X = np.asarray(X, dtype=float)
        if self.n_clusters < 1 or self.n_clusters > len(X):
            raise ValueError("n_clusters must be between 1 and n_samples")
        rng = np.random.default_rng(self.random_state)
        tol = self.tol * np.mean(np.var(X, axis=0))
        n_init = 1 if not isinstance(self.init, str) else self.n_init

        best = None
        for _ in range(n_init):
            run = self._single_run(X, self._init_centers(X, rng), tol, rng)
            if best is None or run[2] < best[2]:
                best = run
        self.cluster_centers_, self.labels_, self.inertia_, self.n_iter_, history = best
        if self.record_history:
            self.history_ = history
        return self

    def _single_run(self, X, centers, tol, rng):
        history = []
        for it in range(1, self.max_iter + 1):
            dist = _sq_distances(X, centers)
            labels = dist.argmin(axis=1)
            if self.record_history:
                history.append((centers.copy(), labels.copy()))
            new_centers = np.empty_like(centers)
            for c in range(self.n_clusters):
                members = X[labels == c]
                if len(members):
                    new_centers[c] = members.mean(axis=0)
                else:                               # empty cluster: restart it at the worst-fit point
                    far = dist[np.arange(len(X)), labels].argmax()
                    new_centers[c] = X[far]
            shift = ((new_centers - centers) ** 2).sum(axis=1).max()
            centers = new_centers
            if shift <= tol:
                break
        labels = _sq_distances(X, centers).argmin(axis=1)
        inertia = float(((X - centers[labels]) ** 2).sum())
        if self.record_history:
            history.append((centers.copy(), labels.copy()))
        return centers, labels, inertia, it, history

    # --------------------------------------------------------------- predict
    def predict(self, X) -> np.ndarray:
        return _sq_distances(np.asarray(X, dtype=float), self.cluster_centers_).argmin(axis=1)

    def fit_predict(self, X) -> np.ndarray:
        return self.fit(X).labels_


def elbow(X, k_values=range(1, 11), **kwargs) -> list[float]:
    """Inertia (WCSS) for each K, for the elbow method."""
    return [KMeans(n_clusters=k, **kwargs).fit(X).inertia_ for k in k_values]
