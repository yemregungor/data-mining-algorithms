import numpy as np
import pytest
from sklearn.cluster import KMeans as SkKMeans
from sklearn.datasets import load_iris, make_blobs
from sklearn.metrics import adjusted_rand_score

from kmeans.kmeans import KMeans, elbow

X_IRIS, Y_IRIS = load_iris(return_X_y=True)


def test_same_start_gives_same_result_as_sklearn():
    start = X_IRIS[[0, 50, 100]]
    ours = KMeans(3, init=start).fit(X_IRIS)
    sk = SkKMeans(3, init=start, n_init=1).fit(X_IRIS)
    assert np.allclose(ours.cluster_centers_, sk.cluster_centers_)
    assert np.array_equal(ours.labels_, sk.labels_)
    assert ours.inertia_ == pytest.approx(sk.inertia_)
    assert ours.n_iter_ == sk.n_iter_


def test_kmeans_plus_plus_inertia_matches_sklearn_on_iris():
    ours = KMeans(3, random_state=0).fit(X_IRIS)
    sk = SkKMeans(3, n_init=10, random_state=0).fit(X_IRIS)
    assert ours.inertia_ <= sk.inertia_ * 1.01
    assert adjusted_rand_score(ours.labels_, sk.labels_) == pytest.approx(1.0)


def test_recovers_well_separated_blobs():
    X, y = make_blobs(2000, centers=5, cluster_std=0.8, random_state=1)
    model = KMeans(5, random_state=0).fit(X)
    assert adjusted_rand_score(y, model.labels_) > 0.95
    assert model.inertia_ <= SkKMeans(5, n_init=10, random_state=0).fit(X).inertia_ * 1.01


def test_reproducible_with_seed():
    a = KMeans(4, random_state=42).fit(X_IRIS)
    b = KMeans(4, random_state=42).fit(X_IRIS)
    assert np.array_equal(a.labels_, b.labels_)


def test_random_init_can_get_stuck_and_n_init_fixes_it():
    single = [KMeans(3, init="random", n_init=1, random_state=s).fit(X_IRIS).inertia_ for s in range(10)]
    best_of_10 = KMeans(3, init="random", n_init=10, random_state=0).fit(X_IRIS).inertia_
    assert max(single) > 100          # some starts end in a poor local minimum
    assert best_of_10 < 79            # best of 10 runs reaches the optimum (78.85)


def test_inertia_is_sum_of_squared_distances_and_predict_agrees():
    model = KMeans(3, random_state=0).fit(X_IRIS)
    manual = ((X_IRIS - model.cluster_centers_[model.labels_]) ** 2).sum()
    assert model.inertia_ == pytest.approx(manual)
    assert np.array_equal(model.predict(X_IRIS), model.labels_)


def test_elbow_curve_decreases():
    wcss = elbow(X_IRIS, range(1, 9), random_state=0)
    assert all(a >= b for a, b in zip(wcss, wcss[1:]))
    assert wcss[0] == pytest.approx(((X_IRIS - X_IRIS.mean(axis=0)) ** 2).sum())


def test_history_is_recorded():
    model = KMeans(3, init="random", n_init=1, random_state=2, record_history=True).fit(X_IRIS)
    assert len(model.history_) == model.n_iter_ + 1
    assert np.allclose(model.history_[-1][0], model.cluster_centers_)


def test_invalid_arguments():
    with pytest.raises(ValueError):
        KMeans(0).fit(X_IRIS)
    with pytest.raises(ValueError):
        KMeans(3, init=np.zeros((2, 4))).fit(X_IRIS)
