import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_breast_cancer, load_iris, load_wine
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeClassifier as SkTree

from decision_tree.tree import DecisionTreeClassifier, entropy, gini, information_gain

GOLF = pd.read_csv("data/golf.csv")
X_GOLF, Y_GOLF = GOLF.drop(columns="play"), GOLF["play"]


# ---- impurity values worked by hand in the book (chapter 10) -------------- #

def test_entropy_book_examples():
    assert entropy([1 / 2, 1 / 3, 1 / 6]) == pytest.approx(1.459, abs=1e-3)
    assert entropy([2, 6]) == pytest.approx(0.81128, abs=1e-5)


def test_entropy_edge_cases():
    assert entropy([5, 0]) == 0.0
    assert entropy([3, 3]) == pytest.approx(1.0)
    assert entropy([0, 0]) == 0.0


def test_gini_values():
    assert gini([9, 5]) == pytest.approx(1 - (9 / 14) ** 2 - (5 / 14) ** 2)
    assert gini([4, 0]) == 0.0
    assert gini([1, 1]) == pytest.approx(0.5)


def test_golf_root_entropy():
    assert entropy(Y_GOLF.value_counts().to_numpy()) == pytest.approx(0.94, abs=5e-3)


@pytest.mark.parametrize("feature, expected", [
    ("outlook", 0.25), ("temperature", 0.03), ("humidity", 0.09), ("windy", 0.05),
])
def test_golf_information_gain_matches_book(feature, expected):
    assert information_gain(GOLF[feature], Y_GOLF) == pytest.approx(expected, abs=5e-3)


# ---- tree on the golf data ------------------------------------------------ #

def test_golf_tree_matches_book_figure():
    tree = DecisionTreeClassifier().fit(X_GOLF, Y_GOLF)
    root = tree.root_
    assert tree.feature_names_[root.feature] == "outlook"          # highest gain
    assert root.children["overcast"].is_leaf                         # always "play"
    assert tree.feature_names_[root.children["rainy"].feature] == "windy"
    assert tree.feature_names_[root.children["sunny"].feature] == "humidity"
    assert tree.score(X_GOLF, Y_GOLF) == 1.0
    assert tree.get_depth() == 2


def test_predict_new_day_and_unseen_value():
    tree = DecisionTreeClassifier().fit(X_GOLF, Y_GOLF)
    new = pd.DataFrame([["overcast", "hot", "high", "yes"],
                        ["rainy", "mild", "high", "no"],
                        ["snowy", "cool", "low", "no"]], columns=X_GOLF.columns)
    pred = tree.predict(new)
    assert list(pred[:2]) == ["yes", "yes"]
    assert pred[2] == "yes"   # unseen value -> majority class of the node (9 yes / 5 no)


def test_export_text_and_dot():
    tree = DecisionTreeClassifier().fit(X_GOLF, Y_GOLF)
    text = tree.export_text()
    assert "outlook = overcast -> yes (4/4)" in text
    assert tree.export_dot().startswith("digraph Tree")


# ---- numeric features, compared with scikit-learn -------------------------- #

@pytest.mark.parametrize("loader", [load_breast_cancer, load_wine])
@pytest.mark.parametrize("criterion", ["entropy", "gini"])
def test_first_split_identical_to_sklearn(loader, criterion):
    X, y = loader(return_X_y=True)
    ours = DecisionTreeClassifier(criterion=criterion, max_depth=1).fit(X, y)
    sk = SkTree(criterion=criterion, max_depth=1).fit(X, y)
    assert ours.root_.feature == sk.tree_.feature[0]
    assert ours.root_.threshold == pytest.approx(sk.tree_.threshold[0])


@pytest.mark.parametrize("loader", [load_iris, load_breast_cancer, load_wine])
@pytest.mark.parametrize("criterion", ["entropy", "gini"])
def test_cross_validated_accuracy_close_to_sklearn(loader, criterion):
    X, y = loader(return_X_y=True)
    ours, sk = [], []
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(X, y):
        ours.append(DecisionTreeClassifier(criterion=criterion).fit(X[tr], y[tr]).score(X[te], y[te]))
        sk.append(SkTree(criterion=criterion, random_state=0).fit(X[tr], y[tr]).score(X[te], y[te]))
    assert np.mean(ours) > 0.9
    assert abs(np.mean(ours) - np.mean(sk)) < 0.03


def test_max_depth_and_min_samples_leaf():
    X, y = load_iris(return_X_y=True)
    tree = DecisionTreeClassifier(max_depth=2, min_samples_leaf=5).fit(X, y)
    assert tree.get_depth() <= 2

    def leaves(node):
        if node.is_leaf:
            return [node]
        return leaves(node.left) + leaves(node.right)

    assert min(n.n_samples for n in leaves(tree.root_)) >= 5


def test_predict_proba_rows_sum_to_one():
    X, y = load_iris(return_X_y=True)
    proba = DecisionTreeClassifier(max_depth=2).fit(X, y).predict_proba(X)
    assert proba.shape == (150, 3)
    assert np.allclose(proba.sum(axis=1), 1.0)


def test_invalid_criterion():
    with pytest.raises(ValueError):
        DecisionTreeClassifier(criterion="variance")
