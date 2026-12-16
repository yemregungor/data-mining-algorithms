"""Decision tree demo: reproduce the book's golf example, then compare with scikit-learn.

Run from the repository root:  python -m decision_tree.demo
Figures are written to decision_tree/figures/.
"""

from __future__ import annotations

import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, load_iris, load_wine
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeClassifier as SkTree

from decision_tree.tree import DecisionTreeClassifier, entropy, information_gain
from plot_style import MUTED, SERIES, TEXT, TEXT_2, plt

ROOT = Path(__file__).resolve().parent.parent
FIG = Path(__file__).resolve().parent / "figures"


def golf_walkthrough():
    golf = pd.read_csv(ROOT / "data" / "golf.csv")
    X, y = golf.drop(columns="play"), golf["play"]

    print("Golf data: 14 days, play =", {k: int(v) for k, v in y.value_counts().items()})
    print(f"Root entropy E(play) = {entropy(y.value_counts().to_numpy()):.3f}")
    gains = {c: information_gain(X[c], y) for c in X.columns}
    for c, g in gains.items():
        print(f"  gain({c:<11}) = {g:.3f}")

    tree = DecisionTreeClassifier(criterion="entropy").fit(X, y)
    print("\nLearned rules:\n" + tree.export_text())
    print(f"\nTraining accuracy: {tree.score(X, y):.0%}, depth {tree.get_depth()}, {tree.get_n_leaves()} leaves")

    plot_gains(gains)
    render_dot(tree.export_dot(), FIG / "golf_tree.png")
    return tree


def plot_gains(gains: dict[str, float]):
    order = sorted(gains, key=gains.get)
    values = [gains[k] for k in order]
    colors = [SERIES[0] if k == order[-1] else MUTED for k in order]
    fig, ax = plt.subplots(figsize=(6, 2.6))
    ax.barh(order, values, color=colors, height=0.55)
    for i, v in enumerate(values):
        ax.text(v + 0.005, i, f"{v:.3f}", va="center", fontsize=9, color=TEXT)
    ax.set_xlim(0, max(values) * 1.2)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("information gain (bits)")
    ax.set_title("Golf data: the root split goes to the feature with the highest gain")
    fig.savefig(FIG / "golf_information_gain.png")
    plt.close(fig)


def render_dot(dot: str, path: Path):
    (path.with_suffix(".dot")).write_text(dot, encoding="utf-8")
    if shutil.which("dot"):
        subprocess.run(["dot", "-Tpng", "-Gdpi=110", str(path.with_suffix(".dot")), "-o", str(path)], check=True)
    else:
        print(f"Graphviz not installed; DOT source saved to {path.with_suffix('.dot')}")


def compare_with_sklearn(n_splits: int = 5):
    rows = []
    datasets = {"iris": load_iris, "wine": load_wine, "breast cancer": load_breast_cancer}
    for name, loader in datasets.items():
        X, y = loader(return_X_y=True)
        for criterion in ("entropy", "gini"):
            ours, sk, t_ours, t_sk = [], [], 0.0, 0.0
            for tr, te in StratifiedKFold(n_splits, shuffle=True, random_state=0).split(X, y):
                t = time.perf_counter()
                ours.append(DecisionTreeClassifier(criterion=criterion).fit(X[tr], y[tr]).score(X[te], y[te]))
                t_ours += time.perf_counter() - t
                t = time.perf_counter()
                sk.append(SkTree(criterion=criterion, random_state=0).fit(X[tr], y[tr]).score(X[te], y[te]))
                t_sk += time.perf_counter() - t
            rows.append({
                "dataset": name, "samples": len(y), "features": X.shape[1], "criterion": criterion,
                "ours": np.mean(ours), "scikit-learn": np.mean(sk),
                "fit time ours (ms)": t_ours / n_splits * 1000, "fit time sklearn (ms)": t_sk / n_splits * 1000,
            })
    table = pd.DataFrame(rows)
    print(f"\n{n_splits}-fold cross-validated accuracy (same folds for both):")
    print(table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    return table


def plot_iris_regions():
    iris = load_iris()
    X = iris.data[:, 2:4]                       # petal length, petal width
    y = iris.target
    tree = DecisionTreeClassifier(criterion="gini", max_depth=3).fit(X, y)

    xx, yy = np.meshgrid(np.linspace(0.8, 7.2, 400), np.linspace(-0.1, 2.7, 300))
    zz = tree.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.contourf(xx, yy, zz, levels=[-0.5, 0.5, 1.5, 2.5], colors=SERIES, alpha=0.14)
    ax.contour(xx, yy, zz, levels=[0.5, 1.5], colors=[TEXT_2], linewidths=0.8)
    for k, name in enumerate(iris.target_names):
        m = y == k
        ax.scatter(X[m, 0], X[m, 1], s=30, color=SERIES[k], edgecolor="white", linewidth=1.0, label=name)
    ax.set_xlabel("petal length (cm)")
    ax.set_ylabel("petal width (cm)")
    ax.set_title(f"Iris: decision regions of a depth-3 tree (training accuracy {tree.score(X, y):.0%})")
    ax.legend(loc="upper left")
    ax.grid(False)
    fig.savefig(FIG / "iris_decision_regions.png")
    plt.close(fig)


def main():
    FIG.mkdir(exist_ok=True)
    golf_walkthrough()
    table = compare_with_sklearn()
    plot_iris_regions()
    return table


if __name__ == "__main__":
    main()
