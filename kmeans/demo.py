"""K-Means demo: animation, elbow method on iris, comparison with scikit-learn.

Run from the repository root:  python -m kmeans.demo
Figures are written to kmeans/figures/.
"""

from __future__ import annotations

import io
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.cluster import KMeans as SkKMeans
from sklearn.datasets import load_iris, make_blobs
from sklearn.metrics import adjusted_rand_score

from kmeans.kmeans import KMeans, elbow
from plot_style import MUTED, SERIES, TEXT, TEXT_2, plt

FIG = Path(__file__).resolve().parent / "figures"


# --------------------------------------------------------------------------- #
# 1. Step-by-step animation
# --------------------------------------------------------------------------- #

def animation(path: Path, seed: int = 252):
    """GIF of Lloyd's iterations from a deliberately poor random start."""
    X, _ = make_blobs(450, centers=[[-4, -1], [0, 3.5], [4, -1]], cluster_std=1.1, random_state=7)
    model = KMeans(3, init="random", n_init=1, random_state=seed, record_history=True).fit(X)
    centers = [c for c, _ in model.history_]
    labels = [lab for _, lab in model.history_]

    frames = []
    xlim = (X[:, 0].min() - 0.6, X[:, 0].max() + 0.6)
    ylim = (X[:, 1].min() - 0.6, X[:, 1].max() + 0.6)
    for step in range(len(centers) + 1):
        fig, ax = plt.subplots(figsize=(6.0, 4.8))
        if step == 0:
            ax.scatter(X[:, 0], X[:, 1], s=14, color=MUTED, edgecolor="white", linewidth=0.5)
            title, sub = "K-Means, K = 3", "random starting centroids"
            shown = centers[0]
        else:
            i = step - 1
            cols = np.array(SERIES)[labels[i]]
            ax.scatter(X[:, 0], X[:, 1], s=14, c=cols, edgecolor="white", linewidth=0.5)
            for k in range(3):                               # centroid trails
                trail = np.array([c[k] for c in centers[: i + 1]])
                ax.plot(trail[:, 0], trail[:, 1], color=TEXT, linewidth=1.2, alpha=0.6)
            shown = centers[i]
            title = f"K-Means, K = 3  ·  iteration {min(i + 1, model.n_iter_)}"
            done = i == len(centers) - 1
            sub = "converged: centroids stopped moving" if done else "assign to nearest centroid, then move centroids to the mean"
        for k in range(3):
            ax.scatter(*shown[k], s=170, marker="X", color=SERIES[k] if step else TEXT,
                       edgecolor="white", linewidth=1.6, zorder=5)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        ax.set_title(title, pad=20)
        ax.text(0, 1.012, sub, transform=ax.transAxes, fontsize=9, color=TEXT_2, va="bottom")
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=90)
        plt.close(fig)
        buf.seek(0)
        frames.append(Image.open(buf).convert("RGB"))

    durations = [1400] + [650] * (len(frames) - 2) + [2400]
    palette_frames = [f.convert("P", palette=Image.Palette.ADAPTIVE, colors=64) for f in frames]
    palette_frames[0].save(path, save_all=True, append_images=palette_frames[1:],
                           duration=durations, loop=0, optimize=False)
    print(f"Animation: {model.n_iter_} iterations, final inertia {model.inertia_:.1f} -> {path.name}")


# --------------------------------------------------------------------------- #
# 2. Elbow method and clusters on iris (the book's example)
# --------------------------------------------------------------------------- #

def iris_elbow_and_clusters():
    iris = load_iris()
    X, y = iris.data, iris.target
    ks = list(range(1, 11))
    wcss = elbow(X, ks, random_state=0)
    print("\nElbow (iris, all 4 features):")
    for k, w in zip(ks, wcss):
        print(f"  K={k:<2} WCSS={w:8.2f}")

    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.plot(ks, wcss, color=SERIES[0], linewidth=2, marker="o", markersize=7,
            markeredgecolor="white", markeredgewidth=1.5)
    ax.annotate("elbow: K = 3", xy=(3, wcss[2]), xytext=(4.4, wcss[2] + 170),
                fontsize=9, color=TEXT, arrowprops=dict(arrowstyle="-", color=TEXT_2, lw=0.8))
    ax.set_xticks(ks)
    ax.set_xlabel("number of clusters K")
    ax.set_ylabel("within-cluster sum of squares")
    ax.set_title("Iris: elbow method")
    fig.savefig(FIG / "iris_elbow.png")
    plt.close(fig)

    model = KMeans(3, random_state=0).fit(X)
    # Match each cluster to the species it mostly contains, so colors mean the same thing in both panels.
    mapping = {c: np.bincount(y[model.labels_ == c]).argmax() for c in range(3)}
    pred = np.vectorize(mapping.get)(model.labels_)
    agree = np.mean(pred == y)
    ari = adjusted_rand_score(y, model.labels_)
    print(f"\nIris, K=3: {agree:.1%} of flowers land in their species' cluster, ARI = {ari:.3f}")

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8), sharex=True, sharey=True)
    for ax, labels, title in [(axes[0], y, "True species"), (axes[1], pred, "K-Means clusters (K = 3)")]:
        for k, name in enumerate(iris.target_names):
            m = labels == k
            ax.scatter(X[m, 2], X[m, 3], s=24, color=SERIES[k], edgecolor="white", linewidth=0.8, label=name)
        ax.set_title(title)
        ax.set_xlabel("petal length (cm)")
    axes[0].set_ylabel("petal width (cm)")
    axes[0].legend(loc="upper left")
    wrong = pred != y
    axes[1].scatter(X[wrong, 2], X[wrong, 3], s=70, facecolors="none", edgecolors=TEXT, linewidth=1.0,
                    label=f"differs from species ({wrong.sum()})")
    axes[1].legend(loc="lower right")
    for c in model.cluster_centers_:
        axes[1].scatter(c[2], c[3], s=150, marker="X", color=TEXT, edgecolor="white", linewidth=1.5, zorder=5)
    fig.savefig(FIG / "iris_clusters.png")
    plt.close(fig)
    return ari


# --------------------------------------------------------------------------- #
# 3. Random vs k-means++ starts, and comparison with scikit-learn
# --------------------------------------------------------------------------- #

def init_comparison(runs: int = 200):
    X = load_iris().data
    best = KMeans(3, random_state=0).fit(X).inertia_
    result = {}
    for init in ("random", "k-means++"):
        inertia = np.array([KMeans(3, init=init, n_init=1, random_state=s).fit(X).inertia_ for s in range(runs)])
        result[init] = np.mean(inertia <= best * 1.001)
    print(f"\nSingle runs (n_init=1) reaching the best inertia {best:.2f} on iris, out of {runs}:")
    for k, v in result.items():
        print(f"  {k:<10} {v:.0%}")

    fig, ax = plt.subplots(figsize=(6, 2.0))
    names = list(result)
    vals = [result[n] * 100 for n in names]
    ax.barh(names, vals, color=[SERIES[1], SERIES[0]], height=0.5)
    for i, v in enumerate(vals):
        ax.text(v + 1.5, i, f"{v:.0f}%", va="center", fontsize=9, color=TEXT)
    ax.set_xlim(0, 112)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(f"single runs that reach the best solution (% of {runs} seeds)")
    ax.set_title("Iris: why k-means++ starts help")
    fig.savefig(FIG / "init_comparison.png")
    plt.close(fig)
    return result


def compare_with_sklearn():
    rows = []
    cases = {
        "iris (150 × 4)": (load_iris().data, 3),
        "blobs (5,000 × 2)": (make_blobs(5000, centers=5, cluster_std=0.9, random_state=1)[0], 5),
        "blobs (20,000 × 10)": (make_blobs(20000, n_features=10, centers=8, random_state=2)[0], 8),
    }
    for name, (X, k) in cases.items():
        t = time.perf_counter()
        ours = KMeans(k, random_state=0).fit(X)
        t_ours = time.perf_counter() - t
        t = time.perf_counter()
        sk = SkKMeans(k, n_init=10, random_state=0).fit(X)
        t_sk = time.perf_counter() - t
        rows.append({
            "data": name, "K": k, "inertia ours": ours.inertia_, "inertia sklearn": sk.inertia_,
            "same clusters (ARI)": adjusted_rand_score(ours.labels_, sk.labels_),
            "time ours (s)": t_ours, "time sklearn (s)": t_sk,
        })
    table = pd.DataFrame(rows)
    print("\nComparison with scikit-learn (both k-means++, n_init=10):")
    print(table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    return table


def main():
    FIG.mkdir(exist_ok=True)
    animation(FIG / "kmeans_steps.gif")
    iris_elbow_and_clusters()
    init_comparison()
    return compare_with_sklearn()


if __name__ == "__main__":
    main()
