# Data Mining Algorithms from Scratch

[![tests](https://github.com/yemregungor/data-mining-algorithms/actions/workflows/tests.yml/badge.svg)](https://github.com/yemregungor/data-mining-algorithms/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-only-013243?logo=numpy&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-green)

> 🇹🇷 Bu repo, Caner Erden'in *Python ile Veri Madenciliği* kitabındaki iki algoritmanın, **karar ağacı** ve **K-Means**, NumPy ile sıfırdan yazılmış hâlidir. Kitapta elle yapılan hesaplar testlerde birebir doğrulanır, sonuçlar scikit-learn ile karşılaştırılır.

Two classic data mining algorithms implemented from scratch with NumPy, checked against the worked
examples of the book *Python ile Veri Madenciliği* (Caner Erden) and benchmarked against scikit-learn.

| Algorithm | Task | Highlights |
|---|---|---|
| [Decision tree](decision_tree/tree.py) | classification (supervised) | entropy / information gain (ID3) and Gini (CART), categorical multiway + numeric threshold splits, pruning parameters, text and Graphviz export |
| [K-Means](kmeans/kmeans.py) | clustering (unsupervised) | Lloyd's algorithm, random and k-means++ starts, `n_init` restarts, empty-cluster handling, elbow method, iteration history |

No scikit-learn code is used inside the algorithms; scikit-learn appears only in the tests and the comparisons.

---

## Decision tree

_In progress._

---

## K-Means

<p align="center"><img src="kmeans/figures/kmeans_steps.gif" width="440" alt="K-Means iterations from a poor random start"></p>

Starting from a poor random start (two centroids in the same group), Lloyd's algorithm still separates
the three groups after 14 iterations: assign every point to the nearest centroid, move each centroid to
the mean of its points, repeat until nothing moves.

**Against scikit-learn.** Given the same starting centroids, the result is identical, iteration for
iteration (same centroids, labels and iteration count; checked in the tests). With k-means++ and
`n_init=10` on both sides:

| Data | K | Inertia (ours) | Inertia (scikit-learn) | Same clusters (ARI) |
|---|---|---|---|---|
| iris (150 × 4) | 3 | 78.851 | 78.851 | 1.000 |
| blobs (5,000 × 2) | 5 | 7852.956 | 7852.952 | 0.999 |
| blobs (20,000 × 10) | 8 | 199157.156 | 199157.156 | 1.000 |

**Choosing K and judging the result (iris, the book's example).** The elbow curve bends at K = 3.
K-Means never sees the species, yet 89.3% of the flowers end up in their species' cluster
(adjusted Rand index 0.730); setosa is separated perfectly and the 16 mismatches sit on the
versicolor / virginica border.

<p align="center">
  <img src="kmeans/figures/iris_elbow.png" width="400" alt="Elbow method on iris">
  <img src="kmeans/figures/init_comparison.png" width="400" alt="Random vs k-means++ starts">
</p>
<p align="center"><img src="kmeans/figures/iris_clusters.png" width="760" alt="Iris species vs K-Means clusters"></p>

The clusters use all four features; the plots show the two petal measurements.
With plain random starts, 29 of 200 single runs end in a worse local minimum (inertia 142.8–145.5
instead of 78.85); k-means++ reached the best solution in all 200 runs.

Walkthrough: [`notebooks/02_kmeans.ipynb`](notebooks/02_kmeans.ipynb)

---

## Run it

```bash
pip install -r requirements.txt
pytest                       # run the test suite
python -m decision_tree.demo # golf walkthrough + comparison, writes decision_tree/figures/
python -m kmeans.demo        # animation, elbow, comparison, writes kmeans/figures/
```

The golf tree image needs [Graphviz](https://graphviz.org/download/) (`dot`); without it the demo saves the
`.dot` source instead. The notebooks need Jupyter (`pip install notebook`).

```python
import pandas as pd
from decision_tree.tree import DecisionTreeClassifier
from kmeans.kmeans import KMeans

golf = pd.read_csv("data/golf.csv")
tree = DecisionTreeClassifier(criterion="entropy").fit(golf.drop(columns="play"), golf["play"])
print(tree.export_text())

model = KMeans(n_clusters=3, random_state=0).fit(X)   # X: array of shape (n_samples, n_features)
model.labels_, model.cluster_centers_, model.inertia_
```

## Project structure

```text
data-mining-algorithms/
├── data/golf.csv            golf data from the book (table 10-3), values translated to English
├── decision_tree/
│   ├── tree.py              DecisionTreeClassifier, entropy, gini, information_gain
│   ├── demo.py              golf walkthrough, scikit-learn comparison, figures
│   └── figures/
├── kmeans/
│   ├── kmeans.py            KMeans, elbow
│   ├── demo.py              animation, elbow, init comparison, scikit-learn comparison
│   └── figures/
├── notebooks/               step-by-step walkthroughs with outputs
├── tests/                   pytest suite, runs on every push (GitHub Actions)
└── plot_style.py            shared figure style
```

The tests pin the implementation to known numbers: the entropy examples worked in the book
(1.459, 0.81128), the golf gains (0.25 / 0.09 / 0.05 / 0.03) and tree, scikit-learn's first split and
cross-validated accuracy (within 3 points), and identical K-Means results from the same start.

## References

- Caner Erden, *Python ile Veri Madenciliği*, KODLAB (chapter 10: decision trees, chapter 11: K-Means)
- J. R. Quinlan, "Induction of decision trees", *Machine Learning* 1, 1986 (ID3, golf data)
- L. Breiman et al., *Classification and Regression Trees*, 1984 (CART, Gini index)
- D. Arthur and S. Vassilvitskii, "k-means++: the advantages of careful seeding", SODA 2007

## License

[MIT](LICENSE)
