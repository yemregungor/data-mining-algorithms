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

The book's golf example (14 days, *play golf or not?*) reproduced exactly: the root entropy is **0.940**, and
the information gains are **0.247** for outlook, **0.090** for humidity, **0.048** for windy and **0.029** for
temperature, the same values the book computes by hand. The highest gain makes *outlook* the root:

<p align="center"><img src="decision_tree/figures/golf_tree.png" width="720" alt="Decision tree learned on the golf data"></p>

```text
outlook = overcast -> yes (4/4)
outlook = rainy
|   windy = no -> yes (3/3)
|   windy = yes -> no (2/2)
outlook = sunny
|   humidity = high -> no (2/2)
|   humidity = low -> yes (2/2)
|   humidity = medium -> no (1/1)
```

**How it works.** At every node the tree tries every candidate split and keeps the one that lowers the
weighted impurity the most (Hunt's algorithm, greedy and top-down):

- a categorical feature gets one branch per value (ID3); it is used at most once on a path,
- a numeric feature gets a binary split `x <= t`, where `t` is the midpoint of two consecutive distinct
  values; all thresholds are scored in one pass with cumulative class counts,
- growth stops at pure nodes, `max_depth`, `min_samples_split`, `min_samples_leaf` or
  `min_impurity_decrease`; a value never seen in training falls back to the majority class of the node.

**Against scikit-learn.** The first split on breast cancer and wine is identical (same feature, same
threshold) for both criteria. Full trees, 5-fold cross-validation on the same folds:

| Dataset | Criterion | Accuracy (ours) | Accuracy (scikit-learn) |
|---|---|---|---|
| iris (150 × 4) | entropy | 0.927 | 0.933 |
| iris | gini | 0.933 | 0.933 |
| wine (178 × 13) | entropy | 0.955 | 0.950 |
| wine | gini | 0.933 | 0.927 |
| breast cancer (569 × 30) | entropy | 0.942 | 0.938 |
| breast cancer | gini | 0.923 | 0.926 |

The small differences come from ties: when two splits are equally good, scikit-learn picks one at
random, this implementation takes the first. Fitting is 1–3× slower than scikit-learn's Cython code
(about 15 ms vs 5 ms on breast cancer).

<p align="center"><img src="decision_tree/figures/iris_decision_regions.png" width="560" alt="Decision regions of a depth-3 tree on iris"></p>

Walkthrough: [`notebooks/01_decision_tree.ipynb`](notebooks/01_decision_tree.ipynb)

---

## K-Means

_In progress._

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
