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
