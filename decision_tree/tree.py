"""Decision tree classifier written from scratch with NumPy.

Supports the two split criteria taught in the book (entropy / information gain
as in ID3, and the Gini index as in CART) and both kinds of features:

* categorical features get a multiway split, one branch per value (ID3 style);
  a categorical feature is used at most once on any root-to-leaf path,
* numeric features get a binary split ``x <= threshold`` where the threshold is
  the midpoint between two consecutive distinct values (C4.5 / CART style).

The tree is grown top-down and greedily: at every node the split with the
largest impurity decrease is chosen (Hunt's algorithm).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = ["DecisionTreeClassifier", "entropy", "gini", "information_gain"]


# --------------------------------------------------------------------------- #
# Impurity measures
# --------------------------------------------------------------------------- #

def entropy(counts) -> float | np.ndarray:
    """Shannon entropy (base 2) of class counts.

    ``counts`` may be 1-D (one distribution) or 2-D (one distribution per row).
    """
    counts = np.asarray(counts, dtype=float)
    totals = counts.sum(axis=-1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = np.where(totals > 0, counts / totals, 0.0)
        terms = np.where(p > 0, p * np.log2(np.where(p > 0, p, 1.0)), 0.0)
    return 0.0 - terms.sum(axis=-1)   # "0.0 -" avoids printing -0.0


def gini(counts) -> float | np.ndarray:
    """Gini index ``1 - sum(p_i^2)`` of class counts (1-D or 2-D)."""
    counts = np.asarray(counts, dtype=float)
    totals = counts.sum(axis=-1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = np.where(totals > 0, counts / totals, 0.0)
    return 1.0 - (p ** 2).sum(axis=-1)


_CRITERIA = {"entropy": entropy, "gini": gini}


def _class_counts(y_codes: np.ndarray, n_classes: int) -> np.ndarray:
    return np.bincount(y_codes, minlength=n_classes)


def information_gain(feature, y, criterion: str = "entropy") -> float:
    """Impurity decrease of a multiway split of ``y`` on a categorical ``feature``.

    With ``criterion="entropy"`` this is ID3's information gain:
    ``E(parent) - sum(|S_v| / |S| * E(S_v))``.
    """
    impurity = _CRITERIA[criterion]
    feature = np.asarray(feature)
    _, y_codes = np.unique(np.asarray(y), return_inverse=True)
    n_classes = y_codes.max() + 1
    parent = impurity(_class_counts(y_codes, n_classes))
    children = sum(
        (mask.sum() / len(y_codes)) * impurity(_class_counts(y_codes[mask], n_classes))
        for mask in (feature == v for v in np.unique(feature))
    )
    return float(parent - children)


# --------------------------------------------------------------------------- #
# Tree
# --------------------------------------------------------------------------- #

@dataclass
class Node:
    counts: np.ndarray              # class counts of the training samples here
    impurity: float
    depth: int
    feature: int | None = None      # index of the split feature (None = leaf)
    threshold: float | None = None  # numeric split: go left if x <= threshold
    children: dict = field(default_factory=dict)  # categorical: value -> Node
    left: "Node | None" = None
    right: "Node | None" = None

    @property
    def is_leaf(self) -> bool:
        return self.feature is None

    @property
    def n_samples(self) -> int:
        return int(self.counts.sum())


class DecisionTreeClassifier:
    """Greedy top-down decision tree (ID3 / CART hybrid).

    Parameters
    ----------
    criterion : {"entropy", "gini"}
        Impurity measure. ``"entropy"`` gives information gain (ID3).
    max_depth : int or None
        Maximum depth of the tree; ``None`` grows until leaves are pure.
    min_samples_split : int
        Minimum number of samples a node needs to be split.
    min_samples_leaf : int
        Minimum number of samples each child of a split must keep.
    min_impurity_decrease : float
        A split is made only if it lowers the weighted impurity by more than this.
    """

    def __init__(self, criterion: str = "entropy", max_depth: int | None = None,
                 min_samples_split: int = 2, min_samples_leaf: int = 1,
                 min_impurity_decrease: float = 0.0):
        if criterion not in _CRITERIA:
            raise ValueError(f"criterion must be one of {sorted(_CRITERIA)}, got {criterion!r}")
        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.min_impurity_decrease = min_impurity_decrease

    # ------------------------------------------------------------------ fit
    def fit(self, X, y, categorical=None):
        """Build the tree.

        ``X`` may be a pandas DataFrame (column names are kept; ``object`` /
        ``category`` / ``bool`` columns are treated as categorical) or a 2-D
        array. ``categorical`` overrides the detection: a list of booleans,
        one per feature.
        """
        X_cols, names, detected = self._columns(X)
        self.feature_names_ = names
        self.categorical_ = list(categorical) if categorical is not None else detected
        if len(self.categorical_) != len(X_cols):
            raise ValueError("categorical must have one entry per feature")

        # Encode features: numeric -> float, categorical -> integer codes.
        self.categories_ = {}
        self._X = []
        for j, col in enumerate(X_cols):
            if self.categorical_[j]:
                cats, codes = np.unique(col.astype(str), return_inverse=True)
                self.categories_[j] = cats
                self._X.append(codes)
            else:
                self._X.append(col.astype(float))

        self.classes_, y_codes = np.unique(np.asarray(y), return_inverse=True)
        self.n_classes_ = len(self.classes_)
        self.n_features_in_ = len(X_cols)
        self._impurity = _CRITERIA[self.criterion]

        idx = np.arange(len(y_codes))
        self.root_ = self._grow(idx, y_codes, depth=0, used=frozenset())
        del self._X
        return self

    def _grow(self, idx, y, depth, used):
        counts = _class_counts(y[idx], self.n_classes_)
        node = Node(counts=counts, impurity=float(self._impurity(counts)), depth=depth)

        if (node.impurity == 0.0
                or len(idx) < self.min_samples_split
                or (self.max_depth is not None and depth >= self.max_depth)):
            return node

        best = self._best_split(idx, y, counts, node.impurity, used)
        if best is None:
            return node

        gain, j, threshold, groups = best
        node.feature = j
        if self.categorical_[j]:
            child_used = used | {j}
            for code, sub in groups:
                value = self.categories_[j][code]
                node.children[value] = self._grow(sub, y, depth + 1, child_used)
        else:
            node.threshold = threshold
            left_idx, right_idx = groups
            node.left = self._grow(left_idx, y, depth + 1, used)
            node.right = self._grow(right_idx, y, depth + 1, used)
        return node

    def _best_split(self, idx, y, parent_counts, parent_impurity, used):
        n = len(idx)
        yi = y[idx]
        best = None
        best_gain = self.min_impurity_decrease + 1e-12

        for j in range(self.n_features_in_):
            col = self._X[j][idx]
            if self.categorical_[j]:
                if j in used:
                    continue
                values = np.unique(col)
                if len(values) < 2:
                    continue
                child_counts = np.stack([_class_counts(yi[col == v], self.n_classes_) for v in values])
                sizes = child_counts.sum(axis=1)
                if sizes.min() < self.min_samples_leaf:
                    continue
                gain = parent_impurity - (sizes / n * self._impurity(child_counts)).sum()
                if gain > best_gain:
                    best_gain = gain
                    groups = [(v, idx[col == v]) for v in values]
                    best = (gain, j, None, groups)
            else:
                order = np.argsort(col, kind="mergesort")
                xs, ys = col[order], yi[order]
                # Cumulative class counts: left side after position i holds samples 0..i.
                onehot = np.zeros((n, self.n_classes_))
                onehot[np.arange(n), ys] = 1
                left = np.cumsum(onehot, axis=0)[:-1]
                right = parent_counts - left
                n_left = np.arange(1, n)
                valid = (xs[1:] != xs[:-1]) & (n_left >= self.min_samples_leaf) \
                    & (n - n_left >= self.min_samples_leaf)
                if not valid.any():
                    continue
                weighted = (n_left * self._impurity(left) + (n - n_left) * self._impurity(right)) / n
                gains = np.where(valid, parent_impurity - weighted, -np.inf)
                i = int(np.argmax(gains))
                if gains[i] > best_gain:
                    best_gain = gains[i]
                    threshold = (xs[i] + xs[i + 1]) / 2.0
                    mask = col <= threshold
                    best = (gains[i], j, threshold, (idx[mask], idx[~mask]))
        return best

    # -------------------------------------------------------------- predict
    def predict_proba(self, X) -> np.ndarray:
        rows = self._rows(X)
        out = np.empty((len(rows), self.n_classes_))
        for i, row in enumerate(rows):
            counts = self._leaf(row).counts
            out[i] = counts / counts.sum()
        return out

    def predict(self, X) -> np.ndarray:
        rows = self._rows(X)
        return np.array([self.classes_[np.argmax(self._leaf(r).counts)] for r in rows])

    def score(self, X, y) -> float:
        return float(np.mean(self.predict(X) == np.asarray(y)))

    def _leaf(self, row) -> Node:
        node = self.root_
        while not node.is_leaf:
            value = row[node.feature]
            if self.categorical_[node.feature]:
                child = node.children.get(str(value))
                if child is None:          # value never seen here: stop at this node
                    return node
                node = child
            else:
                node = node.left if float(value) <= node.threshold else node.right
        return node

    # ------------------------------------------------------------ inspect
    def get_depth(self) -> int:
        return self._walk(self.root_, lambda n: n.depth, max)

    def get_n_leaves(self) -> int:
        return self._walk(self.root_, lambda n: 1, sum)

    def _walk(self, node, leaf_value, combine):
        if node.is_leaf:
            return leaf_value(node)
        kids = list(node.children.values()) if node.children else [node.left, node.right]
        return combine(self._walk(k, leaf_value, combine) for k in kids)

    def export_text(self, decimals: int = 2) -> str:
        """Readable if-else rules, one line per node."""
        lines = []

        def label(node):
            cls = self.classes_[np.argmax(node.counts)]
            return f"{cls} ({int(node.counts.max())}/{node.n_samples})"

        def rec(node, indent):
            pad = "|   " * indent
            if node.is_leaf:
                return
            name = self.feature_names_[node.feature]
            if node.children:
                branches = [(f"{name} = {v}", c) for v, c in node.children.items()]
            else:
                t = round(node.threshold, decimals)
                branches = [(f"{name} <= {t}", node.left), (f"{name} > {t}", node.right)]
            for text, child in branches:
                lines.append(f"{pad}{text}" + (f" -> {label(child)}" if child.is_leaf else ""))
                rec(child, indent + 1)

        if self.root_.is_leaf:
            return f"-> {label(self.root_)}"
        rec(self.root_, 0)
        return "\n".join(lines)

    def export_dot(self, decimals: int = 2) -> str:
        """Graphviz DOT source of the tree (render with ``dot -Tpng``)."""
        out = ['digraph Tree {', 'node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11];',
               'edge [fontname="Helvetica", fontsize=10];']
        palette = ["#cfe8fc", "#fde2c8", "#d8f0d2", "#f3d4f0", "#fff3b0"]
        counter = [0]

        def rec(node):
            nid = counter[0]
            counter[0] += 1
            cls_i = int(np.argmax(node.counts))
            summary = f"{self.criterion} = {node.impurity:.3f}\\nsamples = {node.n_samples}\\n" \
                      f"value = {node.counts.astype(int).tolist()}\\nclass = {self.classes_[cls_i]}"
            if node.is_leaf:
                out.append(f'{nid} [label="{summary}", fillcolor="{palette[cls_i % len(palette)]}"];')
                return nid
            name = self.feature_names_[node.feature]
            out.append(f'{nid} [label="{name}\\n{summary}", fillcolor="#ffffff"];')
            if node.children:
                for value, child in node.children.items():
                    cid = rec(child)
                    out.append(f'{nid} -> {cid} [label="{value}"];')
            else:
                t = round(node.threshold, decimals)
                out.append(f'{nid} -> {rec(node.left)} [label="<= {t}"];')
                out.append(f'{nid} -> {rec(node.right)} [label="> {t}"];')
            return nid

        rec(self.root_)
        out.append("}")
        return "\n".join(out)

    # -------------------------------------------------------------- helpers
    @staticmethod
    def _columns(X):
        if hasattr(X, "columns"):  # pandas DataFrame
            names = [str(c) for c in X.columns]
            cols = [X[c].to_numpy() for c in X.columns]
            detected = [str(X[c].dtype) in ("object", "category", "bool", "string", "str") for c in X.columns]
            return cols, names, detected
        arr = np.asarray(X)
        if arr.ndim != 2:
            raise ValueError("X must be 2-D")
        names = [f"x{j}" for j in range(arr.shape[1])]
        detected = [arr.dtype.kind in "OUSb"] * arr.shape[1]
        return [arr[:, j] for j in range(arr.shape[1])], names, detected

    @staticmethod
    def _rows(X):
        if hasattr(X, "to_numpy"):
            X = X.to_numpy(dtype=object)
        return np.asarray(X, dtype=object)
