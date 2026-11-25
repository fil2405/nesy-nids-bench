"""Checks on the CIC data: label conflicts per class, and how easy the problem is.

    python analysis/cic_sanity.py [cicddos2019 cicids2017]

Reads the train part only; the test part is never opened. The 80/20 cut is random, like the
tuning validation: the numbers are not results, they measure how hard the data are.
"""
import sys

import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

from nesybench.data import get_spec, load_dataset
from nesybench.data.base import CLASS_COL, LABEL_COL


def feature_frame(df, spec):
    cols = [c for c in df.columns if c not in spec.non_features]
    return df[cols], cols


def conflicts(df, spec):
    """Rows with the same feature vector (the one the models see) and different labels."""
    X, cols = feature_frame(df, spec)
    key = pd.util.hash_pandas_object(X, index=False)
    by_key = df.groupby(key)
    n_label = by_key[LABEL_COL].transform("nunique") > 1
    n_class = by_key[CLASS_COL].transform("nunique") > 1
    return {
        "rows": len(df),
        "distinct_vectors": int(key.nunique()),
        "rows_label_conflict": int(n_label.sum()),
        "rows_class_conflict": int(n_class.sum()),
        "class_conflict_by_class": df.loc[n_class, CLASS_COL].value_counts().to_dict(),
    }


def trees(df, spec, depths=(1, 2, 3), seed=0):
    X, cols = feature_frame(df, spec)
    X = pd.get_dummies(X, columns=list(spec.categorical), dtype=float)
    y = df[CLASS_COL]
    X_tr, X_va, y_tr, y_va = train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)
    out = []
    for depth in depths:
        tree = DecisionTreeClassifier(max_depth=depth, random_state=seed).fit(X_tr, y_tr)
        score = f1_score(y_va, tree.predict(X_va), average="macro")
        out.append((depth, score, X.columns[tree.tree_.feature[0]]))
    return out


def report(name):
    spec = get_spec(name)
    df = load_dataset(name, "train")
    print(f"== {name}")
    print("classes:", df[CLASS_COL].value_counts().to_dict())
    c = conflicts(df, spec)
    print(f"rows {c['rows']}, distinct vectors {c['distinct_vectors']}")
    print(f"rows with the same vector and a different fine label: {c['rows_label_conflict']}")
    print(f"rows with the same vector and a different class: {c['rows_class_conflict']} "
          f"{c['class_conflict_by_class']}")
    for depth, score, root in trees(df, spec):
        print(f"tree of depth {depth}: macro-F1 {score:.4f} (root: {root})")
    print()


if __name__ == "__main__":
    for dataset in sys.argv[1:] or ["cicddos2019", "cicids2017"]:
        report(dataset)
