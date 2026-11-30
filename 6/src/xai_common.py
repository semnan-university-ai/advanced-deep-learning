import csv
import json
import resource
import time

import joblib
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier


def fit(name, x, y, seed, smoke=False):
    constructors = {
        "logistic": lambda: LogisticRegression(max_iter=400, random_state=seed),
        "tree": lambda: DecisionTreeClassifier(
            max_depth=7, min_samples_leaf=8, random_state=seed
        ),
        "forest": lambda: RandomForestClassifier(
            n_estimators=20 if smoke else 120,
            min_samples_leaf=4,
            n_jobs=4,
            random_state=seed,
        ),
        "boosting": lambda: GradientBoostingClassifier(
            n_estimators=20 if smoke else 100, random_state=seed
        ),
        "mlp": lambda: MLPClassifier(
            hidden_layer_sizes=(32, 16),
            max_iter=120,
            early_stopping=not smoke,
            random_state=seed,
        ),
    }
    model = constructors[name]()
    begin = time.perf_counter()
    model.fit(x, y)
    return model, time.perf_counter() - begin


def score(model, x, y):
    begin = time.perf_counter()
    probability = model.predict_proba(x)
    elapsed = time.perf_counter() - begin
    assert probability.shape == (len(x), 2) and np.isfinite(probability).all()
    yhat = probability.argmax(1)
    return {
        "accuracy": accuracy_score(y, yhat),
        "balanced_accuracy": balanced_accuracy_score(y, yhat),
        "roc_auc": roc_auc_score(y, probability[:, 1]),
        "inference_seconds": elapsed,
    }, probability[:, 1]


def count_parameters(model):
    if hasattr(model, "coefs_"):
        return sum(array.size for array in model.coefs_ + model.intercepts_)
    if hasattr(model, "coef_"):
        return model.coef_.size + model.intercept_.size
    trees = (
        [model]
        if hasattr(model, "tree_")
        else np.asarray(model.estimators_, dtype=object).flatten()
    )
    return sum(tree.tree_.threshold.size + tree.tree_.value.size for tree in trees)


def write_rows(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def finish(root, rows):
    records = [
        {
            key: value.item() if isinstance(value, np.generic) else value
            for key, value in row.items()
        }
        for row in rows
    ]
    (root / "metrics.json").write_text(
        json.dumps(records, indent=2, allow_nan=False) + "\n"
    )
    write_rows(root / "metrics.csv", records)


def peak_bytes():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


def store_checkpoint(path, **payload):
    temp = path.with_suffix(".tmp")
    joblib.dump(payload, temp)
    temp.replace(path)
