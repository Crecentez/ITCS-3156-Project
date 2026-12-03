import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

from features import HISTORY_FEATURES, build_preprocessor

RANDOM_STATE = 42

MODEL_NAMES = {
    "baseline": "Baseline (always on time)",
    "logreg": "Logistic regression",
    "forest": "Random forest",
}


def make_model(name, extra_numeric=HISTORY_FEATURES):
    if name == "baseline":
        return Pipeline([("model", DummyClassifier(strategy="most_frequent"))])
    if name == "logreg":
        kind, model = "linear", LogisticRegression(class_weight="balanced", max_iter=5000)
    elif name == "forest":
        kind = "tree"
        model = RandomForestClassifier(
            n_estimators=100,
            max_depth=8,
            min_samples_leaf=100,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        )
    else:
        raise ValueError(name)
    return Pipeline([("prep", build_preprocessor(kind, extra_numeric)), ("model", model)])


def best_f1_threshold(y_true, proba):
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    f1 = 2 * precision[:-1] * recall[:-1] / np.clip(precision[:-1] + recall[:-1], 1e-12, None)
    return float(thresholds[np.nanargmax(f1)])


def evaluate(y_true, proba, threshold=0.5):
    predicted = (np.asarray(proba) >= threshold).astype(int)
    return {
        "threshold": threshold,
        "accuracy": accuracy_score(y_true, predicted),
        "precision": precision_score(y_true, predicted, zero_division=0),
        "recall": recall_score(y_true, predicted),
        "f1": f1_score(y_true, predicted),
        "roc_auc": roc_auc_score(y_true, proba),
        "pr_auc": average_precision_score(y_true, proba),
    }
