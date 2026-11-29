import numpy as np
from scipy.stats import loguniform
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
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
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline

from features import HISTORY_FEATURES, build_preprocessor

RANDOM_STATE = 42

MODEL_NAMES = {
    "baseline": "Baseline (always on time)",
    "logreg": "Logistic regression",
    "forest": "Random forest",
    "boosting": "Gradient boosting",
}

SEARCH_SPACES = {
    "logreg": {"model__C": loguniform(1e-3, 10)},
    "forest": {
        "model__n_estimators": [200, 300],
        "model__max_depth": [8, 12, 16, 20, None],
        "model__min_samples_leaf": [5, 10, 20, 50, 100],
        "model__max_features": ["sqrt", 0.3, 0.5],
        "model__max_samples": [0.5, 0.8],
    },
    "boosting": {
        "model__learning_rate": loguniform(0.02, 0.2),
        "model__max_leaf_nodes": [15, 31, 63],
        "model__min_samples_leaf": [20, 50, 100, 200],
        "model__l2_regularization": loguniform(1e-3, 10),
        "model__max_iter": [100, 200, 400],
    },
}

N_ITER = {"logreg": 12, "forest": 15, "boosting": 20}


def make_model(name, extra_numeric=HISTORY_FEATURES, params=None):
    if name == "baseline":
        return Pipeline([("model", DummyClassifier(strategy="most_frequent"))])
    if name == "logreg":
        kind, model = "linear", LogisticRegression(class_weight="balanced", max_iter=5000)
    elif name == "forest":
        kind = "tree"
        model = RandomForestClassifier(class_weight="balanced_subsample", n_jobs=-1, random_state=RANDOM_STATE)
    elif name == "boosting":
        kind = "tree"
        model = HistGradientBoostingClassifier(class_weight="balanced", random_state=RANDOM_STATE)
    else:
        raise ValueError(name)
    pipeline = Pipeline([("prep", build_preprocessor(kind, extra_numeric)), ("model", model)])
    if params:
        pipeline.set_params(**params)
    return pipeline


def tune(name, X, y, extra_numeric=HISTORY_FEATURES, n_splits=4):
    search = RandomizedSearchCV(
        make_model(name, extra_numeric),
        SEARCH_SPACES[name],
        n_iter=N_ITER[name],
        scoring="average_precision",
        cv=TimeSeriesSplit(n_splits=n_splits),
        random_state=RANDOM_STATE,
        n_jobs=-1 if name == "logreg" else 1,
        refit=True,
    )
    return search.fit(X, y)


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
