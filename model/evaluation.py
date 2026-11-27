"""Shared training / evaluation helper used by every model file."""
import json
import time
from pathlib import Path

import joblib
from sklearn.metrics import (accuracy_score, f1_score, matthews_corrcoef,
                             precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline

from data_prep import PROJECT_DIR, build_preprocessor, feature_lists, get_train_test

SAVED_DIR = PROJECT_DIR / "model" / "saved_models"
METRICS_DIR = PROJECT_DIR / "results" / "metrics"


def compute_metrics(y_true, y_pred, y_prob):
    """Binary metrics; precision / recall / F1 refer to the positive class (readmitted <30 days)."""
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "AUC": roc_auc_score(y_true, y_prob),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred),
        "F1": f1_score(y_true, y_pred),
        "MCC": matthews_corrcoef(y_true, y_pred),
    }


def train_and_evaluate(name, estimator, needs_scaling):
    X_train, X_test, y_train, y_test = get_train_test()
    numeric_cols, categorical_cols = feature_lists(X_train.assign(readmit_30d=0))

    pipeline = Pipeline([
        ("preprocess", build_preprocessor(numeric_cols, categorical_cols, scale=needs_scaling)),
        ("classifier", estimator),
    ])
    start = time.perf_counter()
    pipeline.fit(X_train, y_train)          # preprocessing is fitted on training data only
    fit_seconds = time.perf_counter() - start

    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]
    scores = compute_metrics(y_test, y_pred, y_prob)

    SAVED_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    file_stem = name.lower().replace(" ", "_").replace("(", "").replace(")", "")
    # compress=3 keeps the kNN file (which stores the whole training set) small enough for GitHub
    joblib.dump(pipeline, SAVED_DIR / f"{file_stem}.joblib", compress=3)
    with open(METRICS_DIR / f"{file_stem}.json", "w") as fh:
        json.dump({"model": name, **scores, "train_seconds": round(fit_seconds, 1),
                   "params": {k: str(v) for k, v in estimator.get_params().items()}}, fh, indent=2)

    print(f"\n{name}  (trained in {fit_seconds:.1f}s)")
    for metric, value in scores.items():
        print(f"  {metric:<10}{value:.4f}")
    return scores
