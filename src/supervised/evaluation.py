"""Shared evaluation protocol for Task 1 (issue #13).

Every classifier in Task 1 is evaluated with the same splits, the same metrics
and the same reporting, so that results are comparable. The protocol is
explained and justified in ``notebooks/03_evaluation_protocol.ipynb`` and
``docs/METHODOLOGY.md``; the decisions are D-017 to D-020 in
``docs/DECISIONS.md``.

Typical use::

    from sklearn.pipeline import make_pipeline
    from sklearn.linear_model import LogisticRegression
    from src.features.build import make_preprocessor, FEATURES
    from src.supervised.evaluation import make_cv, cross_validate_model

    model = make_pipeline(make_preprocessor(),
                          LogisticRegression(class_weight="balanced", max_iter=1000))
    summary, y_pred = cross_validate_model(model, feat[FEATURES], feat["ADOPTION"],
                                           groups=feat["RescuerID"])
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (classification_report, cohen_kappa_score,
                             confusion_matrix, make_scorer, recall_score)
from sklearn.model_selection import (StratifiedGroupKFold, StratifiedKFold,
                                     cross_val_predict, cross_validate)

SEED = 42
N_SPLITS = 5

# Quadratic weighted kappa: agreement between predicted and true classes that
# penalises a mistake by the squared distance between the classes. Only
# meaningful for the ordinal AdoptionSpeed targets.
qwk_scorer = make_scorer(cohen_kappa_score, weights="quadratic")

BINARY_SCORING = {
    "accuracy": "accuracy",
    "balanced_accuracy": "balanced_accuracy",
    "f1_macro": "f1_macro",
    "recall_not_adopted": make_scorer(recall_score, pos_label=0),
    "roc_auc": "roc_auc",
}
MULTICLASS_SCORING = {
    "accuracy": "accuracy",
    "balanced_accuracy": "balanced_accuracy",
    "f1_macro": "f1_macro",
    "qwk": qwk_scorer,
}


def make_cv(grouped: bool = True, n_splits: int = N_SPLITS, seed: int = SEED):
    """Cross-validation splitter used by every Task 1 experiment.

    ``grouped=True`` (default, D-017) keeps all listings of a rescuer in the
    same fold (``StratifiedGroupKFold`` with ``groups=RescuerID``), so a model
    is always tested on rescuers it has never seen. ``grouped=False`` gives
    plain stratified k-fold, used only to measure how optimistic it is.
    """
    if grouped:
        return StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)


def scoring_for(y: pd.Series) -> dict:
    """Binary or multiclass metrics, depending on the number of classes."""
    return BINARY_SCORING if pd.Series(y).nunique() == 2 else MULTICLASS_SCORING


def cross_validate_model(model, X, y, groups=None, grouped: bool = True,
                         scoring: dict | None = None, n_jobs: int = -1):
    """Cross-validate ``model`` and return (summary, out-of-fold predictions).

    ``summary`` is a one-row-per-metric DataFrame with the mean and standard
    deviation over the folds (test folds, plus train folds to spot
    overfitting). The out-of-fold predictions come from the *same* splits and
    feed confusion matrices and per-class reports.
    """
    if grouped and groups is None:
        raise ValueError("Grouped CV needs groups (the RescuerID column).")
    cv = make_cv(grouped)
    scoring = scoring or scoring_for(y)
    fit_groups = groups if grouped else None
    res = cross_validate(model, X, y, cv=cv, groups=fit_groups, scoring=scoring,
                         return_train_score=True, n_jobs=n_jobs)
    rows = {}
    for name in scoring:
        test, train = res[f"test_{name}"], res[f"train_{name}"]
        rows[name] = {"mean": test.mean(), "std": test.std(), "train_mean": train.mean()}
    summary = pd.DataFrame(rows).T
    y_pred = cross_val_predict(model, X, y, cv=cv, groups=fit_groups, n_jobs=n_jobs)
    return summary, y_pred


def per_class_report(y_true, y_pred, labels: dict | None = None) -> pd.DataFrame:
    """Precision, recall, F1 and support per class, from out-of-fold predictions."""
    rep = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    df = pd.DataFrame(rep).T.drop(index=["accuracy"], errors="ignore")
    if labels:
        df = df.rename(index={str(k): f"{k} · {v}" for k, v in labels.items()})
    return df.round(3)


def confusion_table(y_true, y_pred, labels: dict | None = None,
                    normalize: str | None = "true") -> pd.DataFrame:
    """Confusion matrix as a labelled DataFrame (rows: true, columns: predicted)."""
    classes = np.unique(np.concatenate([np.asarray(y_true), np.asarray(y_pred)]))
    cm = confusion_matrix(y_true, y_pred, labels=classes, normalize=normalize)
    names = [labels.get(c, c) if labels else c for c in classes]
    return pd.DataFrame(cm, index=pd.Index(names, name="true"),
                        columns=pd.Index(names, name="predicted")).round(3)


def format_summary(summary: pd.DataFrame) -> pd.Series:
    """'mean ± std' strings for compact comparison tables."""
    return summary.apply(lambda r: f"{r['mean']:.3f} ± {r['std']:.3f}", axis=1)
