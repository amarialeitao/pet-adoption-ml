"""Joint vs species-specialised models on the same folds (Task 1.3, issue #16).

The question is whether a model trained only on cats (or only on dogs)
predicts cats (or dogs) better than the joint model of Tasks 1.1/1.2, which
was trained on both species. For the comparison to be fair, both models must
be scored on **exactly the same test listings**:

* The outer folds are the grouped folds of ``make_cv()`` built on *all*
  listings, the same folds used by ``tuning.nested_cv`` for the joint model.
* For fold *k* and species *s*, the specialised model is tuned (inner grouped
  5-fold CV) and trained on the training part of fold *k* restricted to
  species *s*, then scored on the test part of fold *k* restricted to *s*.
* The joint model's out-of-fold predictions on the same test listings give
  its score for species *s* in fold *k* (``joint_scores_by_subset``).

So each fold gives a paired (joint, specialised) score per species, and the
difference can be judged against its variation across folds.

All metrics here are computed from predicted labels (no ROC-AUC), so that the
joint model's scores can be recomputed for any subset from its stored
out-of-fold predictions.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             cohen_kappa_score, f1_score, recall_score)
from sklearn.model_selection import GridSearchCV

from .evaluation import make_cv
from .tuning import MAIN_METRIC

SPECIES = {1: "dogs", 2: "cats"}   # Type codes


def label_metrics(binary: bool) -> dict:
    """Label-based metrics (D-018) as plain functions of (y_true, y_pred)."""
    m = {
        "f1_macro": lambda t, p: f1_score(t, p, average="macro"),
        "balanced_accuracy": balanced_accuracy_score,
        "accuracy": accuracy_score,
    }
    if binary:
        m["recall_not_adopted"] = lambda t, p: recall_score(t, p, pos_label=0)
    else:
        m["qwk"] = lambda t, p: cohen_kappa_score(t, p, weights="quadratic")
    return m


def outer_folds(X, y, groups) -> list[tuple[np.ndarray, np.ndarray]]:
    """The outer (train, test) index pairs used by ``nested_cv`` for this target."""
    return list(make_cv().split(X, pd.Series(y).reset_index(drop=True),
                                pd.Series(groups).reset_index(drop=True)))


def joint_scores_by_subset(y, y_pred, folds, mask, metrics: dict) -> pd.DataFrame:
    """Per-fold scores of out-of-fold predictions, on the listings where ``mask`` is True."""
    y, mask = np.asarray(y), np.asarray(mask)
    rows = []
    for _, te in folds:
        te = te[mask[te]]
        rows.append({n: f(y[te], y_pred[te]) for n, f in metrics.items()})
    return pd.DataFrame(rows, index=pd.RangeIndex(1, len(rows) + 1, name="fold"))


def specialised_nested_cv(pipe, grid, X, y, groups, mask, metrics: dict,
                          scoring: dict, n_jobs: int = -1) -> dict:
    """Nested CV of a model trained on one species only, on the shared outer folds.

    ``X``, ``y`` and ``groups`` cover all listings (so the folds match the
    joint model's); ``mask`` selects the species. Returns a dict with
    ``fold_scores`` (one row per outer fold), ``y_pred`` (out-of-fold
    predictions for the species' listings, NaN elsewhere) and ``best_params``.
    """
    X = X.reset_index(drop=True)
    y = pd.Series(y).reset_index(drop=True)
    groups = pd.Series(groups).reset_index(drop=True)
    mask = np.asarray(mask)
    y_pred = np.full(len(y), np.nan)
    rows, best_params = [], []
    for tr, te in outer_folds(X, y, groups):
        tr, te = tr[mask[tr]], te[mask[te]]
        search = GridSearchCV(clone(pipe), grid, cv=make_cv(), scoring=scoring,
                              refit=MAIN_METRIC, n_jobs=n_jobs)
        search.fit(X.iloc[tr], y.iloc[tr], groups=groups.iloc[tr])
        pred = search.best_estimator_.predict(X.iloc[te])
        y_pred[te] = pred
        rows.append({n: f(y.iloc[te], pred) for n, f in metrics.items()})
        best_params.append({k.split("__")[-1]: v for k, v in search.best_params_.items()})
    folds = pd.DataFrame(rows, index=pd.RangeIndex(1, len(rows) + 1, name="fold"))
    return {"fold_scores": folds, "y_pred": y_pred, "best_params": best_params}
