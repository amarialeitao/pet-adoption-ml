"""Hyper-parameter tuning and nested cross-validation for Task 1 (D-021).

Two steps, both using the grouped folds from ``evaluation.make_cv``:

* ``tune`` runs one ``GridSearchCV`` on all the data. Its table of results
  shows **how each parameter changes the score** (the template asks us to
  describe this), but the best score it reports is optimistic: the same folds
  chose the parameters and measured them.
* ``nested_cv`` gives the **honest estimate**. For each of the 5 outer folds,
  a grid search runs on the 4 training folds only (inner grouped 5-fold CV),
  and the chosen model is then scored once on the untouched outer test fold.
  The outer scores are what we report and compare.

Typical use::

    pipe = make_pipeline(make_preprocessor(), LogisticRegression(class_weight="balanced"))
    grid = {"logisticregression__C": [0.01, 0.1, 1]}
    result = nested_cv(pipe, grid, X, y, groups)
    result.summary          # mean ± std per metric over the outer folds
    result.y_pred           # out-of-fold predictions for confusion matrices
    result.best_params      # parameters chosen in each outer fold
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import check_scoring
from sklearn.model_selection import GridSearchCV

from .evaluation import BINARY_SCORING, make_cv

MAIN_METRIC = "f1_macro"   # D-018: the metric used to pick parameters


def tune(pipe, grid, X, y, groups, scoring: dict | None = None,
         refit: str = MAIN_METRIC, n_jobs: int = -1) -> GridSearchCV:
    """Grid search with grouped 5-fold CV on all the data.

    Use it to *describe* the effect of the parameters, not to report the
    final score of the best model (that is ``nested_cv``'s job).
    """
    search = GridSearchCV(pipe, grid, cv=make_cv(), scoring=scoring or BINARY_SCORING,
                          refit=refit, n_jobs=n_jobs, return_train_score=True)
    search.fit(X, y, groups=groups)
    return search


def results_table(search: GridSearchCV,
                  metrics=(MAIN_METRIC, "roc_auc", "recall_not_adopted")) -> pd.DataFrame:
    """Tidy view of ``search.cv_results_``: one row per parameter combination."""
    res = pd.DataFrame(search.cv_results_)
    params = res["params"].apply(pd.Series)
    params.columns = [c.split("__")[-1] for c in params.columns]
    # Show None (e.g. max_depth=None, class_weight=None) as the string "None", not NaN.
    params = params.astype(object).where(params.notna(), "None")
    cols = {}
    for m in metrics:
        cols[f"{m}_mean"] = res[f"mean_test_{m}"]
        cols[f"{m}_std"] = res[f"std_test_{m}"]
        cols[f"{m}_train"] = res[f"mean_train_{m}"]
    out = pd.concat([params, pd.DataFrame(cols)], axis=1)
    return out.sort_values(f"{metrics[0]}_mean", ascending=False).reset_index(drop=True)


@dataclass
class NestedResult:
    summary: pd.DataFrame     # metric x (mean, std, train_mean) over outer folds
    fold_scores: pd.DataFrame  # one row per outer fold, one column per metric
    y_pred: np.ndarray        # out-of-fold class predictions (outer folds)
    best_params: list         # parameters chosen in each outer fold


def nested_cv(pipe, grid, X, y, groups, scoring: dict | None = None,
              refit: str = MAIN_METRIC, n_jobs: int = -1) -> NestedResult:
    """Nested grouped cross-validation (outer 5 folds, inner 5 folds).

    The outer splits are exactly the ones used everywhere else in Task 1
    (``make_cv()``), so the fold scores of different models are paired and
    can be compared fold by fold. The inner splits are made on the outer
    training part only, again grouped by rescuer.
    """
    scoring = scoring or BINARY_SCORING
    X, y, groups = X.reset_index(drop=True), pd.Series(y).reset_index(drop=True), \
        pd.Series(groups).reset_index(drop=True)
    scorers = {name: check_scoring(pipe, scoring=s) for name, s in scoring.items()}
    y_pred = np.empty(len(y), dtype=y.dtype)
    fold_rows, train_rows, best_params = [], [], []
    for tr, te in make_cv().split(X, y, groups):
        search = GridSearchCV(clone(pipe), grid, cv=make_cv(), scoring=scoring,
                              refit=refit, n_jobs=n_jobs)
        search.fit(X.iloc[tr], y.iloc[tr], groups=groups.iloc[tr])
        best = search.best_estimator_
        fold_rows.append({n: s(best, X.iloc[te], y.iloc[te]) for n, s in scorers.items()})
        train_rows.append({n: s(best, X.iloc[tr], y.iloc[tr]) for n, s in scorers.items()})
        y_pred[te] = best.predict(X.iloc[te])
        best_params.append({k.split("__")[-1]: v for k, v in search.best_params_.items()})
    folds = pd.DataFrame(fold_rows, index=pd.RangeIndex(1, len(fold_rows) + 1, name="fold"))
    train = pd.DataFrame(train_rows)
    summary = pd.DataFrame({"mean": folds.mean(), "std": folds.std(ddof=0),
                            "train_mean": train.mean()})
    return NestedResult(summary, folds, y_pred, best_params)


def cached(path, compute, recompute: bool = False):
    """Load a result saved by an earlier run, or compute and save it.

    Nested CV of the SVM takes several minutes; caching lets the notebook be
    re-run quickly while writing the discussion. The cache lives in
    ``data/processed/`` (git-ignored). Delete it, or pass ``recompute=True``,
    to recompute everything from scratch.
    """
    import joblib
    from pathlib import Path

    path = Path(path)
    if path.exists() and not recompute:
        return joblib.load(path)
    result = compute()
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(result, path)
    return result
