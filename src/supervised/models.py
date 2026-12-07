"""The five Task 1 classifiers and their grids, shared by Tasks 1.2 and 1.3.

These are the same five classifiers as Task 1.1 (D-022): decision tree,
Gaussian Naive Bayes, k-NN, regularised logistic regression and an RBF SVM,
with the same nested-CV grids. One change is needed for more than two
classes: ``liblinear`` (used in Task 1.1) only fits binary logistic
regression, so multiclass targets use the ``saga`` solver, which fits a
**multinomial** (softmax) logistic regression with the same L1/L2 penalties
(D-024).

Typical use::

    from src.supervised.models import MODEL_NAMES, pipeline_for, grid_for
    pipe = pipeline_for("Decision tree", n_classes=5)
    grid = grid_for("Decision tree", n_classes=5)
"""

from __future__ import annotations

from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from ..features.build import make_preprocessor
from .evaluation import SEED

FAMILIES = {
    "Decision tree": "Tree",
    "Naive Bayes": "Probabilistic",
    "k-NN": "Distance-based",
    "Logistic regression": "Linear",
    "SVM (RBF kernel)": "Linear (kernel)",
}
MODEL_NAMES = list(FAMILIES)


def estimator_for(name: str, n_classes: int = 2):
    """Unfitted classifier with its fixed settings."""
    if name == "Decision tree":
        return DecisionTreeClassifier(random_state=SEED)
    if name == "Naive Bayes":
        return GaussianNB()
    if name == "k-NN":
        return KNeighborsClassifier()
    if name == "Logistic regression":
        solver = "liblinear" if n_classes == 2 else "saga"
        return LogisticRegression(solver=solver, max_iter=5000)
    if name == "SVM (RBF kernel)":
        return SVC(kernel="rbf", class_weight="balanced")
    raise KeyError(name)


def nested_grid(name: str, n_classes: int = 2) -> dict:
    """Grid searched inside nested CV (same values as Task 1.1, D-022)."""
    uniform = [1.0 / n_classes] * n_classes
    return {
        "Decision tree": {"max_depth": [5, 8, 12, None], "min_samples_leaf": [50, 100, 200],
                          "class_weight": ["balanced"]},
        "Naive Bayes": {"var_smoothing": [1e-3, 3.16e-3, 1e-2, 3.16e-2, 0.1, 0.316, 1.0],
                        "priors": [None, uniform]},
        "k-NN": {"n_neighbors": [3, 5, 9, 15, 31], "weights": ["uniform", "distance"]},
        "Logistic regression": {"C": [0.01, 0.1, 1, 10], "l1_ratio": [0, 1],
                                "class_weight": ["balanced"]},
        "SVM (RBF kernel)": {"C": [1, 10], "gamma": [0.003, 0.03]},
    }[name]


def _step(name: str, n_classes: int) -> str:
    return type(estimator_for(name, n_classes)).__name__.lower()


def grid_for(name: str, n_classes: int = 2, grid: dict | None = None) -> dict:
    """Prefix a grid with the pipeline step name, for ``GridSearchCV``."""
    grid = nested_grid(name, n_classes) if grid is None else grid
    return {f"{_step(name, n_classes)}__{k}": v for k, v in grid.items()}


def pipeline_for(name: str, n_classes: int = 2, exclude: tuple[str, ...] = ()):
    """Shared preprocessing (D-016) followed by the classifier."""
    return make_pipeline(make_preprocessor(exclude=exclude), clone(estimator_for(name, n_classes)))
