"""Clustering helpers for Task 2 (issues #19, #20).

Task 2 clusters **adopted pets only** (``ADOPTION == 1``) and asks whether the
groups found share a similar ``AdoptionSpeed``. ``AdoptionSpeed`` is never an
input to the clustering: it is used afterwards, as an *external* label, to
evaluate and describe the clusters.

The reasoning behind each choice is in ``docs/DECISIONS.md`` (D-028 to D-032)
and in ``notebooks/07_task2_clustering.ipynb``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn import metrics
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler, OneHotEncoder, StandardScaler

SEED = 42

# --- Features (D-029) -------------------------------------------------------
# Characteristics of the pet and of its listing. Identifiers, text, targets,
# location (State), rescuer volume (RescuerCount) and the 176-value Breed1 are
# left out of the distance and used only to describe the clusters afterwards.
NOMINAL = ["Type", "Gender", "Vaccinated", "Dewormed", "Sterilized"]
ORDINAL = ["MaturitySize", "FurLength", "Health", "NumColors"]
SKEWED = ["Age", "Fee", "Quantity", "PhotoAmt", "DescLength"]
BINARY = ["HasName", "IsMixedBreed", "HasVideo"]
CLUSTER_FEATURES = NOMINAL + ORDINAL + SKEWED + BINARY

# Speed of the adopted pets: 4 classes, and 2 groups that match D-013.
SPEED_NAMES = {0: "same day", 1: "1-7 days", 2: "8-30 days", 3: "31-90 days"}
SPEED2_MAP = {0: 0, 1: 0, 2: 1, 3: 1}
SPEED2_NAMES = {0: "fast (0-7 days)", 1: "slower (8-90 days)"}


def adopted_only(df: pd.DataFrame) -> pd.DataFrame:
    """Adopted pets, with ``AdoptionSpeed2`` (fast / slower) added."""
    out = df.loc[df["ADOPTION"] == 1].reset_index(drop=True)
    out["AdoptionSpeed2"] = out["AdoptionSpeed"].map(SPEED2_MAP).astype(int)
    return out


def make_cluster_preprocessor(scaling: str = "range") -> ColumnTransformer:
    """Unfitted transformer that turns the pet features into a numeric matrix.

    ``scaling="range"`` (D-030, the one we use): skewed counts are logged,
    then every numeric column is scaled to [0, 1]; one-hot columns are
    multiplied by 1/sqrt(2), so that two pets that differ in one nominal
    feature are at squared distance 1, the same as the largest possible gap in
    one numeric feature. Every original feature can therefore add at most 1
    to the squared Euclidean distance (the idea behind Gower's distance).

    ``scaling="standard"``: z-scores for numeric and binary columns, one-hot
    left as 0/1. Kept only to show, in the notebook, why it is a bad choice
    here (rare binary values get huge z-scores and dominate the distance).
    """
    log = FunctionTransformer(np.log1p, feature_names_out="one-to-one")
    if scaling == "range":
        onehot = make_pipeline(
            OneHotEncoder(sparse_output=False),
            FunctionTransformer(lambda x: x / np.sqrt(2), feature_names_out="one-to-one"),
        )
        return ColumnTransformer([
            ("nominal", onehot, NOMINAL),
            ("ordinal", MinMaxScaler(), ORDINAL),
            ("skewed", make_pipeline(log, MinMaxScaler()), SKEWED),
            ("binary", "passthrough", BINARY),
        ])
    if scaling == "standard":
        return ColumnTransformer([
            ("nominal", OneHotEncoder(sparse_output=False), NOMINAL),
            ("ordinal", StandardScaler(), ORDINAL),
            ("skewed", make_pipeline(log, StandardScaler()), SKEWED),
            ("binary", StandardScaler(), BINARY),
        ])
    raise ValueError(f"unknown scaling: {scaling!r}")


# --- Evaluation -------------------------------------------------------------

def internal_scores(X: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    """Internal validity: uses only the data and the clusters."""
    return {
        "silhouette": metrics.silhouette_score(X, labels),
        "davies_bouldin": metrics.davies_bouldin_score(X, labels),
        "calinski_harabasz": metrics.calinski_harabasz_score(X, labels),
    }


def external_scores(y: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    """External validity: agreement between clusters and a known label."""
    h, c, v = metrics.homogeneity_completeness_v_measure(y, labels)
    return {
        "ARI": metrics.adjusted_rand_score(y, labels),
        "NMI": metrics.normalized_mutual_info_score(y, labels),
        "homogeneity": h,
        "completeness": c,
        "V-measure": v,
    }


def permutation_test(y: np.ndarray, labels: np.ndarray, n: int = 1000,
                     seed: int = SEED) -> dict[str, float]:
    """Compare the clusters' NMI with ``AdoptionSpeed`` against chance.

    Shuffling ``y`` keeps the cluster sizes and the class proportions but
    breaks any link between them, so the shuffled NMIs show what NMI looks
    like when clusters and speed are unrelated. The p-value is the share of
    shuffles that reach the observed value (with the usual +1 correction).
    """
    rng = np.random.default_rng(seed)
    observed = metrics.normalized_mutual_info_score(y, labels)
    null = np.array([metrics.normalized_mutual_info_score(rng.permutation(y), labels)
                     for _ in range(n)])
    return {
        "NMI": observed,
        "NMI if unrelated (mean)": null.mean(),
        "NMI if unrelated (95th pct)": np.quantile(null, 0.95),
        "p-value": (1 + (null >= observed).sum()) / (n + 1),
    }


def kmeans_scan(X: np.ndarray, ks, n_init: int = 10, seed: int = SEED) -> tuple[pd.DataFrame, dict]:
    """Fit k-means for every k; return internal scores and the labels."""
    rows, labels = [], {}
    for k in ks:
        km = KMeans(n_clusters=k, n_init=n_init, random_state=seed).fit(X)
        labels[k] = km.labels_
        rows.append({"k": k, "inertia": km.inertia_, **internal_scores(X, km.labels_)})
    return pd.DataFrame(rows).set_index("k"), labels


def kmeans_stability(X: np.ndarray, k: int, n_runs: int = 10, seed: int = SEED) -> np.ndarray:
    """ARI between k-means solutions started from different random seeds.

    Each run uses a single initialisation, so the spread shows how much the
    result depends on where the centroids start.
    """
    runs = [KMeans(n_clusters=k, n_init=1, random_state=seed + i).fit_predict(X)
            for i in range(n_runs)]
    return np.array([metrics.adjusted_rand_score(runs[i], runs[j])
                     for i in range(n_runs) for j in range(i + 1, n_runs)])


def feature_r2(X: np.ndarray, labels: np.ndarray, names) -> pd.Series:
    """Share of each column's variance explained by the clusters (R²).

    A column with R² close to 1 is almost constant inside each cluster and
    different between clusters: it is what the clustering "split on".
    """
    X = np.asarray(X, dtype=float)
    total = ((X - X.mean(axis=0)) ** 2).sum(axis=0)
    within = sum(((X[labels == c] - X[labels == c].mean(axis=0)) ** 2).sum(axis=0)
                 for c in np.unique(labels))
    with np.errstate(invalid="ignore", divide="ignore"):
        r2 = 1 - within / total
    return pd.Series(r2, index=names).sort_values(ascending=False)
