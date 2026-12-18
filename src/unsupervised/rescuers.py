"""Rescuer profiles for Task 2.2, our own unsupervised question (issue #21).

Question: *do rescuers fall into natural groups by how they list their pets,
and do those groups differ in how many of their pets are adopted, and how
fast?*

Each row of the clustering matrix is a **rescuer** (``RescuerID``), described
by aggregates of its listings: how many pets it lists, which pets, what care
it declares and how it presents them. ``ADOPTION`` and ``AdoptionSpeed`` are
never used to build the profiles or to choose the number of clusters; they
are brought in afterwards to describe and evaluate the groups, as in Task 2.1.

The reasoning behind each choice is in ``docs/DECISIONS.md`` (D-033 to D-036)
and in ``notebooks/08_task2_2_rescuer_profiles.ipynb``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

SEED = 42

# Rescuers with fewer listings than this are left out of the clustering: with
# one or two pets, a "share of vaccinated pets" is 0, 0.5 or 1 and describes a
# pet, not a way of working (D-033).
MIN_LISTINGS = 3

# --- Profile features (D-034) ----------------------------------------------
# "share_*" columns are proportions of the rescuer's listings, already in
# [0, 1]. The other columns are counts or means of skewed counts: they are
# logged, then scaled to [0, 1] (same idea as D-030).
SHARE_FEATURES = [
    "share_dog", "share_free", "share_vaccinated", "share_dewormed",
    "share_sterilized", "share_named", "share_mixed", "share_video",
]
SKEWED_FEATURES = [
    "n_listings", "median_age", "mean_quantity", "mean_photos", "mean_desc_length",
]
PROFILE_FEATURES = SKEWED_FEATURES + SHARE_FEATURES

# Outcomes per rescuer, used only after clustering (D-036).
OUTCOMES = ["adoption_rate", "week1_rate", "mean_speed_adopted"]


def build_rescuer_profiles(df: pd.DataFrame, min_listings: int = MIN_LISTINGS) -> pd.DataFrame:
    """One row per rescuer with at least ``min_listings`` listings.

    ``df`` is the cleaned data with the constructed features of
    ``src/features/build.py``. The profile columns use no target; the outcome
    columns (``OUTCOMES``) and ``State`` are added for later description.
    """
    d = df.assign(
        is_dog=(df["Type"] == 1).astype(int),
        vacc=(df["Vaccinated"] == 1).astype(int),
        dewormed=(df["Dewormed"] == 1).astype(int),
        sterilized=(df["Sterilized"] == 1).astype(int),
        week1=df["AdoptionSpeed"].isin([0, 1]).astype(int),
        speed_if_adopted=df["AdoptionSpeed"].where(df["ADOPTION"] == 1),
    )
    g = d.groupby("RescuerID")
    prof = pd.DataFrame({
        "n_listings": g.size(),
        "median_age": g["Age"].median(),
        "mean_quantity": g["Quantity"].mean(),
        "mean_photos": g["PhotoAmt"].mean(),
        "mean_desc_length": g["DescLength"].mean(),
        "share_dog": g["is_dog"].mean(),
        "share_free": g["IsFree"].mean(),
        "share_vaccinated": g["vacc"].mean(),
        "share_dewormed": g["dewormed"].mean(),
        "share_sterilized": g["sterilized"].mean(),
        "share_named": g["HasName"].mean(),
        "share_mixed": g["IsMixedBreed"].mean(),
        "share_video": g["HasVideo"].mean(),
        # description and evaluation only
        "State": g["State"].first(),
        "n_pets": g["Quantity"].sum(),
        "adoption_rate": g["ADOPTION"].mean(),
        "week1_rate": g["week1"].mean(),
        "mean_speed_adopted": g["speed_if_adopted"].mean(),
    })
    return prof.loc[prof["n_listings"] >= min_listings]


def profile_matrix(profiles: pd.DataFrame) -> np.ndarray:
    """Clustering matrix: ``log1p`` + [0, 1] scaling of the skewed columns,
    shares as they are. Every feature can add at most 1 to the squared
    Euclidean distance (D-035)."""
    skewed = MinMaxScaler().fit_transform(np.log1p(profiles[SKEWED_FEATURES]))
    return np.hstack([skewed, profiles[SHARE_FEATURES].to_numpy(dtype=float)])


# --- Evaluation against a numeric outcome ------------------------------------

def eta_squared(y: np.ndarray, labels: np.ndarray) -> float:
    """Share of the variance of ``y`` explained by the clusters
    (correlation ratio, eta²; the R² of predicting ``y`` by its cluster mean).
    Rows where ``y`` is missing are ignored."""
    y = np.asarray(y, dtype=float)
    labels = np.asarray(labels)
    ok = ~np.isnan(y)
    y, labels = y[ok], labels[ok]
    total = ((y - y.mean()) ** 2).sum()
    between = sum((labels == c).sum() * (y[labels == c].mean() - y.mean()) ** 2
                  for c in np.unique(labels))
    return between / total


def eta_permutation_test(y: np.ndarray, labels: np.ndarray, n: int = 1000,
                         seed: int = SEED) -> dict[str, float]:
    """Compare eta² with what shuffled outcomes give (same idea as the NMI
    permutation test of Task 2.1)."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y, dtype=float)
    observed = eta_squared(y, labels)
    null = np.array([eta_squared(rng.permutation(y), labels) for _ in range(n)])
    return {
        "eta2": observed,
        "eta2 if unrelated (mean)": null.mean(),
        "eta2 if unrelated (95th pct)": np.quantile(null, 0.95),
        "p-value": (1 + (null >= observed).sum()) / (n + 1),
    }
