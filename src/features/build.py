"""Feature construction and the shared preprocessing pipeline (issues #11, #12).

Two kinds of transformation live here:

* ``add_features`` builds new columns **row by row** (or, for
  ``RescuerCount``, by counting listings). It never looks at a target, so it
  can run once before cross-validation.
* ``make_preprocessor`` returns an *unfitted* scikit-learn
  ``ColumnTransformer``. Everything it learns from the data (which breeds are
  "rare", means and standard deviations for scaling) is learned in ``fit``,
  so it must be put inside a ``Pipeline`` and fitted on the training folds
  only.

See ``docs/DECISIONS.md`` (D-014 to D-016) and
``notebooks/02_preprocessing.ipynb`` for the reasoning.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

MIXED_BREED = 307                 # dogs: "Mixed Breed"
DOMESTIC_HAIR = {264, 265, 266}   # cats: Domestic Long/Medium/Short Hair

# Age bins in months, chosen from the EDA (age heaping on whole years).
AGE_BINS = [-1, 2, 6, 12, 36, np.inf]
AGE_BIN_LABELS = ["0-2 m", "3-6 m", "7-12 m", "1-3 y", "3+ y"]

# Columns never used as model inputs: identifiers, raw text, targets.
NOT_FEATURES = ["PetID", "RescuerID", "Name", "Description",
                "AdoptionSpeed", "ADOPTION", "AdoptionSpeed3"]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add the constructed features proposed in the EDA (section 9.7)."""
    out = df.copy()
    out["HasName"] = out["Name"].notna().astype(int)
    words = out["Description"].fillna("").str.split()
    out["DescLength"] = words.str.len().astype(int)
    out["IsMixedBreed"] = (
        out["Breed1"].isin({MIXED_BREED, *DOMESTIC_HAIR}) | (out["Breed2"] != 0)
    ).astype(int)
    out["NumColors"] = (out[["Color1", "Color2", "Color3"]] != 0).sum(axis=1)
    out["IsFree"] = (out["Fee"] == 0).astype(int)
    out["HasVideo"] = (out["VideoAmt"] > 0).astype(int)
    out["AgeBin"] = pd.cut(out["Age"], AGE_BINS, labels=False).astype(int)
    # Number of listings by the same rescuer. Uses no target, but it does count
    # listings that would sit in the test fold (transductive): see D-015.
    out["RescuerCount"] = out.groupby("RescuerID")["PetID"].transform("count")
    return out


# --- Shared preprocessing -------------------------------------------------

NOMINAL = ["Type", "Gender", "Breed1", "Color1", "Vaccinated", "Dewormed",
           "Sterilized", "State"]
ORDINAL = ["MaturitySize", "FurLength", "Health", "AgeBin", "NumColors"]
SKEWED = ["Age", "Fee", "Quantity", "PhotoAmt", "DescLength", "RescuerCount"]
BINARY = ["HasName", "IsMixedBreed", "IsFree", "HasVideo"]

FEATURES = NOMINAL + ORDINAL + SKEWED + BINARY


def feature_list(exclude: tuple[str, ...] = ()) -> list[str]:
    """Model input columns, optionally without some (e.g. RescuerCount)."""
    return [c for c in FEATURES if c not in exclude]


def make_preprocessor(min_frequency: float | int = 0.01,
                      scale: bool = True,
                      exclude: tuple[str, ...] = ()) -> ColumnTransformer:
    """Unfitted ColumnTransformer shared by every Task 1 classifier.

    Parameters
    ----------
    min_frequency
        Categories rarer than this (fraction of the *training* rows, or a
        count) are merged into one "infrequent" column. This is how rare
        breeds and states are grouped without peeking at the test fold.
    scale
        Standardise numeric columns. Needed for distance-based and linear
        models (k-NN, SVM, logistic regression, MLP); harmless for trees and
        Naive Bayes, so it is on by default to keep one pipeline for all.
    exclude
        Columns to leave out, e.g. ``("RescuerCount",)`` for the "without
        RescuerCount" runs required by D-015. Pass ``feature_list(exclude)``
        as the input columns in that case.
    """
    keep = lambda cols: [c for c in cols if c not in exclude]
    onehot = OneHotEncoder(handle_unknown="infrequent_if_exist",
                           min_frequency=min_frequency, sparse_output=False)
    log = FunctionTransformer(np.log1p, feature_names_out="one-to-one")
    numeric = [StandardScaler()] if scale else []
    return ColumnTransformer(
        [
            ("nominal", onehot, keep(NOMINAL)),
            ("ordinal", make_pipeline(*numeric) if numeric else "passthrough", keep(ORDINAL)),
            ("skewed", make_pipeline(log, *numeric), keep(SKEWED)),
            ("binary", "passthrough", keep(BINARY)),
        ],
        verbose_feature_names_out=True,
    )
