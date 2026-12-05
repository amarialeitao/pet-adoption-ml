"""Row-level cleaning of the PetFinder data (issue #4).

Every step here is **deterministic and uses no target information and no
statistics learned from the data**, so it is safe to apply once to the whole
dataset before cross-validation. Anything that is *learned* from the data
(rare-category grouping, scaling, encoding) lives in
``src/features/build.py`` and must be fitted inside a scikit-learn
``Pipeline``.

The decisions behind each step are recorded in ``docs/DECISIONS.md``
(D-009 to D-016) and justified in ``notebooks/02_preprocessing.ipynb``.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

# Names that say "this pet has no name" rather than giving one.
_PLACEHOLDER_NAME = re.compile(
    r"^\s*[\(\[]?\s*(no\s*-?\s*names?(\s*yet)?|nameless|not\s+(yet\s+)?named(\s+yet)?|"
    r"un-?n?amed(\s+yet)?|to\s+be\s+named|unknown|none|nil|n/?a|-+|\.+|\?+|[a-z0-9])"
    r"\s*[\)\]]?\s*$",
    flags=re.IGNORECASE,
)

# AdoptionSpeed -> 3 grouped classes suggested in the template: {0-1, 2-3, 4}.
SPEED3_MAP = {0: 0, 1: 0, 2: 1, 3: 1, 4: 2}
SPEED3_NAMES = {0: "Fast (week 1)", 1: "Medium (days 8-90)", 2: "Not adopted"}


def add_targets(df: pd.DataFrame) -> pd.DataFrame:
    """Add ``ADOPTION`` (binary, D-005) and ``AdoptionSpeed3`` (grouped)."""
    out = df.copy()
    out["ADOPTION"] = (out["AdoptionSpeed"] != 4).astype(int)
    out["AdoptionSpeed3"] = out["AdoptionSpeed"].map(SPEED3_MAP).astype(int)
    return out


def drop_duplicate_listings(df: pd.DataFrame) -> pd.DataFrame:
    """Drop listings identical to an earlier one in every column but ``PetID``."""
    dup = df.drop(columns="PetID").duplicated(keep="first")
    return df.loc[~dup].reset_index(drop=True)


def fix_breeds(df: pd.DataFrame, breed_labels: pd.DataFrame) -> pd.DataFrame:
    """Make the breed columns consistent with the species (``Type``).

    1. A breed that belongs to the other species is set to 0 ("unknown").
    2. ``Breed2`` equal to ``Breed1`` carries no information: set to 0.
    3. If ``Breed1`` is 0 but ``Breed2`` is not, ``Breed2`` is promoted.
    """
    out = df.copy()
    breed_type = breed_labels.set_index("BreedID")["Type"]
    for col in ("Breed1", "Breed2"):
        species = out[col].map(breed_type)
        wrong = species.notna() & (species != out["Type"])
        out.loc[wrong, col] = 0
    out.loc[out["Breed2"] == out["Breed1"], "Breed2"] = 0
    promote = (out["Breed1"] == 0) & (out["Breed2"] != 0)
    out.loc[promote, "Breed1"] = out.loc[promote, "Breed2"]
    out.loc[promote, "Breed2"] = 0
    return out


def clean_names(df: pd.DataFrame) -> pd.DataFrame:
    """Turn placeholder names ("No Name", "-", single letters) into missing."""
    out = df.copy()
    placeholder = out["Name"].fillna("").str.match(_PLACEHOLDER_NAME)
    out.loc[placeholder, "Name"] = pd.NA
    return out


def clean_petfinder(df: pd.DataFrame, breed_labels: pd.DataFrame,
                    verbose: bool = True) -> pd.DataFrame:
    """Apply every row-level cleaning step, in order, and report what changed."""
    steps = []
    n0 = len(df)
    out = df
    before = out[["Breed1", "Breed2"]].copy()
    out = fix_breeds(out, breed_labels)
    changed = (before != out[["Breed1", "Breed2"]]).any(axis=1).sum()
    steps.append(("Fix breed/species inconsistencies", int(changed)))

    missing_before = out["Name"].isna().sum()
    out = clean_names(out)
    steps.append(("Placeholder names set to missing",
                  int(out["Name"].isna().sum() - missing_before)))

    n1 = len(out)
    out = drop_duplicate_listings(out)
    steps.append(("Drop duplicate listings", n1 - len(out)))

    out = add_targets(out)
    if verbose:
        report = pd.DataFrame(steps, columns=["Step", "Rows affected"])
        print(report.to_string(index=False))
        print(f"Rows: {n0} -> {len(out)}")
    return out


def cleaning_report(raw: pd.DataFrame, clean: pd.DataFrame,
                    breed_labels: pd.DataFrame) -> pd.DataFrame:
    """Table of each data issue before and after cleaning (for the notebook)."""
    def issues(d: pd.DataFrame) -> dict[str, int]:
        bt = breed_labels.set_index("BreedID")["Type"]
        wrong1 = d["Breed1"].map(bt).pipe(lambda s: s.notna() & (s != d["Type"]))
        wrong2 = d["Breed2"].map(bt).pipe(lambda s: s.notna() & (s != d["Type"]))
        return {
            "Duplicate listings": int(d.drop(columns=[c for c in ("PetID", "ADOPTION", "AdoptionSpeed3") if c in d]).duplicated().sum()),
            "Breed1 of the wrong species": int(wrong1.sum()),
            "Breed2 of the wrong species": int(wrong2.sum()),
            "Breed1 = 0 (no primary breed)": int((d["Breed1"] == 0).sum()),
            "Breed2 = Breed1": int(((d["Breed2"] == d["Breed1"]) & (d["Breed2"] != 0)).sum()),
            "Name missing or placeholder": int(d["Name"].isna().sum()
                                               + d["Name"].fillna("").str.match(_PLACEHOLDER_NAME)[d["Name"].notna()].sum()),
        }
    return pd.DataFrame({"Before": issues(raw), "After": issues(clean)})
