"""Labels, crop boxes, and the checks that catch a bad edit to either file.

This is section 3 of notebooks/model1_v4_kaggle.ipynb, where the two CSVs were
pasted in as string literals. They now live in data/, and the three asserts that
guarded them have become checks that say what is actually wrong.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LABELS_CSV = _REPO_ROOT / "data" / "labels.csv"
DEFAULT_CROPS_CSV = _REPO_ROOT / "data" / "crops.csv"

# IMG030 was dropped from the set on purpose; the image had a problem.
EXCLUDED_IMAGES = ("IMG030",)

_AGE_UNITS = [
    ("y", r"(\d+(?:\.\d+)?)\s*(?:years?|yrs?|y)\b"),
    ("m", r"(\d+(?:\.\d+)?)\s*(?:months?|mons?|mos?|m)\b"),
    ("d", r"(\d+(?:\.\d+)?)\s*(?:days?|dys?|d)\b"),
]


def parse_age(v) -> float:
    """'8y, 8 days', '7y,1m', '15y, 1m' -> decimal years (same rules as Model_1_new)."""
    s = str(v).strip().lower()
    parts = {k: float(m.group(1)) for k, pat in _AGE_UNITS if (m := re.search(pat, s))}
    return parts.get("y", 0.0) + parts.get("m", 0.0) / 12 + parts.get("d", 0.0) / 365.25


@dataclass(frozen=True)
class Labels:
    """The label table and the crop boxes, already checked against each other.

    The arrays are in the row order of `table`, which is the order every other
    module indexes by.
    """

    table: pd.DataFrame
    crops: pd.DataFrame

    @property
    def n(self) -> int:
        return len(self.table)

    @property
    def images(self) -> list[str]:
        return self.table.image.tolist()

    @property
    def ages(self) -> np.ndarray:
        return self.table.CA.to_numpy(float)

    @property
    def sex(self) -> np.ndarray:
        """1 = male, 0 = female."""
        return (self.table.sex.str.upper().str[0] == "M").astype(float).to_numpy()

    @property
    def has_da1(self) -> np.ndarray:
        """True for the 26 images that carry a Demirjian chart age."""
        return self.table.DA1.notna().to_numpy()

    @property
    def da1(self) -> np.ndarray:
        """Chart age, NaN where the hospital did not supply one. Never a model input."""
        return self.table.DA1.to_numpy(float)

    def crop(self, image: str):
        return self.crops.loc[image]

    def position(self) -> dict[str, int]:
        return {im: i for i, im in enumerate(self.images)}


def _check_ages_agree(table: pd.DataFrame, atol: float = 1e-5) -> None:
    parsed = table.age_text.map(parse_age).to_numpy(float)
    stated = table.CA.to_numpy(float)
    bad = ~np.isclose(parsed, stated, atol=atol)
    if bad.any():
        rows = ", ".join(
            f"{r.image} (text {r.age_text!r} parses to {parse_age(r.age_text):.4f}, CA says {r.CA})"
            for r in table[bad].itertuples()
        )
        raise ValueError(f"age_text and CA disagree for {bad.sum()} image(s): {rows}")


def _check_crops_match(table: pd.DataFrame, crops: pd.DataFrame) -> None:
    labelled, boxed = set(table.image), set(crops.index)
    missing, extra = sorted(labelled - boxed), sorted(boxed - labelled)
    if missing or extra:
        problems = []
        if missing:
            problems.append(f"no crop row for {missing}")
        if extra:
            problems.append(f"crop rows with no label: {extra}")
        raise ValueError("every image needs exactly one crop row: " + "; ".join(problems))
    if crops.index.duplicated().any():
        dupes = sorted(crops.index[crops.index.duplicated()].unique())
        raise ValueError(f"duplicate crop rows for {dupes}")


def _check_exclusions(table: pd.DataFrame) -> None:
    present = [name for name in EXCLUDED_IMAGES
               if table.image.str.startswith(name).any()]
    if present:
        raise ValueError(f"{present} is excluded on purpose but appears in the labels")


def load(labels_csv: str | Path = DEFAULT_LABELS_CSV,
         crops_csv: str | Path = DEFAULT_CROPS_CSV) -> Labels:
    """Read both CSVs and check them against each other before anything uses them."""
    table = pd.read_csv(labels_csv)
    crops = pd.read_csv(crops_csv).set_index("image")
    _check_ages_agree(table)
    _check_crops_match(table, crops)
    _check_exclusions(table)
    placeholders = int((crops.note == "placeholder").sum())
    if placeholders:
        print(f"WARNING: {placeholders} crop rows are placeholders (whole photo)")
    return Labels(table=table, crops=crops)


def summary(labels: Labels) -> pd.DataFrame:
    """The per-batch table the notebook printed after loading."""
    return (labels.table
            .groupby("batch")
            .agg(n=("CA", "size"), age_mean=("CA", "mean"), age_min=("CA", "min"),
                 age_max=("CA", "max"), males=("sex", lambda s: int((s == "M").sum())))
            .round(2))
