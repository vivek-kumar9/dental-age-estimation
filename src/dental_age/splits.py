"""One set of folds per seed, reused by every rung so that rung comparisons stay paired.

This is section 8 of notebooks/model1_v4_kaggle.ipynb, where get_splits and fold_idx read
AGES, SEX, N, IMAGES, SEEDS, FOLDS, RUNS and the SPLITS and POS globals the cell had just
built. The fold table now comes from build_splits, which needs nothing but the labels and the
seed list, and reading the saved copy back is a separate step on top of it.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

# The cell wrote this into RUNS and every rung read it back from there.
SPLITS_CSV = "splits.csv"


def make_strata(age, sex, folds) -> np.ndarray:
    """Equal-count age bins crossed with sex, using the most age bins that keep every cell >= folds."""
    age = pd.Series(np.asarray(age, float))
    q = int(min(5, max(2, len(age) // folds)))
    for q2 in range(q, 1, -1):
        a2 = pd.qcut(age, q=q2, labels=False, duplicates="drop").to_numpy()
        joint = pd.Series(a2).astype(str) + "_" + pd.Series(np.asarray(sex)).astype(str)
        if joint.value_counts().min() >= folds:
            print(f"strata: {q2} age bins x sex, smallest cell {joint.value_counts().min()}")
            return pd.factorize(joint)[0]
    print("strata: 2 age bins (sex could not be balanced)")
    return pd.qcut(age, q=2, labels=False).to_numpy()


def build_splits(images: Sequence[str], ages, sex, seeds: Sequence[int], folds: int) -> pd.DataFrame:
    """The fold table: one row per image per seed, naming the fold that image is held out in.

    Reproducible from the seed alone. The strata are a function of the ages and sexes, and the
    seed is the only other thing StratifiedKFold uses, so the same arguments give the same table
    on any machine whether or not a saved copy exists.
    """
    strata = make_strata(ages, sex, folds)
    rows = []
    for s in seeds:
        skf = StratifiedKFold(folds, shuffle=True, random_state=s)
        for f, (_, va) in enumerate(skf.split(np.zeros(len(images)), strata)):
            rows += [dict(seed=s, fold=f, image=images[i]) for i in va]
    return pd.DataFrame(rows)


def get_splits(images: Sequence[str], ages, sex, seeds: Sequence[int], folds: int,
               runs_dir: str | Path) -> pd.DataFrame:
    """The saved fold table if it covers this image list and these seeds, otherwise a fresh one.

    A saved table is reused even if it holds extra seeds, which is what keeps an interrupted run
    on the folds it started with. A table that is missing an image or a seed is replaced whole.
    """
    path = Path(runs_dir) / SPLITS_CSV
    if path.exists():
        sp = pd.read_csv(path)
        if sorted(sp.image.unique()) == sorted(images) and set(seeds) <= set(sp.seed):
            print("reusing the saved folds")
            return sp
    sp = build_splits(images, ages, sex, seeds, folds)
    sp.to_csv(path, index=False)
    return sp


def fold_idx(splits: pd.DataFrame, images: Sequence[str], seed: int,
             fold: int) -> tuple[np.ndarray, np.ndarray]:
    """Row indices for one fold as (train, validation), in the row order of `images`.

    The cell kept the name-to-row map in the POS global; it is rebuilt here from `images`, which
    is the same 36-entry dict either way.
    """
    pos = {im: i for i, im in enumerate(images)}
    held = splits[(splits.seed == seed) & (splits.fold == fold)].image
    va = np.array(sorted(pos[i] for i in held))
    return np.setdiff1d(np.arange(len(images)), va), va


def fold_sizes(splits: pd.DataFrame, seed: int) -> pd.Series:
    """Validation images per fold for one seed, which the cell printed once the table was built."""
    return splits[splits.seed == seed].groupby("fold").size().rename("validation images per fold")


@dataclass(frozen=True)
class Splits:
    """The fold table together with the image order its row indices refer to.

    The cell could leave SPLITS and POS apart because both were globals. Pairing them keeps the
    table and the order it is read against together, so one cannot be passed without the other.
    Nothing here checks that the table's image names are the ones in `images`.
    """

    table: pd.DataFrame
    images: list[str]

    @property
    def seeds(self) -> list[int]:
        return sorted(self.table.seed.unique().tolist())

    @property
    def folds(self) -> int:
        return int(self.table.fold.nunique())

    def fold_idx(self, seed: int, fold: int) -> tuple[np.ndarray, np.ndarray]:
        return fold_idx(self.table, self.images, seed, fold)

    def sizes(self, seed: int) -> pd.Series:
        return fold_sizes(self.table, seed)
