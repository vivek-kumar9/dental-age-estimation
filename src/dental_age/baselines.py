"""The leave-one-out baselines a model has to beat, and the chart comparators built from DA1.

This is section 7 of notebooks/model1_v4_kaggle.ipynb, together with loo_chart_baselines from
section 6. The cell read AGES, SEX, N, HAS_DA1 and DA1 from globals and printed its two tables;
here every array is an argument and the tables come back as frames.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, TheilSenRegressor
from sklearn.model_selection import LeaveOneOut

from dental_age.metrics import paired_test_from_d


def mean_baselines(ages, sex) -> dict[str, np.ndarray]:
    """The two age-only comparators, each image scored by the mean of the other 35."""
    ages, sex = np.asarray(ages, float), np.asarray(sex, float)
    n = len(ages)
    return {
        "predict the mean (LOO)": np.array([np.delete(ages, i).mean() for i in range(n)]),
        "predict the mean for that sex (LOO)": np.array(
            [np.delete(ages, i)[np.delete(sex, i) == sex[i]].mean() for i in range(n)]),
    }


def loo_chart_baselines(y, chart, sex) -> dict[str, np.ndarray]:
    """Chart-based comparators on the images that have DA1, each fitted without the image it scores."""
    y, chart, sex = (np.asarray(v, float) for v in (y, chart, sex))
    n, r = len(y), y - chart

    def loo_fit(X, model):
        p = np.zeros(n)
        for tr, te in LeaveOneOut().split(X):
            p[te] = model.fit(X[tr], y[tr]).predict(X[te])
        return p

    return {"chart as is": chart,
            "chart + LOO mean offset": np.array([chart[i] + np.delete(r, i).mean() for i in range(n)]),
            "LOO least-squares line": loo_fit(chart.reshape(-1, 1), LinearRegression()),
            "LOO Theil-Sen line": loo_fit(chart.reshape(-1, 1), TheilSenRegressor(random_state=0)),
            "LOO line on chart + sex": loo_fit(np.c_[chart, sex], LinearRegression())}


def mean_baseline_table(ages, sex) -> pd.DataFrame:
    """MAE of each age-only comparator over all images, which the cell printed a line at a time."""
    ages = np.asarray(ages, float)
    return pd.DataFrame([dict(comparator=name, n=len(ages), MAE=np.abs(pred - ages).mean())
                         for name, pred in mean_baselines(ages, sex).items()])


def chart_baseline_table(ages, chart, sex, n_flips: int = 20_000) -> pd.DataFrame:
    """The chart comparator table, with each row's gain measured against the chart as is.

    `chart` is NaN where the hospital supplied no reading, and those images are dropped, which
    is what the cell's HAS_DA1 mask did. Comparison only, never a model input.
    """
    ages, chart, sex = (np.asarray(v, float) for v in (ages, chart, sex))
    has_chart = ~np.isnan(chart)
    ages, chart, sex = ages[has_chart], chart[has_chart], sex[has_chart]
    rows = []
    for name, pred in loo_chart_baselines(ages, chart, sex).items():
        row = dict(comparator=name, MAE=np.abs(pred - ages).mean(),
                   median_AE=np.median(np.abs(pred - ages)))
        if name != "chart as is":
            o = paired_test_from_d(np.abs(chart - ages) - np.abs(pred - ages), n_flips=n_flips)
            row.update(gain_vs_chart=o["mean_gain"], p_two_sided=o["p_two_sided"])
        rows.append(row)
    return pd.DataFrame(rows)
