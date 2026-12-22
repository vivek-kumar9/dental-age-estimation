"""The evaluation toolkit: agreement metrics, bootstrap intervals, the paired permutation test
and the power calculation.

This is section 6 of notebooks/model1_v4_kaggle.ipynb. The definitions match Model_1_new, so the
numbers stay comparable.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy import stats


def lin_ccc(x, y) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    return 2 * np.cov(x, y, ddof=0)[0, 1] / (x.var() + y.var() + (x.mean() - y.mean()) ** 2)


def agreement_metrics(pred, true) -> dict[str, float]:
    pred, true = np.asarray(pred, float), np.asarray(true, float)
    e = pred - true
    a = np.abs(e)
    sd = e.std(ddof=1)
    return dict(n=len(e), MAE=a.mean(), RMSE=np.sqrt((e ** 2).mean()), median_AE=np.median(a),
                bias=e.mean(), SD_error=sd, LoA_low=e.mean() - 1.96 * sd, LoA_high=e.mean() + 1.96 * sd,
                within_0_5y=(a <= 0.5).mean(), within_1y=(a <= 1).mean(), within_2y=(a <= 2).mean(),
                CCC=lin_ccc(pred, true), calib_slope=np.polyfit(true, pred, 1)[0])


def boot_ci(values, stat: Callable[..., np.ndarray] = np.mean, n_boot: int = 10_000,
            seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    v = np.asarray(values, float)
    idx = rng.integers(0, len(v), size=(n_boot, len(v)))
    return tuple(np.percentile(stat(v[idx], axis=1), [2.5, 97.5]))


def paired_test_from_d(d, n_flips: int = 100_000, n_boot: int = 10_000,
                       seed: int = 42) -> dict[str, object]:
    """d_i > 0 means the model is closer to the true age than the comparator on image i."""
    rng = np.random.default_rng(seed)
    d = np.asarray(d, float)
    n, obs = len(d), d.mean()
    null = (rng.choice([-1.0, 1.0], size=(n_flips, n)) * d).mean(axis=1)
    boot = rng.choice(d, size=(n_boot, n)).mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return dict(n=n, mean_gain=obs, sd_d=d.std(ddof=1), se_paired=d.std(ddof=1) / np.sqrt(n),
                p_one_sided=(1 + (null >= obs).sum()) / (1 + n_flips),
                p_two_sided=(1 + (np.abs(null) >= abs(obs)).sum()) / (1 + n_flips),
                ci95=(lo, hi), better_on=int((d > 0).sum()), worse_on=int((d < 0).sum()), d=d, null=null)


def paired_from_seeds(true, ref, preds, **kw) -> dict[str, object]:
    """ref and preds: seeds x images (or one row). Each image's absolute error is averaged over
    seeds first, so n stays equal to the number of images."""
    true = np.asarray(true, float)
    ref, preds = np.atleast_2d(np.asarray(ref, float)), np.atleast_2d(np.asarray(preds, float))
    d = np.abs(ref - true).mean(0) - np.abs(preds - true).mean(0)
    return paired_test_from_d(d, **kw)


def power_t(n: int, sigma: float, delta: float, alpha: float = 0.05,
            two_sided: bool = True) -> float:
    df, nc = n - 1, delta * np.sqrt(n) / sigma
    tcrit = stats.t.ppf(1 - alpha / (2 if two_sided else 1), df)
    pw = 1 - stats.nct.cdf(tcrit, df, nc)
    return pw + (stats.nct.cdf(-tcrit, df, nc) if two_sided else 0)


def n_required(sigma: float, delta: float, alpha: float = 0.05, power: float = 0.80,
               two_sided: bool = True, n_max: int = 5000) -> int:
    n = 3
    while power_t(n, sigma, delta, alpha, two_sided) < power and n < n_max:
        n += 1
    return n


def pred_sd(P: np.ndarray, bins: np.ndarray) -> np.ndarray:
    mu = (P * bins[None, :]).sum(1, keepdims=True)
    return np.sqrt((P * (bins[None, :] - mu) ** 2).sum(1))


def interval_coverage(P: np.ndarray, bins: np.ndarray, target,
                      level: float = 0.90) -> tuple[float, float]:
    step = np.median(np.diff(bins))
    cdf = np.cumsum(P, axis=1)
    a = (1 - level) / 2
    lo, hi = bins[(cdf >= a).argmax(axis=1)], bins[(cdf >= 1 - a).argmax(axis=1)]
    return float(((target >= lo - step / 2) & (target <= hi + step / 2)).mean()), float((hi - lo).mean())
