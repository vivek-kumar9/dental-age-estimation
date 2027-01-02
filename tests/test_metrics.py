"""Tests for dental_age.metrics: CCC identities, bootstrap interval coverage, and the paired
permutation test when there is no real difference to find.

These functions come from section 6 of notebooks/model1_v4_kaggle.ipynb, where nothing checked
them. Every expected value below is either worked out by hand or computed a second way.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from dental_age.metrics import (
    agreement_metrics,
    boot_ci,
    lin_ccc,
    paired_from_seeds,
    paired_test_from_d,
)

# --- CCC against known cases ---


def test_ccc_is_one_when_both_readings_are_identical():
    x = np.array([6.1, 8.0, 11.5, 14.2, 16.3])
    assert lin_ccc(x, x) == pytest.approx(1.0)


def test_ccc_of_a_pure_shift_follows_the_closed_form():
    """A reading shifted by c scores 2v / (2v + c^2). Here v is 2, so c = 1 gives 0.8."""
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    assert x.var() == 2.0
    assert lin_ccc(x, x + 1) == pytest.approx(4 / 5)
    assert lin_ccc(x, x + 2) == pytest.approx(4 / 8)


def test_ccc_is_minus_one_when_one_reading_mirrors_the_other():
    x = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    assert lin_ccc(x, -x) == pytest.approx(-1.0)


def test_ccc_matches_the_same_quantity_built_from_pearson_r():
    """CCC is r, scaled down by how far the two readings differ in mean and in spread."""
    rng = np.random.default_rng(3)
    for _ in range(5):
        true = rng.normal(11.0, 2.5, 30)
        pred = true + rng.normal(0.4, 1.0, 30)
        r = stats.pearsonr(pred, true).statistic
        expected = (2 * r * pred.std() * true.std()
                    / (pred.var() + true.var() + (pred.mean() - true.mean()) ** 2))
        assert lin_ccc(pred, true) == pytest.approx(expected)
        assert abs(lin_ccc(pred, true)) <= abs(r) + 1e-12


def test_ccc_does_not_depend_on_argument_order():
    rng = np.random.default_rng(4)
    true, pred = rng.normal(11.0, 2.5, 30), rng.normal(11.0, 2.5, 30)
    assert lin_ccc(pred, true) == pytest.approx(lin_ccc(true, pred))


def test_agreement_metrics_on_a_case_worked_out_by_hand():
    true = np.array([10.0, 12.0, 14.0, 16.0])
    pred = np.array([11.0, 11.0, 15.0, 15.0])  # errors +1, -1, +1, -1
    m = agreement_metrics(pred, true)
    assert m["n"] == 4
    assert m["MAE"] == pytest.approx(1.0)
    assert m["RMSE"] == pytest.approx(1.0)
    assert m["median_AE"] == pytest.approx(1.0)
    assert m["bias"] == pytest.approx(0.0)
    assert m["SD_error"] == pytest.approx(np.sqrt(4 / 3))
    assert m["LoA_low"] == pytest.approx(-1.96 * np.sqrt(4 / 3))
    assert m["LoA_high"] == pytest.approx(1.96 * np.sqrt(4 / 3))
    assert m["within_0_5y"] == 0.0
    assert m["within_1y"] == 1.0
    assert m["within_2y"] == 1.0
    assert m["CCC"] == pytest.approx(8 / 9)
    assert m["calib_slope"] == pytest.approx(0.8)


# --- bootstrap intervals ---


def test_boot_ci_repeats_exactly_for_a_given_seed():
    v = np.array([6.1, 8.0, 11.5, 14.2, 16.3, 9.4])
    assert boot_ci(v, n_boot=500, seed=7) == boot_ci(v, n_boot=500, seed=7)


def test_boot_ci_of_a_constant_is_that_constant():
    lo, hi = boot_ci(np.full(8, 0.92), n_boot=200, seed=1)
    assert lo == pytest.approx(0.92)
    assert hi == pytest.approx(0.92)


def test_boot_ci_brackets_the_sample_mean():
    v = np.random.default_rng(12).normal(0.92, 0.5, 36)
    lo, hi = boot_ci(v, n_boot=2000, seed=1)
    assert lo < v.mean() < hi


def test_boot_ci_covers_the_true_mean_about_19_times_in_20():
    """2000 samples of 36 from a known mean, counting how often the interval holds it.

    The percentile bootstrap undercovers at n = 36. This run lands at 0.93, not 0.95, which
    is worth knowing because every interval quoted in the README comes out of this function.
    """
    master = np.random.default_rng(6031769)
    true_mean, reps, covered = 0.9, 2000, 0
    for _ in range(reps):
        sample = master.normal(true_mean, 0.5, size=36)
        lo, hi = boot_ci(sample, n_boot=600, seed=int(master.integers(1 << 31)))
        covered += lo <= true_mean <= hi
    assert 0.90 <= covered / reps <= 0.97


# --- the paired permutation test with nothing to find ---


def test_permutation_reports_no_gain_when_the_errors_cancel_exactly():
    """d sums to zero, so every sign flip is at least as extreme as the observed mean."""
    res = paired_test_from_d(np.array([-3.0, -1.0, 1.0, 3.0]),
                             n_flips=2000, n_boot=500, seed=11)
    assert res["n"] == 4
    assert res["mean_gain"] == 0.0
    assert res["p_two_sided"] == 1.0
    assert res["better_on"] == 2
    assert res["worse_on"] == 2
    lo, hi = res["ci95"]
    assert lo <= 0.0 <= hi


def test_two_sided_p_does_not_depend_on_which_model_is_the_reference():
    d = np.array([0.4, -0.1, 0.9, -0.3, 0.2])
    forward = paired_test_from_d(d, n_flips=2000, n_boot=500, seed=11)
    backward = paired_test_from_d(-d, n_flips=2000, n_boot=500, seed=11)
    assert forward["p_two_sided"] == backward["p_two_sided"]
    assert forward["mean_gain"] == pytest.approx(-backward["mean_gain"])
    assert forward["p_one_sided"] != backward["p_one_sided"]


def test_permutation_rarely_flags_noise_as_a_difference():
    """1000 paired sets with no real gain. Roughly 5 in 100 should land under p = 0.05."""
    master = np.random.default_rng(20240101)
    reps, flagged, held_zero = 1000, 0, 0
    for _ in range(reps):
        d = master.normal(0.0, 0.5, size=36)
        res = paired_test_from_d(d, n_flips=4000, n_boot=200,
                                 seed=int(master.integers(1 << 31)))
        flagged += res["p_two_sided"] < 0.05
        lo, hi = res["ci95"]
        held_zero += lo <= 0.0 <= hi
    assert flagged / reps < 0.10  # this run: 0.062
    assert held_zero / reps > 0.88  # this run: 0.920


def test_permutation_does_flag_a_real_half_year_gain():
    """The same test on 36 images built to have a mean gain of exactly 0.5 y, so that a
    test which never fires would fail here."""
    noise = np.random.default_rng(5).normal(0.0, 0.5, 36)
    res = paired_test_from_d(noise - noise.mean() + 0.5,
                             n_flips=10_000, n_boot=2000, seed=2)
    assert res["mean_gain"] == pytest.approx(0.5)
    assert res["p_two_sided"] < 0.01
    assert res["ci95"][0] > 0.0


def test_permutation_p_has_a_floor_and_never_reports_zero():
    """When no flip is as extreme as the observed gain, p is 1 / (1 + n_flips) rather than 0.
    The report prints that floor as "< 0.00001" instead of claiming certainty."""
    noise = np.random.default_rng(5).normal(0.0, 0.5, 36)
    d = noise - noise.mean() + 3.0
    for n_flips in (2_000, 10_000):
        res = paired_test_from_d(d, n_flips=n_flips, n_boot=200, seed=2)
        assert res["p_two_sided"] == pytest.approx(1 / (1 + n_flips))
        assert res["p_one_sided"] == pytest.approx(1 / (1 + n_flips))


def test_paired_from_seeds_finds_nothing_between_a_run_and_itself():
    """Errors are averaged over seeds first, so n stays at 36 images, not 5 x 36."""
    rng = np.random.default_rng(9)
    true = rng.uniform(6.0, 16.0, 36)
    run = true + rng.normal(0.0, 1.0, size=(5, 36))
    res = paired_from_seeds(true, run, run, n_flips=2000, n_boot=500, seed=3)
    assert res["n"] == 36
    assert res["mean_gain"] == 0.0
    assert res["sd_d"] == 0.0
    assert res["p_two_sided"] == 1.0
    assert res["better_on"] == 0
    assert res["worse_on"] == 0
