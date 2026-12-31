"""The results ladder, the primary model in detail, and the four summary figures.

This is sections 14 and 15 of notebooks/model1_v4_kaggle.ipynb. The ladder, the paired
comparisons and the Tee that copies the printed report into runs/report.txt come from cell 29;
the per-group tables, the chart test and the figures come from cell 31. group_report,
bland_altman and fmt_p come from cell 11, which step 5 left in the notebook because metrics.py
holds the measurements and these three are reporting.

The two cells read RUNS, SMOKE, CONFIG, AGES, SEX, DA1, DF.batch, BASELINES, RUNG_DEFS and the
m26 chart mask from globals. All of them are arguments here. Functions that work something out
return a frame, functions that write part of the report print it, and the figure function returns
the figure rather than calling plt.show(), which is the notebook's job.

load_rung and the run-log file name are imported inside the two functions that use them, so
reading a finished run does not pull torch in through runners.py.
"""

from __future__ import annotations

import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from dental_age.metrics import (
    agreement_metrics,
    interval_coverage,
    n_required,
    paired_from_seeds,
    pred_sd,
)
from dental_age.rungs import expand

# Both sit at the top of the runs directory and travel in the results zip.
REPORT_TXT = "report.txt"
LADDER_CSV = "ladder.csv"

# The ladder columns section 14 prints before the paired comparisons.
ACCURACY_COLS = ["rung", "seeds", "MAE", "MAE_sd", "median_AE", "bias", "CCC", "calib_slope",
                 "within_1y"]


class Tee:
    """Print to the notebook and to runs/report.txt, so the printed results travel in the results zip."""

    def __init__(self, path, stream):
        self.f, self.s = open(path, "w"), stream

    def write(self, t):
        self.f.write(t)
        return self.s.write(t)

    def flush(self):
        self.f.flush()
        self.s.flush()

    def __getattr__(self, k):
        return getattr(self.s, k)


def stop_transcript() -> None:
    """Close the report file and put the real stdout back. Does nothing if nothing is running."""
    if isinstance(sys.stdout, Tee):
        sys.stdout.f.close()
        sys.stdout = sys.stdout.s


def start_transcript(runs_dir: str | Path) -> Tee:
    """Send everything printed from here on to stdout and to runs_dir/report.txt.

    Any transcript already running is closed first, so re-running the cell does not leave the
    previous file open.
    """
    stop_transcript()
    sys.stdout = Tee(Path(runs_dir) / REPORT_TXT, sys.stdout)
    return sys.stdout


def report_header(smoke: bool) -> str:
    """The first line of the report: when it was written, and whether the numbers mean anything."""
    return f"Model 1 v4 report, {time.strftime('%Y-%m-%d %H:%M')}, {'SMOKE TEST' if smoke else 'full run'}"


def fmt_p(p, n_flips: int = 100_000) -> str:
    return f"< {1 / (1 + n_flips):.5f}" if p <= 1 / (1 + n_flips) * 1.0001 else f"{p:.4f}"


def group_report(pred, true, sex, batch, chart=None) -> pd.DataFrame:
    d = pd.DataFrame(dict(true=np.asarray(true, float), pred=np.asarray(pred, float),
                          sex=np.where(np.asarray(sex) == 1, "male", "female"), batch=np.asarray(batch)))
    d["age group"] = pd.qcut(d.true, 3, labels=["youngest third", "middle third", "oldest third"])
    if chart is not None:
        d["chart"] = np.asarray(chart, float)
    rows = []
    for col in ("age group", "sex", "batch"):
        for g, s in d.groupby(col, observed=True):
            r = dict(group=f"{col}: {g}", n=len(s), MAE=(s.pred - s.true).abs().mean(),
                     bias=(s.pred - s.true).mean())
            if chart is not None and s.chart.notna().any():
                cs = s[s.chart.notna()]
                r["chart_MAE (where available)"] = (cs.chart - cs.true).abs().mean()
            rows.append(r)
    return pd.DataFrame(rows)


def bland_altman(ax, pred, true, title) -> None:
    pred, true = np.asarray(pred, float), np.asarray(true, float)
    m, diff = (pred + true) / 2, pred - true
    bias, sd = diff.mean(), diff.std(ddof=1)
    ax.scatter(m, diff, s=24, alpha=0.75)
    ax.axhline(bias, color="k", lw=1)
    for k in (-1.96, 1.96):
        ax.axhline(bias + k * sd, color="k", ls="--", lw=1)
    ax.set_xlabel("mean of predicted and true age (y)")
    ax.set_ylabel("predicted - true (y)")
    ax.set_title(f"{title}\nbias {bias:+.2f} y, limits {bias - 1.96 * sd:+.2f} to {bias + 1.96 * sd:+.2f}",
                 fontsize=9)


def collect_results(rungs: Sequence[str], ages, runs_dir: str | Path,
                    ensembles: Mapping[str, Sequence[str]] | None = None) -> dict[str, dict]:
    """RES: every rung that has finished, with the ensembles appended.

    An ensemble is added only when all of its members are there with the same number of seeds.
    They share seeds and folds, so averaging their predictions is still out-of-fold.
    """
    from dental_age.runners import load_rung  # here rather than at the top: runners imports torch

    res = {n: r for n in expand(rungs) if (r := load_rung(n, runs_dir)) is not None}
    assert res, "no finished rungs yet"
    for ens, members in (ensembles or {}).items():
        if all(m in res for m in members) and len({len(res[m]["preds"]) for m in members}) == 1:
            res[ens] = dict(name=ens, preds=np.mean([res[m]["preds"] for m in members], axis=0),
                            labels=np.asarray(ages, float))
    return res


def ladder_table(res: Mapping[str, dict], ages, baselines: Mapping[str, np.ndarray], chart,
                 has_chart, primary: str, runs_dir: str | Path | None = None,
                 n_flips: int = 20_000, n_boot: int = 4_000) -> pd.DataFrame:
    """One row per baseline and per rung: accuracy, then the gains against A0, the primary rung
    and the chart, each paired by image.

    The chart columns use only the images that have a DA1 reading. SHUFFLE gets the accuracy
    columns and nothing else, because a control has nothing to gain against. Written to
    runs_dir/ladder.csv when runs_dir is given.
    """
    ages, chart = np.asarray(ages, float), np.asarray(chart, float)
    has_chart = np.asarray(has_chart, bool)
    rows = [dict(rung=k, seeds="-", MAE=np.abs(v - ages).mean(), MAE_sd=np.nan,
                 median_AE=np.median(np.abs(v - ages)))
            for k, v in baselines.items()]
    for name, r in res.items():
        y, P = r["labels"], r["preds"]
        per_seed = [np.abs(p - y).mean() for p in P]
        m = agreement_metrics(P.mean(0), y)
        row = dict(rung=name, seeds=len(P), MAE=np.mean(per_seed),
                   MAE_sd=np.std(per_seed, ddof=1) if len(P) > 1 else 0,
                   median_AE=np.median(np.abs(P - y).mean(0)), bias=m["bias"], CCC=m["CCC"],
                   calib_slope=m["calib_slope"], within_1y=np.mean([(np.abs(p - y) <= 1).mean() for p in P]))
        if name != "SHUFFLE":
            for ref, tag in (("A0", "A0"), (primary, "prim")):
                if ref in res and name != ref:
                    o = paired_from_seeds(ages, res[ref]["preds"], P, n_flips=n_flips, n_boot=n_boot)
                    row.update({f"gain_vs_{tag}": o["mean_gain"], f"{tag}_ci_low": o["ci95"][0],
                                f"{tag}_ci_high": o["ci95"][1], f"{tag}_p": o["p_two_sided"]})
            o = paired_from_seeds(ages[has_chart], chart[has_chart], P[:, has_chart],
                                  n_flips=n_flips, n_boot=n_boot)
            row.update(MAE_26=np.abs(P[:, has_chart] - ages[has_chart]).mean(),
                       gain_vs_chart=o["mean_gain"], chart_ci_low=o["ci95"][0],
                       chart_ci_high=o["ci95"][1], chart_p=o["p_two_sided"])
        rows.append(row)
    ladder = pd.DataFrame(rows)
    if runs_dir is not None:
        ladder.to_csv(Path(runs_dir) / LADDER_CSV, index=False)
    return ladder


def comparison_table(ladder: pd.DataFrame, res: Mapping[str, dict], primary: str) -> pd.DataFrame:
    """The ladder's rungs with each gain and its 95% CI folded into one printable column."""
    cmp = ladder[ladder.rung.isin(res) & (ladder.rung != "SHUFFLE")].copy()
    fmt_ci = lambda r, p: (f"{r[f'gain_vs_{p}']:+.3f} [{r[f'{p}_ci_low']:+.3f}, {r[f'{p}_ci_high']:+.3f}]"
                           if pd.notna(r.get(f"gain_vs_{p}")) else "-")
    cmp["gain vs A0 [95% CI]"] = [fmt_ci(r, "A0") if "gain_vs_A0" in cmp else "-" for _, r in cmp.iterrows()]
    cmp["p vs A0"] = cmp["A0_p"].map(lambda v: "-" if pd.isna(v) else f"{v:.3f}") if "A0_p" in cmp else "-"
    cmp[f"gain vs {primary} [95% CI]"] = [fmt_ci(r, "prim") for _, r in cmp.iterrows()]
    cmp[f"p vs {primary}"] = (cmp["prim_p"].map(lambda v: "-" if pd.isna(v) else f"{v:.3f}")
                              if "prim_p" in cmp else "-")
    cmp["gain vs chart [95% CI]"] = [fmt_ci(r, "chart") for _, r in cmp.iterrows()]
    cmp["p vs chart"] = cmp["chart_p"].map(lambda v: f"{v:.3f}")
    return cmp


def print_ladder(ladder: pd.DataFrame, res: Mapping[str, dict], ages, chart, has_chart,
                 primary: str, runs_dir: str | Path,
                 ensembles: Mapping[str, Sequence[str]] | None = None) -> None:
    """The three tables of section 14, and the line counting the configurations run so far."""
    from dental_age.runners import RUN_LOG_CSV  # here rather than at the top: runners imports torch

    ages, chart = np.asarray(ages, float), np.asarray(chart, float)
    has_chart = np.asarray(has_chart, bool)
    print("ACCURACY ON ALL 36 IMAGES (out-of-fold; MAE = mean over seeds, MAE_sd = spread between seeds)")
    print(ladder[ACCURACY_COLS].round(3).to_string(index=False))
    cmp = comparison_table(ladder, res, primary)
    print(f"\nPAIRED COMPARISONS (positive gain = this rung is closer to the true age). "
          f"Chart MAE on its 26 images: {np.abs(chart[has_chart] - ages[has_chart]).mean():.3f} y")
    print(cmp[["rung", "gain vs A0 [95% CI]", "p vs A0", f"gain vs {primary} [95% CI]",
               f"p vs {primary}"]].to_string(index=False))
    print(cmp[["rung", "MAE_26", "gain vs chart [95% CI]", "p vs chart"]].round(3).to_string(index=False))
    print(f"\nconfigurations run so far (from run_log.csv): "
          f"{len(pd.read_csv(Path(runs_dir) / RUN_LOG_CSV))}; "
          f"the {len(ensembles or {})} ensembles add no training")


def print_shuffle_control(res: Mapping[str, dict], ladder: pd.DataFrame,
                          baselines: Mapping[str, np.ndarray], ages) -> None:
    """The leak check. Trained on shuffled ages the model should do no better than the mean."""
    if "SHUFFLE" not in res:
        return
    sh = ladder.set_index("rung").loc["SHUFFLE", "MAE"]
    base = np.abs(baselines["predict the mean (LOO)"] - np.asarray(ages, float)).mean()
    print(f"\nshuffle control: MAE {sh:.3f} y vs mean baseline {base:.3f} y -> "
          + ("as expected, the model cannot learn shuffled ages" if sh > base - 0.3 else
             "CHECK: the model does well on shuffled ages, which points to a leak"))


def rungs_to_show(res: Mapping[str, dict], ladder: pd.DataFrame, primary: str) -> list[str]:
    """The primary rung, and the lowest-MAE rung as well when that is a different one.

    The primary was chosen from the v3 run. The lowest-MAE rung was picked after seeing these
    results, so it is shown next to the primary rather than in place of it.
    """
    chosen = primary if primary in res else next(n for n in res if n != "SHUFFLE")
    cands = ladder[ladder.rung.isin([n for n in res if n != "SHUFFLE"])]
    best = cands.sort_values("MAE").rung.iloc[0]
    return [chosen] + ([best] if best != chosen else [])


def detail_report(name: str, r: Mapping, desc: str, ages, sex, batch, chart, has_chart) -> None:
    """One rung in detail: accuracy per group, its own 90% interval, and the test against the chart.

    `desc` is the rung's line from RUNG_DEFS. The interval block is skipped for the ridge rungs
    and the ensembles, which save no age distribution.
    """
    ages, chart = np.asarray(ages, float), np.asarray(chart, float)
    has_chart = np.asarray(has_chart, bool)
    P, y = r["preds"], r["labels"]
    pm = P.mean(0)
    print(f"\n===== {name}: {desc}")
    print(group_report(pm, y, sex, batch, chart).round(3).to_string(index=False))
    if "P" in r:
        cov90, w90 = interval_coverage(r["P"], r["bins"], y)
        sd = pred_sd(r["P"], r["bins"])
        rho, p = stats.spearmanr(sd, np.abs(pm - y))
        print(f"model's own 90% interval: covers {cov90 * 100:.0f}% of images, mean width {w90:.2f} y; "
              f"Spearman(predicted spread, |error|) = {rho:.2f} (p {p:.2f})")
    o = paired_from_seeds(ages[has_chart], chart[has_chart], P[:, has_chart])
    sd_d = o["sd_d"]
    print(f"vs chart on 26: gain {o['mean_gain']:+.3f} y, 95% CI [{o['ci95'][0]:+.3f}, {o['ci95'][1]:+.3f}], "
          f"two-sided p {fmt_p(o['p_two_sided'])} (negative = chart closer). "
          f"Images needed to detect a 0.25-y gain at 80% power (two-sided): {n_required(sd_d, 0.25)}")


def detail_figures(name: str, r: Mapping, ages, batch, chart, has_chart,
                   runs_dir: str | Path | None = None):
    """The four panels: predicted against true, two Bland-Altman plots, and bias by year of age.

    Saved to runs_dir/{name}_figures.png when runs_dir is given. The figure is returned rather
    than shown, so the notebook decides when to draw it.
    """
    ages, chart = np.asarray(ages, float), np.asarray(chart, float)
    has_chart = np.asarray(has_chart, bool)
    batch = pd.Series(np.asarray(batch))
    y, pm = np.asarray(r["labels"], float), r["preds"].mean(0)
    fig, ax = plt.subplots(1, 4, figsize=(21, 4.4))
    for b, mk in (("old", "o"), ("new", "s")):
        k = (batch == b).to_numpy()
        ax[0].scatter(y[k], pm[k], marker=mk, s=30, alpha=0.8, label=f"{b} images")
    lim = [min(y.min(), pm.min()) - 1, max(y.max(), pm.max()) + 1]
    ax[0].plot(lim, lim, "k--", lw=1)
    ax[0].set(xlim=lim, ylim=lim, xlabel="true age (y)", ylabel="predicted age (y)",
              title=f"{name}: predicted vs true (seed-averaged)")
    ax[0].legend()
    bland_altman(ax[1], pm, y, name)
    bland_altman(ax[2], chart[has_chart], ages[has_chart], "chart (DA1), 26 images")
    band = np.floor(y).astype(int)
    g = pd.Series(pm - y).groupby(band).mean()
    ax[3].bar(g.index.astype(str), g.values, color="#3b6ea5")
    ax[3].axhline(0, color="k", lw=1)
    ax[3].set(xlabel="true age (whole years)", ylabel="mean signed error (y)", title="bias by age")
    plt.tight_layout()
    if runs_dir is not None:
        fig.savefig(Path(runs_dir) / f"{name}_figures.png", dpi=130, bbox_inches="tight")
    return fig
