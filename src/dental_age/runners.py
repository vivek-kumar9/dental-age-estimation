"""The per-rung runners: fine-tuning, the frozen-feature ridge, and reading saved results back.

This is section 11 of notebooks/model1_v4_kaggle.ipynb. run_finetune, run_ridge, load_rung and
finish come from cell 21 with the two helpers they call: seed_file, and embed_all, which only
run_ridge uses. log_run comes from cell 11; step 5 left it in the notebook because metrics.py
holds the measurements, and this is its only caller.

The cell read RUNS, SEEDS, N, FOLDS, IMAGES, IMS, AGES, SEX, DEV and PRETRAINED from globals, and
reached the folds through the SPLITS and POS globals behind fold_idx. All of them are arguments
here: the fold table and the image order it is read against arrive together as a splits.Splits,
and `ims` is the dict of image variants the notebook held in IMS.

Results are still one file per seed, so an interrupted run continues where it stopped. Each loop
skips a seed whose npz is already on disk, run_ridge reuses a saved embeddings.npy instead of
running the backbone again, and finish does nothing once done.json exists.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from dental_age.datasets import build_tf
from dental_age.splits import Splits
from dental_age.train import train_fold

# Both sit at the top of the runs directory and are read by later sections, not just written here.
RUN_LOG_CSV = "run_log.csv"
DONE_JSON = "done.json"


def log_run(path, **info) -> None:
    """Append one row to the run log, writing the header only if the file is new."""
    row = pd.DataFrame([{**info, "time": pd.Timestamp.now().isoformat(timespec="seconds")}])
    row.to_csv(path, mode="a", header=not Path(path).exists(), index=False)


def seed_file(runs_dir: str | Path, name: str, s: int) -> Path:
    """Where one seed of one rung saves its out-of-fold predictions."""
    return Path(runs_dir) / name / f"seed_{s}.npz"


def run_finetune(name: str, R: dict, labels, ims: Mapping[str, Sequence], sex, splits: Splits,
                 folds: int, seeds: Sequence[int], runs_dir: str | Path, device: torch.device,
                 workers: int, init_state=None) -> None:
    """Train one rung over every fold of every seed and save the out-of-fold predictions.

    `labels` is the age array to fit, which is the permuted one for the SHUFFLE control, and
    `init_state` the pre-trained weights every fold starts from on rung E. Grad-CAM is asked for
    on the first seed only, as the cell did with `k == 0`.
    """
    out = Path(runs_dir) / name
    out.mkdir(exist_ok=True)
    rung_seeds = R["seeds"] or seeds
    n = len(labels)
    for k, s in enumerate(rung_seeds):
        if seed_file(runs_dir, name, s).exists():
            print(f"{name} seed {s}: already done")
            continue
        t0 = time.time()
        pred, P = np.zeros(n), np.zeros((n, len(R["bins"])), np.float32)
        hists, cams = [], {}
        for f in range(folds):
            tr, va = splits.fold_idx(s, f)
            pr, Pf, h, cm = train_fold(R, tr, va, s, f, labels, ims, sex, device, workers,
                                       init_state=init_state, want_cam=(R["cam"] and k == 0))
            pred[va], P[va] = pr, Pf
            hists.append(h.assign(seed=s, fold=f))
            if cm is not None:
                cams.update({splits.images[i]: c for i, c in zip(va, cm)})
            print(f"  {name} seed {s} fold {f}: MAE {np.abs(pr - labels[va]).mean():.3f} "
                  f"({h.steps.iloc[0]} steps/epoch, {time.time() - t0:.0f}s so far)")
        np.savez_compressed(seed_file(runs_dir, name, s), pred=pred, P=P, labels=labels, bins=R["bins"])
        pd.concat(hists).to_csv(out / f"history_seed_{s}.csv", index=False)
        if cams:
            np.savez_compressed(out / "gradcam.npz", **{k2.split(".")[0]: v for k2, v in cams.items()})
        print(f"{name} seed {s}: out-of-fold MAE {np.abs(pred - labels).mean():.3f} y "
              f"({(time.time() - t0) / 60:.1f} min)")


@torch.no_grad()
def embed_all(R: dict, ims: Mapping[str, Sequence], device: torch.device,
              pretrained: bool) -> np.ndarray:
    """One frozen-backbone feature vector per image, averaged with the horizontally flipped copy.

    `pretrained` is the run's flag rather than R["pretrained"], because the ridge rungs do not
    extend the fine-tuning preset and so carry no pretrained key of their own.
    """
    kw = dict(pretrained=pretrained, num_classes=0)
    if "vit" in R["backbone"]:
        kw["img_size"] = R["size"]
    net = timm.create_model(R["backbone"], **kw).eval().to(device)
    tf = build_tf(R["size"], False, "v3")
    feats = []
    for im in ims[R["input"]]:
        x = tf(im)[None].to(device)
        feats.append(((net(x) + net(torch.flip(x, dims=[-1]))) / 2)[0].float().cpu().numpy())
    del net
    return np.stack(feats)


def run_ridge(name: str, R: dict, ages, ims: Mapping[str, Sequence], sex, splits: Splits,
              folds: int, seeds: Sequence[int], runs_dir: str | Path, device: torch.device,
              pretrained: bool) -> None:
    """Ridge on frozen features plus sex, with the pipeline picked by an inner CV on each fold.

    The embeddings are saved next to the per-seed files, so the backbone runs once per rung
    however many times this is called.
    """
    out = Path(runs_dir) / name
    out.mkdir(exist_ok=True)
    emb_path = out / "embeddings.npy"
    if emb_path.exists():
        E = np.load(emb_path)
    else:
        E = embed_all(R, ims, device, pretrained)
        np.save(emb_path, E)
    X = np.c_[E, sex]
    print(f"{name}: {E.shape[1]}-dim frozen features + sex, nothing trained on the pixels")
    for s in seeds:
        if seed_file(runs_dir, name, s).exists():
            print(f"{name} seed {s}: already done")
            continue
        pred, chosen = np.zeros(len(ages)), []
        for f in range(folds):
            tr, va = splits.fold_idx(s, f)
            n_inner = len(tr) - math.ceil(len(tr) / 5)
            pcas = ["passthrough"] + [PCA(k, random_state=0) for k in (4, 8, 16) if k < n_inner - 1]
            pipe = Pipeline([("sc", StandardScaler()), ("pca", "passthrough"), ("ridge", Ridge())])
            gs = GridSearchCV(pipe, {"pca": pcas, "ridge__alpha": [0.1, 1, 10, 100, 1e3, 1e4]},
                              cv=KFold(5, shuffle=True, random_state=s), scoring="neg_mean_absolute_error")
            gs.fit(X[tr], ages[tr])
            pred[va] = gs.predict(X[va])
            chosen.append(str(gs.best_params_))
        np.savez_compressed(seed_file(runs_dir, name, s), pred=pred, labels=ages)
        print(f"{name} seed {s}: out-of-fold MAE {np.abs(pred - ages).mean():.3f} y | "
              f"most chosen: {pd.Series(chosen).mode().iloc[0]}")


def load_rung(name: str, runs_dir: str | Path) -> dict | None:
    """Every saved seed of one rung in one dict, or None if the rung has not run yet.

    The per-seed predictions are stacked, the age distributions are averaged over seeds, and the
    Grad-CAM maps come along if the rung saved any.
    """
    files = sorted((Path(runs_dir) / name).glob("seed_*.npz"))
    if not files:
        return None
    zs = [np.load(f) for f in files]
    r = dict(name=name, preds=np.stack([z["pred"] for z in zs]), labels=zs[0]["labels"])
    if "P" in zs[0]:
        r["P"], r["bins"] = np.mean([z["P"] for z in zs], axis=0), zs[0]["bins"]
    cam = Path(runs_dir) / name / "gradcam.npz"
    if cam.exists():
        r["cams"] = dict(np.load(cam))
    return r


def finish(name: str, R: dict, seeds: Sequence[int], runs_dir: str | Path) -> None:
    """Write done.json and one run_log.csv row, once every seed the rung asked for has a file.

    Returns without writing anything if the rung is short of seeds or is already marked done, so
    calling it after an interrupted run is safe.
    """
    r = load_rung(name, runs_dir)
    want = len(R.get("seeds") or seeds)
    done = Path(runs_dir) / name / DONE_JSON
    if r is None or len(r["preds"]) < want or done.exists():
        return
    per_seed = [np.abs(p - r["labels"]).mean() for p in r["preds"]]
    done.write_text(json.dumps(dict(desc=R["desc"], mae_per_seed=per_seed), indent=2))
    log_run(Path(runs_dir) / RUN_LOG_CSV, rung=name, desc=R["desc"], seeds=len(per_seed),
            mae_mean=float(np.mean(per_seed)), mae_sd=float(np.std(per_seed, ddof=1)) if len(per_seed) > 1 else 0.0,
            config=json.dumps({k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in R.items()
                               if k not in ("bins",)}, default=str))
