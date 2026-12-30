"""Rung E's pre-training on the public Zenodo set, and the held-out check that it learned age.

This is section 12 of notebooks/model1_v4_kaggle.ipynb; load_zenodo and zenodo_pretrain_state come
from cell 23. Zenodo record 16745408 (CC BY 4.0) is 296 digital panoramic radiographs, ages 9-19,
with the age in whole years in the file name ("17 5.jpg" = 17 years) and no sex column. Each image
goes through the same steps as ours and gets the label age + 0.5, the expected age of someone with
that many completed years, with sex set to 0.5 for unknown. Pre-training touches none of our 36
images, so it is done once, saved, and reused as the starting point of every fold. Most of the
set is only 400x187 px, so its crops are upscaled about 2.4x and are blurrier than ours.

The cell read CONFIG["zenodo_zip"], DATA, CACHE, RUNS, IN_KAGGLE and SMOKE from globals, and found
the images through find_inputs, which belongs to the image unpacking in section 4 and stays there.
The {name: path} mapping that call returns is an argument here, as are the paths and the device and
worker count fit needs.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from sklearn.model_selection import train_test_split

from dental_age.preprocess import clahe_gray, shrink
from dental_age.train import fit

ZEN_BOX = (0.20, 0.15, 0.80, 0.88)  # x0, y0, x1, y1 around the teeth, checked by eye on 16 images of all sizes

# The file names find_inputs matches in the zip, which the cell passed inline: "17 5.jpg", "17_5.jpg", "17.jpg".
ZEN_PATTERN = r"\d+(?:[\s_-]+\d+)?\.jpe?g"


def load_zenodo(files: Mapping[str, Path]) -> tuple[list[str], list[Image.Image], np.ndarray] | None:
    """The Zenodo images cropped, grayscaled and CLAHE'd as ours are, or None when the set is not there.

    `files` is what find_inputs(zenodo_zip, ZEN_PATTERN, cache_dir / "zenodo") returned; the cell
    made that call here and reached DATA and CACHE through globals.
    """
    if len(files) < 100:  # the set has 296; fewer means it is not there
        return None
    names = sorted(files)
    ims, ages = [], []
    for n in names:
        im = ImageOps.exif_transpose(Image.open(files[n])).convert("L")
        W, H = im.size
        box = (round(ZEN_BOX[0] * W), round(ZEN_BOX[1] * H), round(ZEN_BOX[2] * W), round(ZEN_BOX[3] * H))
        ims.append(clahe_gray(shrink(im.crop(box))).convert("RGB"))
        ages.append(int(re.match(r"\d+", n).group()) + 0.5)
    return names, ims, np.array(ages)


def zenodo_pretrain_state(R: dict, files: Mapping[str, Path], zenodo_zip: str, data_dir: str | Path,
                          runs_dir: str | Path, cache_dir: str | Path, device: torch.device,
                          workers: int, smoke: bool = False, cache_weights: bool = False):
    """Pre-trained weights for rung E, or None when the Zenodo set is missing. The weights (about 110 MB) are
    kept next to the results so an interrupted Colab run can reuse them; on Kaggle, where a run cannot be
    resumed, they stay out of the output folder.

    `cache_weights` is that last rule as a flag and took the IN_KAGGLE global: True writes the weights
    to `cache_dir` rather than the rung folder. `zenodo_zip` and `data_dir` are named in the message
    printed when the set is missing, which says where to put the zip, and nowhere else.
    """
    out = Path(runs_dir) / "E"  # rung E_w pre-trains on Zenodo too and reads these files, so this runs once
    out.mkdir(exist_ok=True)
    path = (Path(cache_dir) if cache_weights else out) / "pretrain.pt"
    if path.exists() and (out / "pretrain.json").exists():
        print("rung E: using the saved Zenodo pre-training", json.loads((out / "pretrain.json").read_text()))
        return torch.load(path, map_location="cpu")
    z = load_zenodo(files)
    if z is None:
        print(f"rung E skipped: {zenodo_zip} not found in {data_dir}")
        return None
    names, ims, ages = z
    idx = np.arange(len(ims))
    if smoke:
        idx = np.random.default_rng(0).choice(idx, 40, replace=False)
    whole = np.floor(ages[idx]).astype(int)
    tr, ho = train_test_split(idx, test_size=0.15, random_state=0, stratify=None if smoke else whole)
    print(f"Zenodo: {len(ims)} images, ages {ages.min() - 0.5:.0f}-{ages.max() - 0.5:.0f}; "
          f"pre-training on {len(tr)}, checking on {len(ho)}")
    Rp = dict(R, epochs=1 if smoke else 20, freeze=1, warmup=1 if smoke else 2)
    unknown = np.full(len(ims), 0.5, np.float32)
    t0 = time.time()
    pred, _, hist, _, state = fit(Rp, [ims[i] for i in tr], unknown[tr], ages[tr], [ims[i] for i in ho],
                                  unknown[ho], ages[ho], seed=7, device=device, workers=workers,
                                  keep_state=True)
    mae, base = np.abs(pred - ages[ho]).mean(), np.abs(ages[tr].mean() - ages[ho]).mean()
    info = dict(n_train=int(len(tr)), n_check=int(len(ho)), check_mae=round(float(mae), 3),
                check_mean_baseline=round(float(base), 3), epochs=Rp["epochs"],
                minutes=round((time.time() - t0) / 60, 1))
    print(f"Zenodo check set: MAE {mae:.2f} y vs {base:.2f} y for always predicting the mean "
          f"({info['minutes']} min)")
    hist.to_csv(out / "pretrain_history.csv", index=False)
    (out / "pretrain.json").write_text(json.dumps(info, indent=2))
    torch.save(state, path)
    return state
