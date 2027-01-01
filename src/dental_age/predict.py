"""Predicting the age of one new radiograph from the saved final model.

This is section 13b of notebooks/model1_v4_kaggle.ipynb. load_final and predict_new come from
cell 27. train_final stays in the notebook: training the final model needs the 36 radiographs and
the Zenodo set, and this module only reads what it wrote. The cell reached FINAL and DEV through
globals and called AgeNet, clahe_gray, clean_crop, WholeDS and predict as names in the same
namespace; the weights directory and the device are arguments here and the rest are imports.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader

from dental_age.datasets import WholeDS
from dental_age.model import AgeNet
from dental_age.preprocess import clahe_gray, clean_crop
from dental_age.train import predict

# Written by train_final next to the per-seed weights, and the only thing that says which backbone,
# bins and input size the weights were fitted with.
MODEL_INFO_JSON = "model_info.json"


def load_final(final_dir: str | Path, device: torch.device) -> tuple[dict, list[AgeNet]]:
    """The final model: what train_final recorded, and one network per seed in eval mode on `device`.

    `final_dir` is the final_model directory the cell held in FINAL. The weights are saved in half
    precision to keep them near 55 MB per seed, so they are cast back to float on the way in.
    """
    final_dir = Path(final_dir)
    info = json.loads((final_dir / MODEL_INFO_JSON).read_text())
    nets = []
    for s in info["seeds"]:
        net = AgeNet(info["backbone"], len(info["bins"]), pretrained=False)
        st = torch.load(final_dir / f"weights_seed_{s}.pt", map_location="cpu")
        net.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in st.items()})
        nets.append(net.to(device).eval())
    return info, nets


def predict_new(path: str | Path, sex, box: Sequence[float], device: torch.device, rot: float = 0.0,
                final: tuple[dict, list] | None = None,
                final_dir: str | Path | None = None) -> tuple[float, tuple[float, float]]:
    """Age of one new radiograph. box = (x0, y0, x1, y1): crop around the teeth and jaws as fractions of the
    photo, like CROPS_CSV (no film border, text or second radiograph). sex: "M" or "F".
    Returns the predicted age and a 90% interval from the model's own age distribution.

    Pass `final` to reuse a model load_final already returned, or `final_dir` to load it here.
    The networks are averaged over seeds, as in the cross-validated run.
    """
    info, nets = final or load_final(final_dir, device)
    c = SimpleNamespace(rot=rot, x0=box[0], y0=box[1], x1=box[2], y1=box[3])
    im = clahe_gray(clean_crop(Path(path), c)).convert("RGB")
    bins = np.array(info["bins"], np.float32)
    ds = WholeDS([im], [1.0 if str(sex).upper().startswith("M") else 0.0], [0.0], bins, 1.0,
                 tuple(info["size"]), False, "v3")
    ld = DataLoader(ds, batch_size=1)
    P = np.mean([predict(net, ld, torch.tensor(bins, device=device), True, device)[1][0] for net in nets],
                axis=0)
    cdf = np.cumsum(P) / P.sum()
    return float((P * bins).sum()), (float(bins[np.searchsorted(cdf, 0.05)]), float(bins[np.searchsorted(cdf, 0.95)]))
