"""The network, the label-distribution loss, the EMA tracker and the two weighting helpers.

This is part of section 9 of notebooks/model1_v4_kaggle.ipynb. None of it read a notebook global:
the bins tensor, the backbone name and the pretrained flag already arrived as arguments, so this
step is a straight move. The caller still has to build the bins tensor on the right device, because
LDLLoss registers it as a buffer and moves with the module from then on.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable

import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F


class LDLLoss(nn.Module):
    """KL to the soft age distribution plus lam times the L1 error of the distribution's mean.

    `bins` is the age grid as a tensor; `target_dist` is one soft label row per image, as
    dental_age.datasets.soft_labels builds them. `weight` is the per-image age weight, or None.
    """

    def __init__(self, bins: torch.Tensor, lam: float = 0.3):
        super().__init__()
        self.register_buffer("bins", bins)
        self.lam = lam

    def forward(self, logits, target_dist, target_age, weight=None):
        logp = F.log_softmax(logits.float(), dim=-1)
        kl = F.kl_div(logp, target_dist, reduction="none").sum(-1)
        l1 = ((logp.exp() * self.bins).sum(-1) - target_age).abs()
        per = kl + self.lam * l1
        return per.mean() if weight is None else (per * weight).mean()


def age_weighter(train_ages, bw: float = 1.5, clip: tuple[float, float] = (0.5, 3.0)) -> Callable:
    """Weight for a target age: inverse of how common nearby ages are in the training fold (Gaussian kernel,
    bandwidth bw years), scaled to mean 1 over the training fold and clipped, so rare (mostly older) ages count more."""
    t = np.asarray(train_ages, np.float64)
    dens = lambda a: np.exp(-0.5 * ((np.asarray(a, np.float64)[:, None] - t[None, :]) / bw) ** 2).sum(1)
    norm = (1.0 / dens(t)).mean()
    return lambda a: np.clip(1.0 / dens(a) / norm, *clip).astype(np.float32)


class EMA:
    """A copy of the model whose floating-point weights follow it as a moving average.

    The decay warms up as (1 + step) / (10 + step) until it reaches `decay`, so the first few
    steps are not dominated by the random initial weights. Buffers that are not floating point,
    such as the counters in batch norm, are copied straight across. Training predicts from
    self.module, never from the live model.
    """

    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay, self.step = decay, 0
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.step += 1
        d = min(self.decay, (1.0 + self.step) / (10.0 + self.step))
        for e, m in zip(self.module.state_dict().values(), model.state_dict().values()):
            if e.dtype.is_floating_point:
                e.mul_(d).add_(m.detach(), alpha=1.0 - d)
            else:
                e.copy_(m)


def cosine_warmup(step: int, total: int, warmup: int) -> float:
    """Learning-rate multiplier: linear for the first `warmup` steps, then cosine down to 0 at `total`."""
    if step < warmup:
        return (step + 1) / max(1, warmup)
    return 0.5 * (1.0 + math.cos(math.pi * min(1.0, (step - warmup) / max(1, total - warmup))))


class AgeNet(nn.Module):
    """A timm backbone, a two-layer branch for sex, and a linear head over the age bins.

    With halves=True the input is 2 x C x H x W per image and the two pooled vectors are averaged,
    which is how rung D reads the left and right lower jaw. forward(keep_map=True) also returns the
    backbone feature map, which Grad-CAM needs. drop_path is passed only to backbones that accept
    drop_path_rate; the rest are built without stochastic depth.
    """

    def __init__(self, backbone: str, n_bins: int, pretrained: bool, halves: bool = False,
                 cov_dim: int = 32, drop: float = 0.3, drop_path: float = 0.1):
        super().__init__()
        kw = dict(pretrained=pretrained, num_classes=0, drop_rate=drop)
        try:
            self.backbone = timm.create_model(backbone, drop_path_rate=drop_path, **kw)
        except TypeError:
            self.backbone = timm.create_model(backbone, **kw)
        f = self.backbone.num_features
        self.cov = nn.Sequential(nn.Linear(1, cov_dim), nn.ReLU(inplace=True),
                                 nn.Linear(cov_dim, cov_dim), nn.ReLU(inplace=True))
        self.head = nn.Sequential(nn.LayerNorm(f + cov_dim), nn.Dropout(drop), nn.Linear(f + cov_dim, n_bins))
        self.halves = halves

    def forward(self, x, sex, keep_map: bool = False):
        b = x.shape[0]
        if self.halves:
            x = x.flatten(0, 1)
        fmap = self.backbone.forward_features(x)
        pooled = self.backbone.forward_head(fmap, pre_logits=True)
        if self.halves:
            pooled = pooled.view(b, 2, -1).mean(1)
        logits = self.head(torch.cat([pooled, self.cov(sex)], -1))
        return (logits, fmap) if keep_map else logits
