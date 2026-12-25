"""Soft age labels, the three augmentation profiles, and the two Dataset classes the rungs train on.

This is part of section 9 of notebooks/model1_v4_kaggle.ipynb, where build_tf read the MEAN and
STD globals; it now imports them from dental_age.config.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision.transforms import v2 as T

from dental_age.config import MEAN, STD

# m1 for A0, A1 and B, v3 for A2, E, E_w and SHUFFLE, halves for D. The ridge rungs carry no aug
# setting; they build the eval transform only, which returns before the profile is read.
AUG_PROFILES = ("m1", "v3", "halves")


def soft_labels(ages, bins, sigma) -> np.ndarray:
    """One Gaussian over the age bins per image, centred on its age and summing to one."""
    d = np.exp(-0.5 * ((bins[None, :] - np.asarray(ages, np.float32)[:, None]) / sigma) ** 2)
    return (d / d.sum(axis=1, keepdims=True)).astype(np.float32)


def build_tf(size: tuple[int, int], train: bool, profile: str) -> T.Compose:
    """The transform for one rung: resize and normalise, plus augmentation when `train` is set."""
    h, w = size
    tail = [T.ToImage(), T.ToDtype(torch.float32, scale=True), T.Normalize(MEAN, STD)]
    if not train:
        return T.Compose([T.Resize((h, w))] + tail)
    if profile == "m1":  # Model_1_new and the original Model 1, unchanged
        return T.Compose([T.Resize((int(round(h * 1.15)), int(round(w * 1.15)))), T.RandomCrop((h, w)),
                          T.RandomHorizontalFlip(0.5),
                          T.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.9, 1.1)),
                          T.ColorJitter(brightness=0.25, contrast=0.25)] + tail
                         + [T.RandomErasing(p=0.25, scale=(0.02, 0.12), value="random")])
    # v3: smaller crops and shifts so teeth at the edges of a tight crop stay in view, no erasing
    flip = [T.RandomHorizontalFlip(0.5)] if profile == "v3" else []  # no flip for mirrored halves
    return T.Compose([T.Resize((int(round(h * 1.06)), int(round(w * 1.06)))), T.RandomCrop((h, w))] + flip
                     + [T.RandomAffine(degrees=5, translate=(0.03, 0.03), scale=(0.95, 1.05)),
                        T.ColorJitter(brightness=0.2, contrast=0.2)] + tail)


class WholeDS(Dataset):
    """One whole radiograph per item, as (image, sex, age distribution, age).

    `ims` is one variant out of build_variants, in the row order of the labels, and `sex` and
    `ages` are that same order. The notebook indexed the IMS and SEX globals to get them.
    """

    def __init__(self, ims: Sequence, sex, ages, bins, sigma, size: tuple[int, int], train: bool,
                 profile: str):
        self.ims, self.sex, self.ages = ims, np.asarray(sex, np.float32), np.asarray(ages, np.float32)
        self.dist = soft_labels(self.ages, bins, sigma)
        self.tf = build_tf(size, train, profile)

    def __len__(self) -> int:
        return len(self.ims)

    def x(self, i: int) -> torch.Tensor:
        return self.tf(self.ims[i])

    def __getitem__(self, i: int):
        return (self.x(i), torch.tensor([self.sex[i]]), torch.from_numpy(self.dist[i]),
                torch.tensor(self.ages[i]))


class HalvesDS(WholeDS):
    """Rung D's dataset: both lower-jaw halves of an image stacked, so each item is 2 x C x H x W.

    Each entry of `ims` is the (left, right) pair that jaw_halves returns, with the image-left
    half already mirrored, and both halves go through the same transform.
    """

    def x(self, i: int) -> torch.Tensor:
        left, right = self.ims[i]
        return torch.stack([self.tf(left), self.tf(right)])
