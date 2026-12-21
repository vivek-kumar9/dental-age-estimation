"""The four versions of every radiograph that the rungs train on, and the steps that build them.

This is section 5 of notebooks/model1_v4_kaggle.ipynb, where a module-level loop over the
IMAGES, FILES and CROPS globals built them at import time.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

# raw for A0, clean_gray for B, clean_clahe for A1, A2, C and E, halves for D.
VARIANTS = ("raw", "clean_gray", "clean_clahe", "halves")


def open_photo(path: str | Path, exif: bool = True) -> Image.Image:
    im = Image.open(path)
    if exif:
        im = ImageOps.exif_transpose(im)
    return im.convert("RGB")


def shrink(im: Image.Image, long_side: int = 1400) -> Image.Image:
    s = long_side / max(im.size)
    if s >= 1:
        return im
    return im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.LANCZOS)


def clahe_gray(im: Image.Image) -> Image.Image:
    return Image.fromarray(cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(np.asarray(im)))


def clahe_rgb(im: Image.Image) -> Image.Image:
    """As Model_1_new: CLAHE on the lightness channel of the colour photo."""
    lab = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lab[..., 0])
    return Image.fromarray(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB))


def clean_crop(path: str | Path, c: pd.Series) -> Image.Image:
    im = open_photo(path, exif=True)
    if c.rot:
        im = im.rotate(float(c.rot), resample=Image.BICUBIC, expand=True)
    W, H = im.size
    box = (round(c.x0 * W), round(c.y0 * H), round(c.x1 * W), round(c.y1 * H))
    return shrink(im.crop(box).convert("L"))


def jaw_halves(im: Image.Image, c: pd.Series, pad: float = 0.04) -> tuple[Image.Image, Image.Image]:
    """Lower jaw, split at the midline. The image-left half (patient's right) is mirrored so both
    halves have the midline on the left and the ramus on the right."""
    W, H = im.size
    y0, mx = int(max(0.0, c.occl - pad) * H), int(c.mid * W)
    left = im.crop((0, y0, mx, H)).transpose(Image.FLIP_LEFT_RIGHT)
    right = im.crop((mx, y0, W, H))
    return left, right


def build_variants(images: Sequence[str], files: Mapping[str, Path],
                   crops: pd.DataFrame) -> dict[str, list]:
    """All four variants of every image, each list in the row order of `images`.

    `files` maps a lowercased file name to its path, the way the unpack step returns it, and
    `crops` is the crop table indexed by image name. The notebook read both from globals.
    """
    ims: dict[str, list] = {name: [] for name in VARIANTS}
    for name in images:
        p, c = files[name.lower()], crops.loc[name]
        ims["raw"].append(clahe_rgb(shrink(open_photo(p, exif=False))))
        g = clean_crop(p, c)
        ims["clean_gray"].append(g.convert("RGB"))
        gc = clahe_gray(g)
        ims["clean_clahe"].append(gc.convert("RGB"))
        left, right = jaw_halves(gc, c)
        ims["halves"].append((left.convert("RGB"), right.convert("RGB")))
    return ims


def crop_sizes(ims: Mapping[str, list]) -> list[tuple[int, int]]:
    """Distinct sizes of the cropped radiographs, which the notebook printed after the loop."""
    return sorted({im.size for im in ims["clean_clahe"]})
