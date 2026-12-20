"""Settings, environment detection and path resolution.

This is sections 0 to 2 of notebooks/model1_v4_kaggle.ipynb, which did all of it
inline at import time. Nothing here imports torch, so the module can be read and
tested on a machine with no GPU stack installed.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# ImageNet statistics, used by every transform.
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

DEFAULTS = dict(
    work_dir="/content/drive/MyDrive/BTP_model1_v4",  # results go to work_dir/runs
    data_dir=None,  # where to look for the two zips; None = work_dir
    images_zip="XRayImages.zip",  # the 36 radiographs
    zenodo_zip="dental_xray_dataset.zip.zip",  # public set for rung E; rung E is skipped if absent
    rungs=["A0", "A2", "C_convnext", "D", "E", "E_w"],  # run order
    ensembles={"ENS_ED": ["E", "D"], "ENS_EDC": ["E", "D", "C_convnext"]},  # averaged per seed, no training
    primary="E",  # chosen from the v3 run
    final_seeds=[42, 43, 44],  # final model on all 36 images: one network per seed, predictions averaged
    seeds=[42, 43, 44, 45, 46],
    folds=5,
    workers=2,
    smoke=False,  # True = quick code check with tiny untrained networks; its numbers mean nothing
)


@dataclass(frozen=True)
class Environment:
    """Which of the three places this is running in."""

    in_kaggle: bool
    in_colab: bool

    @property
    def name(self) -> str:
        return "Colab" if self.in_colab else "Kaggle" if self.in_kaggle else "this computer"


def detect_environment() -> Environment:
    in_kaggle = Path("/kaggle/working").is_dir()
    # Kaggle also ships the google.colab package, so Colab is recognised by its own marker file instead
    in_colab = not in_kaggle and Path("/var/colab/hostname").exists()
    return Environment(in_kaggle=in_kaggle, in_colab=in_colab)


def load_config(env: Environment | None = None, **overrides) -> dict:
    """The settings dict, with Kaggle's paths and the M1_* environment variables applied."""
    env = env or detect_environment()
    config = {**DEFAULTS, **overrides}
    if env.in_kaggle:
        # Kaggle saves /kaggle/working as the notebook's output; attached datasets sit under /kaggle/input
        config.update(work_dir="/kaggle/working", data_dir="/kaggle/input")
    config["work_dir"] = os.environ.get("M1_WORK_DIR", config["work_dir"])
    config["data_dir"] = os.environ.get("M1_DATA_DIR", config["data_dir"])
    return config


def is_smoke(config: dict) -> bool:
    """Smoke mode runs tiny untrained networks to exercise the code. Its numbers mean nothing."""
    return bool(config["smoke"]) or os.environ.get("M1_SMOKE") == "1"


@dataclass(frozen=True)
class Paths:
    work: Path
    data: Path
    runs: Path
    cache: Path


def resolve_paths(config: dict, env: Environment | None = None, smoke: bool | None = None,
                  create: bool = True) -> Paths:
    env = env or detect_environment()
    smoke = is_smoke(config) if smoke is None else smoke
    work = Path(config["work_dir"])
    data = Path(config["data_dir"] or config["work_dir"])
    runs = work / ("runs_smoke" if smoke else "runs")
    cache = (Path("/content/m1v3_cache") if env.in_colab
             else Path("/tmp/m1v3_cache") if env.in_kaggle
             else work / "cache")
    if create:
        work.mkdir(parents=True, exist_ok=True)
        runs.mkdir(exist_ok=True)
        cache.mkdir(parents=True, exist_ok=True)
    return Paths(work=work, data=data, runs=runs, cache=cache)


@dataclass(frozen=True)
class RuntimeChoices:
    """The handful of settings that smoke mode and the absence of a GPU change."""

    seeds: list[int]
    folds: int
    workers: int
    cnn: str
    vit: str
    pretrained: bool


def runtime_choices(config: dict, smoke: bool | None = None, cuda: bool = True) -> RuntimeChoices:
    """`cuda` is passed in rather than detected, so this module stays free of torch."""
    smoke = is_smoke(config) if smoke is None else smoke
    return RuntimeChoices(
        seeds=[config["seeds"][0]] if smoke else list(config["seeds"]),
        folds=2 if smoke else config["folds"],
        workers=0 if (smoke or not cuda) else config["workers"],
        cnn="convnext_atto" if smoke else "convnext_tiny.fb_in22k_ft_in1k",
        vit="vit_tiny_patch16_224" if smoke else "vit_base_patch14_dinov2.lvd142m",
        pretrained=not smoke,
    )
