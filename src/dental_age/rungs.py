"""What each rung of the ladder trains, read from the config files next to this module.

This is section 10 of notebooks/model1_v4_kaggle.ipynb, where RUNG_DEFS was a dict literal built
out of two shared dicts, BASE and V3. Those literals are now configs/*.yaml, one file per rung
plus configs/base.yaml holding the two presets, so a new experiment is a new file. The cell read
AGES, CNN, VIT, PRETRAINED, SMOKE and CONFIG from globals; they arrive here as arguments, the
first four through config.runtime_choices.

A config file cannot hold a timm model name that depends on smoke mode, an array of bin edges or
the run's seed list, so three stand-ins are spelled out in the YAML and resolved on load:
`backbone: cnn` or `vit` for the two models runtime_choices picks, `pretrained: auto` for the
flag it sets, `bins: {range: ...}` or `{auto: ...}` for the two ways section 10 built bins, and
`seeds: first` for the single seed the SHUFFLE control runs.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from dental_age.config import RuntimeChoices

CONFIG_DIR = Path(__file__).parent / "configs"
PRESETS_FILE = "base.yaml"

# Smoke mode shrinks every rung to two epochs; these are the sizes the cell listed by name.
SMOKE_SIZES = {"C_dinov2": (32, 64), "B": (64, 64), "D": (48, 96)}
SMOKE_SIZE = (64, 144)


def bins_range(lo, hi, step):
    return np.arange(lo, hi + step / 2, step, dtype=np.float32)


def auto_bins(step, sigma, ages):  # Model_1_new's rule: data range plus two sigma either side
    return bins_range(math.floor(np.min(ages) - 2 * sigma), math.ceil(np.max(ages) + 2 * sigma), step)


def resolve_bins(spec, ages=None) -> np.ndarray:
    """Bin edges from a config file's `bins` block, either an explicit range or the auto rule."""
    if isinstance(spec, Mapping) and set(spec) == {"range"}:
        return bins_range(**spec["range"])
    if isinstance(spec, Mapping) and set(spec) == {"auto"}:
        if ages is None:
            raise ValueError("bins: {auto: ...} needs the ages, because the rule is the data range "
                             "plus two sigma either side")
        return auto_bins(ages=ages, **spec["auto"])
    raise ValueError(f"a bins block is either {{range: {{lo, hi, step}}}} or {{auto: {{step, sigma}}}}, "
                     f"not {spec!r}")


def read_definitions(config_dir: str | Path | None = None) -> dict[str, dict]:
    """Every rung in the config directory, presets merged in, stand-ins still unresolved.

    Rungs come back in filename order, which for the ten the notebook defined is the order it
    listed them in. A file's own keys win over the presets it extends, as the later arguments to
    dict() did in the cell.
    """
    directory = Path(config_dir or CONFIG_DIR)
    presets_path = directory / PRESETS_FILE
    if not presets_path.exists():
        raise FileNotFoundError(f"{presets_path} is missing; it holds the presets the rung files extend")
    presets = yaml.safe_load(presets_path.read_text()) or {}
    rungs = {}
    for path in sorted(directory.glob("*.yaml")):
        if path.name == PRESETS_FILE:
            continue
        spec = yaml.safe_load(path.read_text()) or {}
        extends = spec.pop("extends", [])
        unknown = [name for name in extends if name not in presets]
        if unknown:
            raise ValueError(f"{path.name} extends {unknown}, which {PRESETS_FILE} does not define "
                             f"(it has {sorted(presets)})")
        merged = {}
        for name in extends:
            merged.update(presets[name])
        merged.update(spec)
        rungs[path.stem] = merged
    return rungs


def resolve_rung(rung: Mapping, choices: RuntimeChoices, ages=None) -> dict:
    """One rung with its stand-ins filled in: the timm name, the pretrained flag, bins and seeds."""
    r = dict(rung)
    if "backbone" in r:
        r["backbone"] = {"cnn": choices.cnn, "vit": choices.vit}.get(r["backbone"], r["backbone"])
    if r.get("pretrained") == "auto":
        r["pretrained"] = choices.pretrained
    if "bins" in r:
        r["bins"] = resolve_bins(r["bins"], ages)
    if r.get("seeds") == "first":
        r["seeds"] = [choices.seeds[0]]
    if "size" in r:
        r["size"] = tuple(r["size"])  # timm wants img_size as a tuple, and the cell wrote tuples
    return r


def ensemble_rungs(ensembles: Mapping[str, Sequence[str]]) -> dict[str, dict]:
    """The averaging rungs, which are made from the run settings rather than from a config file."""
    return {k: dict(kind="ensemble", members=list(members),
                    desc="average of " + " + ".join(members) + " (per seed)")
            for k, members in ensembles.items()}


def apply_smoke(rung_defs: Mapping[str, dict]) -> dict[str, dict]:
    """Tiny sizes and 2 epochs, only to exercise the code."""
    out = {k: dict(R) for k, R in rung_defs.items()}
    for k, R in out.items():
        if R.get("kind") == "ensemble":
            continue
        R.update(epochs=2, freeze=1, warmup=1)
        R["size"] = SMOKE_SIZES.get(k, SMOKE_SIZE)
    return out


def load_rungs(choices: RuntimeChoices, ages=None, ensembles: Mapping[str, Sequence[str]] | None = None,
               smoke: bool = False, config_dir: str | Path | None = None) -> dict[str, dict]:
    """RUNG_DEFS: every rung, resolved, with the ensembles appended and smoke mode applied."""
    rungs = {name: resolve_rung(R, choices, ages) for name, R in read_definitions(config_dir).items()}
    rungs.update(ensemble_rungs(ensembles or {}))
    return apply_smoke(rungs) if smoke else rungs


def expand(rungs):
    out = []
    for r in rungs:
        out += ["C_convnext", "C_dinov2"] if r == "C" else [r]
    return out


def describe(rung_defs: Mapping[str, dict]) -> pd.DataFrame:
    """The rung-and-what table the cell printed once the definitions were built."""
    return pd.DataFrame([(k, v["desc"]) for k, v in rung_defs.items()], columns=["rung", "what"])
