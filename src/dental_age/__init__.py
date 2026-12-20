"""Dental age estimation from panoramic radiographs.

The code here is being lifted out of notebooks/model1_v4_kaggle.ipynb one module
at a time; docs/roadmap.md tracks what has moved so far.
"""

__version__ = "0.1.0"

from dental_age.config import (
    DEFAULTS,
    MEAN,
    STD,
    Environment,
    Paths,
    RuntimeChoices,
    detect_environment,
    is_smoke,
    load_config,
    resolve_paths,
    runtime_choices,
)

__all__ = [
    "DEFAULTS",
    "MEAN",
    "STD",
    "Environment",
    "Paths",
    "RuntimeChoices",
    "detect_environment",
    "is_smoke",
    "load_config",
    "resolve_paths",
    "runtime_choices",
]
