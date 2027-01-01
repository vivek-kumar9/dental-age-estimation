#!/usr/bin/env python3
"""Predict the age of one panoramic radiograph with the saved final model.

Takes the image, the sex on the referral and the crop box around the teeth and jaws: the same four
fractions that go in data/crops.csv, with no film border, text or second radiograph inside them.

    python scripts/predict_one.py IMG042.jpg --sex M --box 0.20 0.30 0.80 0.78

The weights are not in this repository. Section 13b of notebooks/model1_v4_kaggle.ipynb trains them
into work_dir/final_model; docs/data-policy.md says why they stay out.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))  # so a clone runs without installing

from dental_age.config import load_config, resolve_paths  # noqa: E402
from dental_age.predict import MODEL_INFO_JSON, load_final, predict_new  # noqa: E402

FINAL_DIRNAME = "final_model"


def default_final_dir() -> Path:
    """work_dir/final_model, where the notebook's FINAL pointed. M1_WORK_DIR moves it."""
    return resolve_paths(load_config(), create=False).work / FINAL_DIRNAME


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("image", type=Path, help="the radiograph to read")
    p.add_argument("--sex", required=True, type=str.upper, choices=("M", "F"),
                   help="sex of the child; the model takes it as an input")
    p.add_argument("--box", required=True, nargs=4, type=float,
                   metavar=("X0", "Y0", "X1", "Y1"),
                   help="crop around the teeth and jaws, as fractions of the photo")
    p.add_argument("--rot", type=float, default=0.0,
                   help="degrees to rotate the photo before cropping (default 0)")
    p.add_argument("--final-dir", type=Path, default=None,
                   help=f"directory holding {MODEL_INFO_JSON} and the per-seed weights "
                        f"(default: work_dir/{FINAL_DIRNAME})")
    p.add_argument("--device", default=None, help="torch device (default: cuda if there is one)")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    final_dir = args.final_dir or default_final_dir()
    if not (final_dir / MODEL_INFO_JSON).exists():
        raise SystemExit(f"no final model in {final_dir}: section 13b of the notebook trains it, and "
                         f"the weights are not distributed (docs/data-policy.md)")
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    info, nets = load_final(final_dir, device)
    age, (lo, hi) = predict_new(args.image, args.sex, args.box, device, rot=args.rot,
                                final=(info, nets))
    cv = info.get("cross_validated_MAE")
    mae = "unknown" if cv is None else f"{cv} y"
    print(f"{args.image.name}: {age:.2f} years (90% interval {lo:.1f} to {hi:.1f})")
    print(f"setup {info['setup']} trained on {info['trained_on']}, {len(info['seeds'])} seeds averaged; "
          f"cross-validated MAE {mae}")


if __name__ == "__main__":
    main()
