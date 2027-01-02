"""Tests for dental_age.labels: age parsing and the check that guards the label file.

The strings below are the awkward ones that actually appear in data/labels.csv. The
round-trip against the CA column is the assertion from section 3 of
notebooks/model1_v4_kaggle.ipynb, run here against the shipped CSV instead of a literal.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from dental_age import labels
from dental_age.labels import parse_age

MONTH = 1 / 12
DAY = 1 / 365.25


@pytest.mark.parametrize(
    "text, expected",
    [
        # Comma then a space. Most rows are written this way.
        ("15y, 1m", 15 + 1 * MONTH),
        ("6y, 10m", 6 + 10 * MONTH),
        ("13y, 6m", 13 + 6 * MONTH),
        # No space after the comma.
        ("7y,1m", 7 + 1 * MONTH),
        ("14y,10m", 14 + 10 * MONTH),
        ("12y,7m", 12 + 7 * MONTH),
        # Days, spelled out, for the two children measured within a month of a birthday.
        ("8y, 8 days", 8 + 8 * DAY),
        ("9y,20 days", 9 + 20 * DAY),
        # A note in brackets and no month given at all.
        ("13y (record)", 13.0),
    ],
)
def test_parse_age_handles_the_strings_in_the_label_file(text, expected):
    assert parse_age(text) == pytest.approx(expected)


def test_days_are_not_read_as_months():
    """8 days past a birthday is 0.022 y. Reading it as 8 months would put it 0.64 y out."""
    assert parse_age("8y, 8 days") == pytest.approx(8 + 8 * DAY)
    assert parse_age("8y, 8m") == pytest.approx(8 + 8 * MONTH)
    assert parse_age("8y, 8 days") < parse_age("8y, 1m")


def test_parse_age_ignores_case():
    assert parse_age("15Y, 1M") == pytest.approx(parse_age("15y, 1m"))


def test_every_row_in_the_label_file_parses_to_its_stated_age():
    table = pd.read_csv(labels.DEFAULT_LABELS_CSV)
    assert len(table) > 0
    parsed = table.age_text.map(parse_age).to_numpy(float)
    stated = table.CA.to_numpy(float)
    off = ~np.isclose(parsed, stated, atol=1e-5)
    assert not off.any(), table.loc[off, ["image", "age_text", "CA"]].to_string()


def _write_pair(tmp_path, rows):
    """Write a labels and crops CSV pair for `rows` and return both paths."""
    table = pd.DataFrame(rows)
    labels_csv, crops_csv = tmp_path / "labels.csv", tmp_path / "crops.csv"
    table.to_csv(labels_csv, index=False)
    pd.DataFrame({"image": table.image, "rot": 0, "x0": 0.1, "y0": 0.1, "x1": 0.9,
                  "y1": 0.9, "mid": 0.5, "occl": 0.5, "note": "ok"}).to_csv(crops_csv, index=False)
    return labels_csv, crops_csv


ROWS = [
    {"image": "IMG001.jpg", "sex": "F", "age_text": "8y, 6m", "CA": 8.5, "DA1": 8.4, "batch": "old"},
    {"image": "IMG002.jpg", "sex": "M", "age_text": "9y, 3m", "CA": 9.25, "DA1": None, "batch": "new"},
]


def test_load_accepts_a_pair_whose_ages_agree(tmp_path):
    loaded = labels.load(*_write_pair(tmp_path, ROWS))
    assert loaded.n == 2
    assert loaded.ages == pytest.approx([8.5, 9.25])
    assert loaded.sex.tolist() == [0.0, 1.0]
    assert loaded.has_da1.tolist() == [True, False]


def test_load_names_the_row_where_the_age_text_and_CA_disagree(tmp_path):
    rows = [ROWS[0], {**ROWS[1], "CA": 12.0}]
    with pytest.raises(ValueError) as caught:
        labels.load(*_write_pair(tmp_path, rows))
    message = str(caught.value)
    assert "IMG002.jpg" in message
    assert "9y, 3m" in message
    assert "12.0" in message
    assert "IMG001.jpg" not in message


def test_a_blank_age_string_is_caught_rather_than_passed_through_as_zero(tmp_path):
    assert parse_age("") == 0.0
    rows = [ROWS[0], {**ROWS[1], "age_text": ""}]
    with pytest.raises(ValueError, match="age_text and CA disagree"):
        labels.load(*_write_pair(tmp_path, rows))
