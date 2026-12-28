"""Unit tests for src.data_loader (isolated software test fixtures only)."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from src.data_loader import load_recording_file, parse_timestamp_from_filename


def test_parse_valid_ims_timestamp():
    ts = parse_timestamp_from_filename("2004.02.12.10.32.39")
    assert ts == datetime(2004, 2, 12, 10, 32, 39)


def test_parse_invalid_timestamp_returns_none():
    assert parse_timestamp_from_filename("not_a_timestamp.txt") is None
    assert parse_timestamp_from_filename("") is None
    assert parse_timestamp_from_filename("2004.99.99.10.00.00") is None


def test_missing_file_raises_file_not_found(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        load_recording_file(tmp_path / "does_not_exist.txt")


def test_empty_file_raises_value_error(tmp_path: Path):
    empty = tmp_path / "empty.txt"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        load_recording_file(empty)


def test_corrupted_non_numeric_file_raises_value_error(tmp_path: Path):
    bad = tmp_path / "corrupt.txt"
    bad.write_text("0.1\t0.2\nBAD\tTOKEN\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Failed to parse"):
        load_recording_file(bad)


def test_valid_fixture_recording_loads_correctly(tmp_path: Path):
    # Software test fixture (never used for ML training)
    arr = np.array([[0.1, -0.2, 0.3, 0.0], [0.4, 0.5, -0.1, 0.2]])
    f = tmp_path / "2004.02.12.10.32.39"
    np.savetxt(f, arr, delimiter="\t", fmt="%.3f")
    loaded, meta = load_recording_file(f, expected_channels=4, expected_samples=2)
    assert loaded.shape == (2, 4)
    assert meta["is_valid"] is True
    assert meta["non_finite_count"] == 0
