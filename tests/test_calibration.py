from __future__ import annotations

import math
import pytest

from src.evaluation.metrics import (
    multiclass_calibration_metrics,
    reliability_bins,
    validate_prob_vector,
)


def test_validate_prob_vector_accepts_valid() -> None:
    vec = validate_prob_vector([0.2, 0.3, 0.5], expected_len=3)
    assert math.isclose(sum(vec), 1.0)


def test_validate_prob_vector_rejects_invalid() -> None:
    with pytest.raises(ValueError):
        validate_prob_vector([])
    with pytest.raises(ValueError):
        validate_prob_vector([0.5, 0.5], expected_len=3)
    with pytest.raises(ValueError):
        validate_prob_vector([-0.1, 0.6, 0.5])
    with pytest.raises(ValueError):
        validate_prob_vector([float("nan"), 0.5, 0.5])
    with pytest.raises(ValueError):
        validate_prob_vector([0.2, 0.2, 0.2])


def test_calibration_rejects_mismatched_lengths() -> None:
    probs = [[0.7, 0.3], [0.4, 0.6]]
    ys = [0]
    with pytest.raises(ValueError):
        reliability_bins(probs, ys)
    with pytest.raises(ValueError):
        multiclass_calibration_metrics(probs, ys)