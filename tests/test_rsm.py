import numpy as np
import pytest

from e_jepa.rsm import ContactResidualDetector, ResistanceSignature


def test_residual_detector_distinguishes_small_and_large_residuals():
    detector = ContactResidualDetector(threshold=0.5)

    free = detector.detect([1.0, 2.0], [1.1, 2.1])
    contact = detector.detect([1.0, 2.0], [2.0, 3.0])

    assert not free.detected
    assert contact.detected
    assert contact.score > free.score


def test_resistance_signature_is_finite_and_repeatable():
    force = np.array([[0.0], [1.0], [2.0], [3.0]])
    displacement = np.array([[0.0], [0.1], [0.2], [0.3]])

    first = ResistanceSignature.from_trace(force, displacement)
    second = ResistanceSignature.from_trace(force, displacement)

    assert np.isfinite(first.as_array()).all()
    np.testing.assert_allclose(first.as_array(), second.as_array())
    assert first.peak_force == pytest.approx(3.0)
    assert first.total_displacement == pytest.approx(0.3)


def test_signature_rejects_mismatched_traces():
    with pytest.raises(ValueError):
        ResistanceSignature.from_trace([[0.0], [1.0]], [[0.0, 0.0], [1.0, 1.0]])
