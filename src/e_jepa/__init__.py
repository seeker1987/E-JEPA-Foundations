"""Minimal foundations for the E-JEPA embodied-learning research prototype."""

from .prediction import LinearFreeSpaceModel
from .rsm import ContactResidualDetector, ResistanceSignature

__all__ = [
    "LinearFreeSpaceModel",
    "ContactResidualDetector",
    "ResistanceSignature",
]
