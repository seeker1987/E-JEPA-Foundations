"""Minimal foundations for the E-JEPA embodied-learning research prototype."""

from .prediction import LinearFreeSpaceModel
from .rsm import ContactResidualDetector, ResistanceSignature
from .simulation import RSMEnvironment
from .logging import EpisodeRecorder

__all__ = [
    "LinearFreeSpaceModel",
    "ContactResidualDetector",
    "ResistanceSignature",
    "RSMEnvironment",
    "EpisodeRecorder",
]
