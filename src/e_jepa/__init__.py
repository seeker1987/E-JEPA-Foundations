"""Minimal foundations for the E-JEPA embodied-learning research prototype."""

from .prediction import LinearFreeSpaceModel
from .rsm import ContactResidualDetector, ResistanceSignature
from .simulation import RSMEnvironment
from .free_space import FreeSpaceEnvironment
from .m1 import TransitionDataset, collect_free_space_transitions, fit_and_evaluate
from .logging import EpisodeRecorder

__all__ = [
    "LinearFreeSpaceModel",
    "ContactResidualDetector",
    "ResistanceSignature",
    "RSMEnvironment",
    "FreeSpaceEnvironment",
    "TransitionDataset",
    "collect_free_space_transitions",
    "fit_and_evaluate",
    "EpisodeRecorder",
]
