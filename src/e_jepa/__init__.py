"""Minimal foundations for the E-JEPA embodied-learning research prototype."""

from .prediction import LinearFreeSpaceModel
from .rsm import ContactResidualDetector, ResistanceSignature
from .simulation import RSMEnvironment
from .free_space import FreeSpaceEnvironment
from .m1 import TransitionDataset, collect_free_space_transitions, fit_and_evaluate
from .logging import EpisodeRecorder
from .m2 import (
    ProbeTrace, CrossProbePairs, build_cross_probe_pairs,
    ResistanceEncoder, evaluate_cross_probe, evaluate_reidentification,
    evaluate_property_sensitivity, evaluate_nuisance_invariance,
    evaluate_contact_detection,
)
from .m2_data import (
    estimate_floor_shear_threshold, derive_sensor_contact_candidates,
    evaluate_contact_candidates, extract_contact_probes, save_probe_traces,
    load_probe_traces,
)
from .m3 import (
    InteroceptiveState, ViabilityConfig, update_interoception,
    viability_score, viability_valence, combine_intrinsic_reward,
)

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
    "ProbeTrace",
    "CrossProbePairs",
    "build_cross_probe_pairs",
    "ResistanceEncoder",
    "evaluate_cross_probe",
    "evaluate_reidentification",
    "evaluate_property_sensitivity",
    "evaluate_nuisance_invariance",
    "evaluate_contact_detection",
    "estimate_floor_shear_threshold",
    "derive_sensor_contact_candidates",
    "evaluate_contact_candidates",
    "extract_contact_probes",
    "save_probe_traces",
    "load_probe_traces",
    "InteroceptiveState",
    "ViabilityConfig",
    "update_interoception",
    "viability_score",
    "viability_valence",
    "combine_intrinsic_reward",
]
