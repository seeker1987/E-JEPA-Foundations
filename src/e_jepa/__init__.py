"""Minimal foundations for the E-JEPA embodied-learning research prototype.

Public research symbols are loaded on demand so lightweight tools such as the
manifest validator do not import the simulation and learning dependencies.
"""
from __future__ import annotations

from importlib import import_module


_EXPORT_MODULES = {
    "LinearFreeSpaceModel": "prediction",
    "ContactResidualDetector": "rsm",
    "ResistanceSignature": "rsm",
    "RSMEnvironment": "simulation",
    "FreeSpaceEnvironment": "free_space",
    "TransitionDataset": "m1",
    "collect_free_space_transitions": "m1",
    "fit_and_evaluate": "m1",
    "EpisodeRecorder": "logging",
    "ProbeTrace": "m2",
    "CrossProbePairs": "m2",
    "build_cross_probe_pairs": "m2",
    "ResistanceEncoder": "m2",
    "evaluate_cross_probe": "m2",
    "evaluate_reidentification": "m2",
    "evaluate_property_sensitivity": "m2",
    "evaluate_nuisance_invariance": "m2",
    "evaluate_contact_detection": "m2",
    "estimate_floor_shear_threshold": "m2_data",
    "derive_sensor_contact_candidates": "m2_data",
    "evaluate_contact_candidates": "m2_data",
    "extract_contact_probes": "m2_data",
    "save_probe_traces": "m2_data",
    "load_probe_traces": "m2_data",
    "InteroceptiveState": "m3",
    "ViabilityConfig": "m3",
    "update_interoception": "m3",
    "viability_score": "m3",
    "viability_valence": "m3",
    "combine_intrinsic_reward": "m3",
}

__all__ = list(_EXPORT_MODULES)


def __getattr__(name: str):
    module_name = _EXPORT_MODULES.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f".{module_name}", __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted((*globals(), *_EXPORT_MODULES))
