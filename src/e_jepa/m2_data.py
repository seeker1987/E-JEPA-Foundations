"""Sensor-stream extraction for M2 contact probe windows.

A contact mask must be derived from policy-visible sensor signals. It is kept
separate from hidden object identity and simulator physical parameters.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np

from .m2 import ProbeTrace


def estimate_floor_shear_threshold(
    floor_only_pad_deflection: np.ndarray,
    *,
    quantile: float = 0.995,
    safety_factor: float = 1.25,
) -> float:
    """Calibrate a lateral-deflection threshold from floor-only episodes.

    This is a calibration heuristic for candidate *lateral* object contacts.
    It does not guarantee floor rejection and cannot detect purely normal
    contacts. Validate it against evaluation-only simulator contact labels.
    """
    values = np.asarray(floor_only_pad_deflection, dtype=np.float64)
    if values.ndim != 3 or values.shape[0] < 2 or values.shape[2] != 3:
        raise ValueError("floor_only_pad_deflection must have shape (N, pads, 3), N >= 2")
    if not np.isfinite(values).all():
        raise ValueError("floor-only deflections must be finite")
    if not 0.0 < quantile < 1.0:
        raise ValueError("quantile must be between 0 and 1")
    if not np.isfinite(safety_factor) or safety_factor < 1.0:
        raise ValueError("safety_factor must be finite and >= 1")
    shear = np.linalg.norm(values[..., :2], axis=-1)
    return float(np.quantile(shear, quantile) * safety_factor)


def derive_sensor_contact_candidates(
    touch_force: np.ndarray,
    pad_deflection: np.ndarray,
    *,
    shear_threshold: float,
    min_touch_force: float = 0.1,
) -> np.ndarray:
    """Candidate mask for lateral contacts using only policy-visible sensors.

    A pad is marked when it carries normal load and lateral carriage travel
    exceeds a threshold calibrated on floor-only data. This is a heuristic,
    not a validated general object-contact detector.
    """
    touch = np.asarray(touch_force, dtype=np.float64)
    deflection = np.asarray(pad_deflection, dtype=np.float64)
    if touch.ndim != 2:
        raise ValueError("touch_force must have shape (steps, pads)")
    if deflection.shape != (*touch.shape, 3):
        raise ValueError("pad_deflection must have shape (steps, pads, 3)")
    if not np.isfinite(touch).all() or not np.isfinite(deflection).all():
        raise ValueError("sensor arrays must be finite")
    if (not np.isfinite(shear_threshold) or shear_threshold < 0.0
            or not np.isfinite(min_touch_force) or min_touch_force < 0.0):
        raise ValueError("thresholds must be finite and non-negative")
    lateral_travel = np.linalg.norm(deflection[..., :2], axis=-1)
    return (touch >= min_touch_force) & (lateral_travel > shear_threshold)


def evaluate_contact_candidates(
    candidates: np.ndarray,
    evaluation_object_contact_labels: np.ndarray,
) -> dict[str, float | int]:
    """Evaluate sensor-derived candidates against hidden simulator labels.

    The evaluation labels are a separate diagnostic input and must never be
    passed to training-data extraction or the learner.
    """
    predicted = np.asarray(candidates, dtype=bool)
    target = np.asarray(evaluation_object_contact_labels, dtype=bool)
    if predicted.shape != target.shape or predicted.ndim != 2:
        raise ValueError("candidate and evaluation masks must share shape (steps, pads)")
    tp = int(np.sum(predicted & target))
    fp = int(np.sum(predicted & ~target))
    fn = int(np.sum(~predicted & target))
    tn = int(np.sum(~predicted & ~target))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    false_positive_rate = fp / (fp + tn) if fp + tn else 0.0
    return {
        "true_positive": tp, "false_positive": fp,
        "false_negative": fn, "true_negative": tn,
        "precision": float(precision), "recall": float(recall),
        "f1": float(f1), "false_positive_rate": float(false_positive_rate),
    }


def extract_contact_probes(
    episode_path: str | Path,
    contact_mask: np.ndarray,
    *,
    window_steps: int = 16,
    track_id_offset: int = 0,
    evaluation_object_ids: np.ndarray | None = None,
) -> list[ProbeTrace]:
    """Turn one logged episode into non-overlapping probes within contact runs.

    contact_mask has shape (N, pads) and should mark object-contact intervals
    using sensor-derived logic. Do not construct it from object IDs or physical
    parameter labels. If evaluation_object_ids is supplied, it is attached
    solely as evaluation metadata and never enters model features.
    """
    if window_steps < 2 or track_id_offset < 0:
        raise ValueError("window_steps must be >= 2 and track_id_offset non-negative")
    with np.load(episode_path, allow_pickle=False) as data:
        required = (
            "action", "observation_touch_force", "next_observation_touch_force",
            "observation_tactile_pad_deflection",
            "next_observation_tactile_pad_deflection",
            "observation_tactile_pad_force_estimate",
            "next_observation_tactile_pad_force_estimate",
        )
        missing = [key for key in required if key not in data]
        if missing:
            raise ValueError(f"episode is missing required arrays: {missing}")
        action = np.asarray(data["action"], dtype=np.float64)
        touch_now = np.asarray(data["observation_touch_force"], dtype=np.float64)
        touch_next = np.asarray(data["next_observation_touch_force"], dtype=np.float64)
        force_now = np.asarray(
            data["observation_tactile_pad_force_estimate"], dtype=np.float64
        )
        force_next = np.asarray(
            data["next_observation_tactile_pad_force_estimate"], dtype=np.float64
        )
        deflection_now = np.asarray(
            data["observation_tactile_pad_deflection"], dtype=np.float64
        )
        deflection_next = np.asarray(
            data["next_observation_tactile_pad_deflection"], dtype=np.float64
        )

    mask = np.asarray(contact_mask, dtype=bool)
    n = len(action)
    if mask.ndim != 2 or mask.shape[0] != n:
        raise ValueError("contact_mask must have shape (episode_steps, pads)")
    if touch_now.shape != touch_next.shape or touch_now.shape != mask.shape:
        raise ValueError("touch arrays and contact_mask must have matching shapes")
    expected_vector_shape = (n, mask.shape[1], 3)
    if force_now.shape != expected_vector_shape or force_next.shape != expected_vector_shape:
        raise ValueError("tactile force estimates must have shape (steps, pads, 3)")
    expected_deflection_shape = (n, mask.shape[1], 3)
    if (deflection_now.shape != expected_deflection_shape
            or deflection_next.shape != expected_deflection_shape):
        raise ValueError(
            "tactile pad deflection arrays must have shape (steps, pads, 3)"
        )
    if any(not np.isfinite(value).all() for value in (
        action, touch_now, touch_next, force_now, force_next,
        deflection_now, deflection_next
    )):
        raise ValueError("episode arrays must contain only finite values")
    if evaluation_object_ids is not None:
        eval_ids = np.asarray(evaluation_object_ids, dtype=np.int64)
        if eval_ids.shape != mask.shape:
            raise ValueError("evaluation_object_ids must match contact_mask shape")
    else:
        eval_ids = None

    force = 0.5 * (force_now + force_next)
    # y(t): measured local tactile-skin deformation plus its per-step change.
    # This is not a direct measurement of whole-object displacement.
    motion = np.concatenate(
        [deflection_next, deflection_next - deflection_now], axis=-1
    )
    traces: list[ProbeTrace] = []
    track_id = int(track_id_offset)

    for pad in range(mask.shape[1]):
        active = mask[:, pad]
        starts = np.flatnonzero(active & np.r_[True, ~active[:-1]])
        ends = np.flatnonzero(active & np.r_[~active[1:], True]) + 1
        for start, end in zip(starts, ends):
            segment_length = int(end - start)
            n_windows = segment_length // window_steps
            if n_windows < 2:
                continue
            segment_ids = None
            if eval_ids is not None:
                candidate_ids = eval_ids[start:end, pad]
                candidate_ids = candidate_ids[candidate_ids >= 0]
                if len(candidate_ids):
                    values, counts = np.unique(candidate_ids, return_counts=True)
                    segment_ids = int(values[np.argmax(counts)])
            for probe_id in range(n_windows):
                left = int(start + probe_id * window_steps)
                right = left + window_steps
                traces.append(ProbeTrace(
                    action=action[left:right].copy(),
                    force=force[left:right, pad, :].copy(),
                    motion=motion[left:right, pad, :].copy(),
                    contact_track_id=track_id,
                    probe_id=probe_id,
                    evaluation_object_id=segment_ids,
                ))
            track_id += 1
    return traces


def save_probe_traces(path: str | Path, traces: Iterable[ProbeTrace]) -> Path:
    """Save learning inputs only. Evaluation IDs/properties are deliberately omitted."""
    items = list(traces)
    if not items:
        raise ValueError("cannot save an empty probe dataset")
    lengths = {len(item.action) for item in items}
    action_dims = {item.action.shape[1] for item in items}
    force_dims = {item.force.shape[1] for item in items}
    motion_dims = {item.motion.shape[1] for item in items}
    if any(len(values) != 1 for values in (lengths, action_dims, force_dims, motion_dims)):
        raise ValueError("all probes must have matching time and feature dimensions")
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        destination,
        action=np.stack([item.action for item in items]),
        force=np.stack([item.force for item in items]),
        motion=np.stack([item.motion for item in items]),
        contact_track_id=np.asarray([item.contact_track_id for item in items], dtype=np.int64),
        probe_id=np.asarray([item.probe_id for item in items], dtype=np.int64),
    )
    return destination


def load_probe_traces(path: str | Path) -> list[ProbeTrace]:
    """Load a training dataset with no object identity or physical-property labels."""
    with np.load(path, allow_pickle=False) as data:
        required = ("action", "force", "motion", "contact_track_id", "probe_id")
        missing = [key for key in required if key not in data]
        if missing:
            raise ValueError(f"probe dataset is missing arrays: {missing}")
        arrays = {key: np.asarray(data[key]) for key in required}
    n = len(arrays["action"])
    if any(len(value) != n for value in arrays.values()):
        raise ValueError("probe dataset arrays must have matching rows")
    return [
        ProbeTrace(
            action=arrays["action"][i], force=arrays["force"][i],
            motion=arrays["motion"][i],
            contact_track_id=int(arrays["contact_track_id"][i]),
            probe_id=int(arrays["probe_id"][i]),
        )
        for i in range(n)
    ]


__all__ = [
    "estimate_floor_shear_threshold", "derive_sensor_contact_candidates",
    "evaluate_contact_candidates", "extract_contact_probes",
    "save_probe_traces", "load_probe_traces",
]
