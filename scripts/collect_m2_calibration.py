"""Collect raw tactile calibration episodes and separate evaluation labels.

This script does not train M2 and does not use hidden labels to construct
training masks. It first measures floor-only pad shear, then runs a scripted
motor-excitation sequence with movable objects present. Simulator contact
labels are written to a separate evaluation file.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from e_jepa.logging import EpisodeRecorder
from e_jepa.m2_data import (
    derive_sensor_contact_candidates,
    estimate_floor_shear_threshold,
    evaluate_contact_candidates,
)
from e_jepa.simulation import ACTION_SIZE, LEG_NAMES, RSMEnvironment


def excitation(step: int, rng: np.random.Generator) -> np.ndarray:
    """Deterministic, label-free multi-leg probing excitation."""
    phase = step * 0.045
    action = np.zeros(ACTION_SIZE, dtype=np.float64)
    for leg_index in range(len(LEG_NAMES)):
        offset = leg_index * np.pi / 2.0
        action[2 * leg_index] = 0.55 * np.sin(phase + offset)
        action[2 * leg_index + 1] = 0.55 * np.sin(0.7 * phase + offset + np.pi / 2)
    action += rng.normal(0.0, 0.025, size=ACTION_SIZE)
    return np.clip(action, -0.8, 0.8)


def collect_episode(
    *,
    object_count: int,
    seed: int,
    steps: int,
    sensor_path: Path,
    evaluation_path: Path | None = None,
) -> dict[str, np.ndarray]:
    env = RSMEnvironment(
        object_count=object_count,
        max_episode_steps=steps,
        randomize_objects=True,
    )
    observation, _ = env.reset(seed=seed)
    recorder = EpisodeRecorder()
    rng = np.random.default_rng(seed + 10_000)
    deflections, touch, labels = [], [], []

    for step in range(steps):
        action = excitation(step, rng)
        next_observation, _, _, truncated, info = env.step(action)
        recorder.record(
            observation, action, next_observation,
            info["actuator_output"], env.data.time,
        )
        deflections.append(next_observation["tactile_pad_deflection"])
        touch.append(next_observation["touch_force"])
        if evaluation_path is not None:
            labels.append(env.get_evaluation_object_contact_mask())
        observation = next_observation
        if truncated:
            break

    sensor_path.parent.mkdir(parents=True, exist_ok=True)
    recorder.save(sensor_path)
    result = {
        "deflection": np.asarray(deflections, dtype=np.float64),
        "touch_force": np.asarray(touch, dtype=np.float64),
    }
    if evaluation_path is not None:
        evaluation_path.parent.mkdir(parents=True, exist_ok=True)
        object_labels = np.asarray(labels, dtype=bool)
        np.savez_compressed(
            evaluation_path,
            object_contact_labels=object_labels,
        )
        result["object_contact_labels"] = object_labels
    env.close()
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("runs/m2_calibration"))
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    if args.steps < 2:
        parser.error("--steps must be at least 2")

    floor = collect_episode(
        object_count=0, seed=args.seed, steps=args.steps,
        sensor_path=args.output_dir / "floor_only.npz",
    )
    threshold = estimate_floor_shear_threshold(floor["deflection"])

    objects = collect_episode(
        object_count=5, seed=args.seed + 1, steps=args.steps,
        sensor_path=args.output_dir / "object_interaction.npz",
        evaluation_path=args.output_dir / "object_interaction_eval.npz",
    )
    candidates = derive_sensor_contact_candidates(
        objects["touch_force"], objects["deflection"],
        shear_threshold=threshold,
    )
    metrics = evaluate_contact_candidates(
        candidates, objects["object_contact_labels"]
    )
    report = {
        "seed": args.seed,
        "steps_requested": args.steps,
        "floor_shear_threshold_m": threshold,
        "object_contact_label_count": int(objects["object_contact_labels"].sum()),
        "sensor_candidate_count": int(candidates.sum()),
        "contact_candidate_metrics": metrics,
        "warning": (
            "Exploratory scripted data only. Do not use candidate masks for M2 "
            "training until precision/recall are acceptable across held-out seeds "
            "and the tactile force estimate has been calibrated."
        ),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "calibration_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
