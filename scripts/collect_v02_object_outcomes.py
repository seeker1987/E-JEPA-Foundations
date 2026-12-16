"""Collect contact episodes with separate sensor inputs and simulator outcomes.

The sensor archive is suitable for model inputs. Object positions and physical
properties are written to a separate evaluation archive and must not be fed
to the learner. This collector is exploratory: scripted locomotor excitation
does not guarantee useful object contacts.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from e_jepa.probing import scripted_probe_excitation
from e_jepa.simulation import ACTION_SIZE, RSMEnvironment


def collect(seed: int, steps: int, object_count: int = 5) -> tuple[dict, dict]:
    if steps < 1 or object_count < 1:
        raise ValueError("steps and object_count must be positive")
    env = RSMEnvironment(
        object_count=object_count,
        max_episode_steps=steps,
        randomize_objects=True,
    )
    obs, _ = env.reset(seed=seed)
    rng = np.random.default_rng(seed + 10_000)
    actions, proprio, touch, pad_force, pad_deflection = [], [], [], [], []
    object_positions, object_orientations = [], []
    contact_labels = []

    for step in range(steps):
        action = scripted_probe_excitation(step, rng)
        next_obs, _, _, truncated, _ = env.step(action)
        actions.append(action.astype(np.float32))
        proprio.append(next_obs["proprioception"])
        touch.append(next_obs["touch_force"])
        pad_force.append(next_obs["tactile_pad_force_estimate"])
        pad_deflection.append(next_obs["tactile_pad_deflection"])
        state = env.get_evaluation_state()
        object_positions.append(np.stack([item["position"] for item in state["objects"]]))
        object_orientations.append(np.stack([item["orientation"] for item in state["objects"]]))
        contact_labels.append(env.get_evaluation_object_contact_mask())
        obs = next_obs
        if truncated:
            break

    properties = env.get_evaluation_state()["objects"]
    evaluation = {
        "object_positions": np.asarray(object_positions, dtype=np.float32),
        "object_orientations": np.asarray(object_orientations, dtype=np.float32),
        "object_ids": np.asarray([item["parameters"].object_id for item in properties], dtype=np.int64),
        "mass": np.asarray([item["parameters"].mass for item in properties], dtype=np.float32),
        "friction": np.asarray([item["parameters"].friction for item in properties], dtype=np.float32),
        "stiffness": np.asarray([item["parameters"].stiffness for item in properties], dtype=np.float32),
        "damping": np.asarray([item["parameters"].damping for item in properties], dtype=np.float32),
        "pad_object_contact": np.asarray(contact_labels, dtype=bool),
    }
    sensors = {
        "action": np.asarray(actions, dtype=np.float32),
        "proprioception": np.asarray(proprio, dtype=np.float32),
        "touch_force": np.asarray(touch, dtype=np.float32),
        "tactile_pad_force_estimate": np.asarray(pad_force, dtype=np.float32),
        "tactile_pad_deflection": np.asarray(pad_deflection, dtype=np.float32),
    }
    env.close()
    return sensors, evaluation


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("runs/v0.2"))
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--objects", type=int, default=5)
    args = parser.parse_args()
    sensors, evaluation = collect(args.seed, args.steps, args.objects)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output_dir / "sensor_inputs.npz", **sensors)
    np.savez_compressed(args.output_dir / "evaluation_only.npz", **evaluation)
    report = {
        "seed": args.seed,
        "steps": len(sensors["action"]),
        "objects": args.objects,
        "pad_object_contact_events": int(evaluation["pad_object_contact"].sum()),
        "objects_moved_m": float(np.linalg.norm(
            evaluation["object_positions"][-1] - evaluation["object_positions"][0], axis=-1
        ).max()),
        "sensor_archive": "sensor_inputs.npz",
        "evaluation_archive": "evaluation_only.npz",
        "warning": "Scripted excitation may produce few or no object contacts. Inspect contact and displacement metrics before training.",
    }
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
