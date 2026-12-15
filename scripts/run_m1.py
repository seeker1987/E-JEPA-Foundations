"""Run the reproducible M1 free-space dynamics baseline experiment."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from e_jepa.m1 import collect_free_space_transitions, fit_and_evaluate


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="runs/m1")
    parser.add_argument("--steps-per-episode", type=int, default=400)
    parser.add_argument("--ridge", type=float, default=1e-5)
    args = parser.parse_args()
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    train_seeds = [11, 12, 13, 14, 15, 16]
    validation_seeds = [101, 102, 103]
    train = collect_free_space_transitions(train_seeds, steps_per_episode=args.steps_per_episode)
    validation = collect_free_space_transitions(validation_seeds, steps_per_episode=args.steps_per_episode)
    train.save(str(output / "train.npz"))
    validation.save(str(output / "validation.npz"))
    model, metrics = fit_and_evaluate(train, validation, ridge=args.ridge)
    np.savez_compressed(output / "linear_model.npz", weights=model.weights)
    report = {
        "experiment": "M1 free-space proprioceptive one-step prediction",
        "dataset_schema": {
            "state": "float64[N, 16] (8 joint positions followed by 8 joint velocities)",
            "action": "float64[N, 8] (normalized motor commands)",
            "next_state": "float64[N, 16]",
            "seed": "int64[N] (episode seed; train and validation disjoint)",
            "episode_step": "int64[N] (zero-based transition index)",
        },
        "configuration": {
            "train_seeds": train_seeds, "validation_seeds": validation_seeds,
            "steps_per_episode": args.steps_per_episode, "action_hold_steps": 8,
            "action_range": [-0.65, 0.65], "ridge": args.ridge,
            "contact_tolerance": 1e-7, "model": "LinearFreeSpaceModel",
            "baseline": "persistence / zero-change prediction",
        },
        "train_samples": len(train), "validation_samples": len(validation),
        "metrics": metrics,
    }
    (output / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
