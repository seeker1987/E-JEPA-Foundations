"""Train and evaluate the first E-JEPA neural forward model."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

from e_jepa.m1 import collect_free_space_transitions, evaluate_predictor
from e_jepa.neural import NeuralFreeSpaceModel
from e_jepa.prediction import LinearFreeSpaceModel


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="runs/v0.1")
    parser.add_argument("--steps-per-episode", type=int, default=400)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    train_seeds = [11, 12, 13, 14, 15, 16]
    validation_seeds = [101, 102, 103]
    train = collect_free_space_transitions(
        train_seeds, steps_per_episode=args.steps_per_episode
    )
    validation = collect_free_space_transitions(
        validation_seeds, steps_per_episode=args.steps_per_episode
    )
    train.save(str(output / "train.npz"))
    validation.save(str(output / "validation.npz"))

    linear = LinearFreeSpaceModel().fit(train.state, train.action, train.next_state)
    neural = NeuralFreeSpaceModel(
        hidden_dim=args.hidden_dim, epochs=args.epochs, seed=args.seed
    ).fit(train.state, train.action, train.next_state)
    linear_metrics = evaluate_predictor(linear, validation)
    neural_metrics = evaluate_predictor(neural, validation)
    neural.save(str(output / "neural_forward_model.npz"))
    np.savez_compressed(output / "linear_baseline.npz", weights=linear.weights)

    report = {
        "model": "E-JEPA v0.1 neural free-space forward model",
        "status": "trained; held-out evaluation reported below",
        "training_seeds": train_seeds,
        "validation_seeds": validation_seeds,
        "train_samples": len(train),
        "validation_samples": len(validation),
        "architecture": {
            "input": "current 16D proprioception + 8D motor command",
            "hidden_layers": [args.hidden_dim, args.hidden_dim],
            "output": "16D next-proprioception delta",
            "parameters": int(
                (24 * args.hidden_dim + args.hidden_dim)
                + (args.hidden_dim**2 + args.hidden_dim)
                + (args.hidden_dim * 16 + 16)
            ),
        },
        "epochs": args.epochs,
        "seed": args.seed,
        "final_training_mse_normalized": neural.history[-1],
        "linear_baseline": linear_metrics,
        "neural_model": neural_metrics,
        "caveat": (
            "This is a learned neural forward model, not yet a full JEPA "
            "latent-prediction architecture. It is trained only on free-space "
            "transitions; contact prediction and resistance learning are next."
        ),
    }
    (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
