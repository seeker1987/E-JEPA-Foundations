"""Fit the M2 resistance encoder on an extracted probe-trace dataset.

This reports training diagnostics only. Held-out object re-identification must
be run separately with evaluation labels that are never passed to fit().
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

from e_jepa.m2 import ResistanceEncoder, build_cross_probe_pairs
from e_jepa.m2_data import load_probe_traces


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output-dir", default="runs/m2")
    parser.add_argument("--latent-dim", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=600)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    traces = load_probe_traces(args.dataset)
    pairs = build_cross_probe_pairs(traces, seed=args.seed)
    model = ResistanceEncoder(
        latent_dim=args.latent_dim, epochs=args.epochs, seed=args.seed
    ).fit(pairs)

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output / "resistance_encoder.npz",
        W=model.W, b=model.b, V=model.V, c=model.c,
        x_mean=model.x_mean, x_scale=model.x_scale,
        q_mean=model.q_mean, q_scale=model.q_scale,
        y_mean=model.y_mean, y_scale=model.y_scale,
        query_only_weights=model.query_only_weights,
    )
    report = {
        "experiment": "M2 resistance encoder training",
        "dataset": str(args.dataset),
        "traces": len(traces),
        "contact_tracks": len({trace.contact_track_id for trace in traces}),
        "pairs": len(pairs),
        "positive_cross_probe_pairs": int(np.sum(pairs.same_track == 1)),
        "negative_cross_track_pairs": int(np.sum(pairs.same_track == 0)),
        "latent_dim": args.latent_dim,
        "epochs": args.epochs,
        "seed": args.seed,
        "final_training_objective": float(model.history[-1]),
        "reidentification_gate": "not evaluated by this training-only command",
        "known_data_requirement": (
            "probe motion must be a measured sensor channel; current M0 "
            "proprioceptive delta is only an agent-side proxy"
        ),
    }
    (output / "training_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
