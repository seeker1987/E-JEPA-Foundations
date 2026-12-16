"""Leave-one-physical-parameter-level-out benchmark with episode-cluster bootstrap."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from benchmark_v03_outcomes import make_samples, ridge_fit_predict, regression_metrics


def cluster_bootstrap_metrics(target, prediction, episode_ids, *, replicates=500, seed=20261216):
    """Percentile intervals resampling whole held-out episodes, never timesteps."""
    unique = np.unique(episode_ids)
    if len(unique) < 2:
        raise ValueError("At least two held-out episodes are required for cluster bootstrap")
    rng = np.random.default_rng(seed)
    scores = []
    groups = {episode: np.flatnonzero(episode_ids == episode) for episode in unique}
    for _ in range(replicates):
        sampled = rng.choice(unique, size=len(unique), replace=True)
        indices = np.concatenate([groups[episode] for episode in sampled])
        metrics = regression_metrics(target[indices], prediction[indices])
        scores.append([metrics["rmse_m"], metrics["r2"]])
    values = np.asarray(scores)
    return {
        "unit": "episode",
        "episodes": int(len(unique)),
        "replicates": replicates,
        "rmse_95ci_m": [float(x) for x in np.percentile(values[:, 0], [2.5, 97.5])],
        "r2_95ci": [float(x) for x in np.percentile(values[:, 1], [2.5, 97.5])],
    }


def run(data_dir: Path, output: Path):
    with np.load(data_dir / "sensor_inputs.npz") as archive:
        sensor = {key: archive[key] for key in archive.files}
    with np.load(data_dir / "evaluation_only.npz") as archive:
        evaluation = {key: archive[key] for key in archive.files}

    conditions = np.unique(evaluation["condition_id"].reshape(-1))
    condition_rows = {}
    for cid in conditions:
        idx = np.flatnonzero(evaluation["condition_id"].reshape(-1) == cid)
        condition_rows[int(cid)] = {
            name: float(evaluation[name][idx[0], 0])
            for name in ("mass", "friction", "stiffness")
        }

    episodes_per_condition = len(np.unique(evaluation["episode_id"]))
    episodes_per_condition //= max(1, len(conditions))
    report = {
        "split": "leave one physical parameter value out; all conditions at that value held out",
        "warning": "Time samples are autocorrelated. Confidence intervals resample whole held-out episodes, not timesteps; intervals are conditional on this fitted training set.",
        "episodes_per_condition": episodes_per_condition,
        "bootstrap": {"method": "episode-cluster percentile bootstrap", "replicates": 500, "seed": 20261216},
        "parameters": {},
    }
    for parameter in ("mass", "friction", "stiffness"):
        values = sorted({row[parameter] for row in condition_rows.values()})
        report["parameters"][parameter] = {}
        for held_value in values:
            test_conditions = {
                cid for cid, row in condition_rows.items()
                if row[parameter] == held_value
            }
            train_conditions = set(condition_rows) - test_conditions
            if not train_conditions or not test_conditions:
                continue
            report["parameters"][parameter][str(held_value)] = {
                "train_conditions": sorted(train_conditions),
                "test_conditions": sorted(test_conditions),
                "horizons": {},
            }
            for horizon in (10, 20, 50):
                x, y, condition, episode = make_samples(
                    sensor, evaluation, horizon, return_episode_ids=True
                )
                test = np.isin(condition, list(test_conditions))
                train = np.isin(condition, list(train_conditions))
                pred = ridge_fit_predict(x[train], y[train], x[test], alpha=10.0)
                test_episode = episode[test]
                baseline = np.zeros_like(y[test])
                report["parameters"][parameter][str(held_value)]["horizons"][str(horizon)] = {
                    "samples_train": int(train.sum()),
                    "samples_test": int(test.sum()),
                    "held_out_episodes": int(len(np.unique(test_episode))),
                    "zero_baseline": regression_metrics(y[test], baseline),
                    "ridge_sensor_history": regression_metrics(y[test], pred),
                    "zero_baseline_uncertainty": cluster_bootstrap_metrics(
                        y[test], baseline, test_episode, seed=20261216 + horizon
                    ),
                    "ridge_uncertainty": cluster_bootstrap_metrics(
                        y[test], pred, test_episode, seed=20262216 + horizon
                    ),
                }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path("parameter_holdout.json"))
    args = parser.parse_args()
    run(args.data_dir, args.output)


if __name__ == "__main__":
    main()
