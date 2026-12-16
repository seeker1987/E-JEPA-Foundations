"""Leakage-aware sensor-to-object-outcome benchmark for v0.3 pilot data."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np


def ridge_fit_predict(x_train, y_train, x_test, alpha=10.0):
    mean = x_train.mean(axis=0)
    scale = x_train.std(axis=0)
    scale[scale < 1e-8] = 1.0
    xtr = (x_train - mean) / scale
    xte = (x_test - mean) / scale
    target_mean = y_train.mean(axis=0)
    centered = y_train - target_mean
    weights = np.linalg.solve(
        xtr.T @ xtr + alpha * np.eye(xtr.shape[1]), xtr.T @ centered
    )
    return xte @ weights + target_mean


def make_samples(sensor, evaluation, horizon, history=10, return_episode_ids=False):
    episode_ids = evaluation["episode_id"].reshape(-1)
    raw = np.concatenate(
        [sensor["command"], sensor["pusher_position_velocity"], sensor["touch_force"]],
        axis=1,
    )
    positions = evaluation["object_position"]
    features, targets, conditions, sample_episode_ids = [], [], [], []
    for episode_id in np.unique(episode_ids):
        indices = np.flatnonzero(episode_ids == episode_id)
        for t in range(history - 1, len(indices) - horizon):
            index = indices[t]
            features.append(raw[indices[t-history+1:t+1]].reshape(-1))
            targets.append(positions[indices[t+horizon]] - positions[index])
            conditions.append(int(evaluation["condition_id"][index, 0]))
            sample_episode_ids.append(int(episode_id))
    result = (np.asarray(features), np.asarray(targets), np.asarray(conditions))
    if return_episode_ids:
        return result + (np.asarray(sample_episode_ids),)
    return result


def regression_metrics(target, prediction):
    error = prediction - target
    denominator = np.sum((target - target.mean(axis=0)) ** 2)
    return {
        "mae_m": float(np.abs(error).mean()),
        "rmse_m": float(np.sqrt(np.mean(error ** 2))),
        "r2": float(1.0 - np.sum(error ** 2) / denominator),
    }


def run(data_dir, output):
    root = Path(data_dir)
    with np.load(root / "sensor_inputs.npz") as archive:
        sensor = {key: archive[key] for key in archive.files}
    with np.load(root / "evaluation_only.npz") as archive:
        evaluation = {key: archive[key] for key in archive.files}

    # Hold out entire physical conditions, never random timesteps or episodes.
    all_conditions = np.unique(evaluation["condition_id"].reshape(-1))
    test_conditions = set(all_conditions[::3].tolist())
    report = {
        "split": "held-out condition_id; every third condition reserved for test",
        "test_conditions": sorted(map(int, test_conditions)),
        "history_steps": 10,
        "target": "future object_position[t+h] - object_position[t], evaluation-only",
        "horizons": {},
    }
    for horizon in (10, 20, 50):
        x, y, condition = make_samples(sensor, evaluation, horizon)
        test = np.isin(condition, list(test_conditions))
        train = ~test
        prediction = ridge_fit_predict(x[train], y[train], x[test], alpha=10.0)
        report["horizons"][str(horizon)] = {
            "samples_train": int(train.sum()),
            "samples_test": int(test.sum()),
            "zero_baseline": regression_metrics(y[test], np.zeros_like(y[test])),
            "ridge_sensor_history": regression_metrics(y[test], prediction),
        }
    Path(output).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path("benchmark_v03.json"))
    args = parser.parse_args()
    run(args.data_dir, args.output)


if __name__ == "__main__":
    main()
