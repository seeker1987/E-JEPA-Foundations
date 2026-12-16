"""Sensor-only ablations and held-out planetary/probe evaluations for M2.5."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


HISTORY_STEPS = 8
FORECAST_HORIZON = 10
WINDOW_STRIDE = 4
RIDGE_ALPHA = 10.0
BOOTSTRAP_REPLICATES = 500
TARGET_NAMES = (
    "pusher_x_m", "pusher_y_m", "pusher_vx_m_s", "pusher_vy_m_s",
    "touch_force_x_N", "touch_force_y_N", "touch_force_z_N",
    "pad_deflection_x_m", "pad_deflection_y_m", "pad_deflection_z_m",
    "pad_deflection_vx_m_s", "pad_deflection_vy_m_s", "pad_deflection_vz_m_s",
    "imu_ax_m_s2", "imu_ay_m_s2", "imu_az_m_s2",
    "imu_gx_rad_s", "imu_gy_rad_s", "imu_gz_rad_s",
)
INPUT_GROUPS = {
    "command": np.arange(0, 2),
    "proprioception": np.arange(2, 6),
    "touch": np.arange(6, 15),
    "imu": np.arange(15, 21),
}
INPUT_ABLATIONS = {
    "command_only": ("command",),
    "proprioception_only": ("proprioception",),
    "touch_only": ("touch",),
    "command_plus_proprioception": ("command", "proprioception"),
    "command_plus_touch": ("command", "touch"),
    "command_proprioception_touch": ("command", "proprioception", "touch"),
    "command_proprioception_imu": ("command", "proprioception", "imu"),
    "all_permitted_inputs": ("command", "proprioception", "touch", "imu"),
}


def sensor_input_matrix(sensor: dict[str, np.ndarray]) -> np.ndarray:
    """Return only the documented policy-visible inputs, in a fixed order."""
    required = {
        "command", "pusher_position_velocity", "touch_force",
        "tactile_pad_deflection", "tactile_pad_deflection_velocity",
        "imu_acceleration", "imu_angular_velocity",
    }
    if set(sensor) != required:
        raise ValueError(f"Unexpected sensor archive keys: {sorted(set(sensor) ^ required)}")
    return np.concatenate([
        sensor["command"], sensor["pusher_position_velocity"], sensor["touch_force"],
        sensor["tactile_pad_deflection"], sensor["tactile_pad_deflection_velocity"],
        sensor["imu_acceleration"], sensor["imu_angular_velocity"],
    ], axis=1).astype(np.float64, copy=False)


def make_samples(sensor: dict[str, np.ndarray], evaluation: dict[str, np.ndarray], *,
                 history: int = HISTORY_STEPS, horizon: int = FORECAST_HORIZON,
                 stride: int = WINDOW_STRIDE):
    """Build self-supervised future-sensor targets without hidden object state."""
    raw = sensor_input_matrix(sensor)
    future_sensor = np.concatenate([
        sensor["pusher_position_velocity"], sensor["touch_force"],
        sensor["tactile_pad_deflection"], sensor["tactile_pad_deflection_velocity"],
        sensor["imu_acceleration"], sensor["imu_angular_velocity"],
    ], axis=1).astype(np.float64, copy=False)
    episode_ids = evaluation["episode_id"].reshape(-1)
    windows, targets = [], []
    fields = (
        "condition_id", "context_id", "gravity", "ground_friction",
        "probe_direction_deg", "contact_offset_m", "episode_seed",
        "episode_id", "replicate_id", "mass", "friction", "stiffness",
    )
    metadata = {field: [] for field in fields}
    for episode_id in np.unique(episode_ids):
        indices = np.flatnonzero(episode_ids == episode_id)
        for t in range(history - 1, len(indices) - horizon, stride):
            row = indices[t]
            start = t - history + 1
            windows.append(raw[indices[start:t + 1]].reshape(-1))
            targets.append(future_sensor[indices[t + horizon]])
            for field in fields:
                metadata[field].append(evaluation[field][row, 0].item())
    meta = {
        field: np.asarray(values, dtype=np.int64 if field in {
            "condition_id", "context_id", "episode_seed", "episode_id", "replicate_id"
        } else np.float64)
        for field, values in metadata.items()
    }
    return np.asarray(windows), np.asarray(targets), meta


def _selected_columns(names: tuple[str, ...], history: int) -> np.ndarray:
    per_step = 21
    columns = []
    for step in range(history):
        offset = step * per_step
        for name in names:
            columns.extend((INPUT_GROUPS[name] + offset).tolist())
    return np.asarray(columns, dtype=np.int64)


def _predict(x_train: np.ndarray, y_train: np.ndarray,
             x_test: np.ndarray, y_test: np.ndarray, alpha: float = RIDGE_ALPHA):
    """Fit a small ridge baseline with train-only input and target scaling."""
    x_mean = x_train.mean(axis=0)
    x_scale = x_train.std(axis=0)
    x_scale[x_scale < 1e-8] = 1.0
    y_mean = y_train.mean(axis=0)
    y_scale = y_train.std(axis=0)
    y_scale[y_scale < 1e-8] = 1.0
    xtr = (x_train - x_mean) / x_scale
    xte = (x_test - x_mean) / x_scale
    ytr = (y_train - y_mean) / y_scale
    yte = (y_test - y_mean) / y_scale
    weights = np.linalg.solve(
        xtr.T @ xtr + alpha * np.eye(xtr.shape[1]), xtr.T @ ytr
    )
    return xte @ weights, yte, y_scale


def _cluster_ci(squared_errors: np.ndarray, clusters: np.ndarray, *, seed: int,
                replicates: int = BOOTSTRAP_REPLICATES):
    unique = np.unique(clusters)
    if len(unique) < 2:
        return {"unit": "matched episode_seed block", "clusters": int(len(unique)),
                "replicates": 0, "normalized_rmse_95ci": None}
    cluster_means = np.asarray([
        squared_errors[clusters == cluster].mean() for cluster in unique
    ])
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(unique), size=(replicates, len(unique)))
    values = np.sqrt(cluster_means[draws].mean(axis=1))
    return {
        "unit": "matched episode_seed block",
        "clusters": int(len(unique)),
        "replicates": replicates,
        "normalized_rmse_95ci": [float(v) for v in np.percentile(values, [2.5, 97.5])],
    }


def _rmse_interval(squared_errors: np.ndarray, clusters: np.ndarray, *, seed: int,
                   replicates: int = BOOTSTRAP_REPLICATES):
    unique = np.unique(clusters)
    if len(unique) < 2:
        return {"unit": "matched episode_seed block", "clusters": int(len(unique)),
                "replicates": 0, "rmse_95ci": None}
    cluster_means = np.asarray([
        squared_errors[clusters == cluster].mean() for cluster in unique
    ])
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(unique), size=(replicates, len(unique)))
    values = np.sqrt(cluster_means[draws].mean(axis=1))
    return {
        "unit": "matched episode_seed block",
        "clusters": int(len(unique)),
        "replicates": replicates,
        "rmse_95ci": [float(v) for v in np.percentile(values, [2.5, 97.5])],
    }


def _paired_touch_delta(base_squared: np.ndarray, touch_squared: np.ndarray,
                        clusters: np.ndarray, seed: int,
                        replicates: int = BOOTSTRAP_REPLICATES):
    unique = np.unique(clusters)
    if len(unique) < 2:
        return {"unit": "matched episode_seed block", "clusters": int(len(unique)),
                "rmse_reduction_95ci": None}
    base = np.asarray([base_squared[clusters == c].mean() for c in unique])
    touch = np.asarray([touch_squared[clusters == c].mean() for c in unique])
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(unique), size=(replicates, len(unique)))
    delta = np.sqrt(base[draws].mean(axis=1)) - np.sqrt(touch[draws].mean(axis=1))
    return {
        "unit": "matched episode_seed block",
        "clusters": int(len(unique)),
        "replicates": replicates,
        "rmse_reduction_95ci": [float(v) for v in np.percentile(delta, [2.5, 97.5])],
        "positive_median_means_touch_model_has_lower_error": bool(np.median(delta) > 0),
    }


def _prediction_metrics(prediction: np.ndarray, target: np.ndarray,
                       target_scales: np.ndarray, clusters: np.ndarray,
                       seed: int, bootstrap_replicates: int):
    error = prediction - target
    squared = np.mean(error ** 2, axis=1)
    return {
        "normalized_rmse": float(np.sqrt(np.mean(squared))),
        "rmse_by_target_channel": {
            name: float(value) for name, value in zip(
                TARGET_NAMES,
                np.sqrt(np.mean((error * target_scales) ** 2, axis=0)),
            )
        },
        "uncertainty": _cluster_ci(
            squared, clusters, seed=seed, replicates=bootstrap_replicates
        ),
    }


def _split_masks(meta: dict[str, np.ndarray]):
    conditions = np.unique(meta["condition_id"])
    held_conditions = conditions[::4]
    test_direction = np.isclose(meta["probe_direction_deg"], 45.0)
    test_offset = np.isclose(meta["contact_offset_m"], 0.035)
    test_context = np.isclose(meta["gravity"], 3.71)
    test_action_seed = meta["replicate_id"] == 0
    return {
        "heldout_physics_combinations": (
            ~np.isin(meta["condition_id"], held_conditions),
            np.isin(meta["condition_id"], held_conditions),
            {"heldout_condition_ids": [int(v) for v in held_conditions]},
        ),
        "heldout_gravity_context": (
            ~test_context, test_context,
            {"heldout_gravity_m_s2": 3.71, "heldout_context_id": 1},
        ),
        "heldout_probe_direction": (
            ~test_direction, test_direction,
            {"heldout_direction_deg": 45.0},
        ),
        "heldout_contact_point": (
            ~test_offset, test_offset,
            {"heldout_contact_offset_m": 0.035},
        ),
        "heldout_randomized_action_seeds": (
            ~test_action_seed, test_action_seed,
            {"heldout_replicate_id": 0},
        ),
    }


def _episode_summary_features(sensor: dict[str, np.ndarray], evaluation: dict[str, np.ndarray]):
    episode_ids = evaluation["episode_id"].reshape(-1)
    unique_ids = np.unique(episode_ids)
    summary_rows = []
    labels = {name: [] for name in (
        "mass", "friction", "stiffness", "gravity", "context_id",
        "condition_id", "episode_seed", "replicate_id",
    )}
    for episode_id in unique_ids:
        idx = np.flatnonzero(episode_ids == episode_id)
        command = sensor["command"][idx].astype(np.float64)
        proprio = sensor["pusher_position_velocity"][idx].astype(np.float64)
        force = sensor["touch_force"][idx].astype(np.float64)
        force_norm = np.linalg.norm(force, axis=1)
        pad_deflection = sensor["tactile_pad_deflection"][idx].astype(np.float64)
        pad_deflection_velocity = sensor["tactile_pad_deflection_velocity"][idx].astype(np.float64)
        imu = np.concatenate([
            sensor["imu_acceleration"][idx],
            sensor["imu_angular_velocity"][idx],
        ], axis=1).astype(np.float64)
        tracking_error = command - proprio[:, :2]
        speed = np.linalg.norm(proprio[:, 2:4], axis=1)
        command_features = np.concatenate([
            command.mean(axis=0), command.std(axis=0),
            np.mean(np.abs(np.diff(command, axis=0)), axis=0),
        ])
        proprio_features = np.concatenate([proprio.mean(axis=0), proprio.std(axis=0)])
        tracking_features = np.concatenate([
            np.quantile(np.abs(tracking_error), [0.5, 0.9], axis=0).reshape(-1),
            [float(np.sqrt(np.mean(tracking_error ** 2))),
             float(speed.mean()), float(speed.max())],
        ])
        touch_features = np.concatenate([
            force.mean(axis=0), force.std(axis=0),
            [force_norm.mean(), force_norm.std(), np.quantile(force_norm, 0.9),
             force_norm.max(), np.mean(force_norm > 0.01), force_norm.sum() * 0.002],
            pad_deflection.mean(axis=0), pad_deflection.std(axis=0),
            pad_deflection_velocity.mean(axis=0), pad_deflection_velocity.std(axis=0),
        ])
        imu_features = np.concatenate([imu.mean(axis=0), imu.std(axis=0)])
        cp = np.concatenate([command_features, proprio_features, tracking_features])
        cpt = np.concatenate([cp, touch_features])
        all_inputs = np.concatenate([cpt, imu_features])
        summary_rows.append({
            "command_plus_proprioception": cp,
            "command_proprioception_touch": cpt,
            "all_permitted_inputs": all_inputs,
        })
        first = idx[0]
        for name in labels:
            labels[name].append(evaluation[name][first, 0].item())
    summaries = {
        key: np.asarray([row[key] for row in summary_rows])
        for key in ("command_plus_proprioception",
                    "command_proprioception_touch", "all_permitted_inputs")
    }
    labels = {key: np.asarray(value) for key, value in labels.items()}
    return unique_ids, summaries, labels


def _parameter_readout(features: np.ndarray, labels: dict[str, np.ndarray],
                       parameter: str, *, seed_offset: int = 0,
                       bootstrap_replicates: int = BOOTSTRAP_REPLICATES,
                       alpha: float = 1.0):
    """Evaluator-only supervised readout; never used by the learner."""
    values = labels[parameter].astype(np.float64)
    results = {}
    for held_value in np.unique(values):
        test = np.isclose(values, held_value)
        train = ~test
        x_train, x_test = features[train], features[test]
        y_train = np.log(values[train])
        x_mean, x_scale = x_train.mean(axis=0), x_train.std(axis=0)
        x_scale[x_scale < 1e-8] = 1.0
        xtr, xte = (x_train - x_mean) / x_scale, (x_test - x_mean) / x_scale
        y_mean = y_train.mean()
        weights = np.linalg.solve(
            xtr.T @ xtr + alpha * np.eye(xtr.shape[1]),
            xtr.T @ (y_train - y_mean),
        )
        prediction = np.exp(xte @ weights + y_mean)
        truth = values[test]
        rmse = float(np.sqrt(np.mean((prediction - truth) ** 2)))
        baseline = float(np.sqrt(np.mean((truth - np.mean(values[train])) ** 2)))
        relative_reduction = (
            float(1.0 - rmse / baseline) if baseline > 1e-6 else None
        )
        results[str(float(held_value))] = {
            "training_levels": [float(v) for v in np.unique(values[train])],
            "heldout_episodes": int(test.sum()),
            "rmse": rmse,
            "training_mean_baseline_rmse": baseline,
            "relative_rmse_reduction_vs_training_mean": relative_reduction,
            "uncertainty": _rmse_interval(
                (prediction - truth) ** 2, labels["episode_seed"][test],
                seed=20266216 + seed_offset + int(round(float(held_value) * 100)),
                replicates=bootstrap_replicates,
            ),
        }
    return results


def _parameter_identification(sensor, evaluation, *, bootstrap_replicates):
    _, summaries, labels = _episode_summary_features(sensor, evaluation)
    report = {
        "status": "evaluation-only supervised parameter readout; labels never enter predictor fitting or inputs",
        "heldout_split": "one complete physical parameter level at a time",
        "parameters": {},
    }
    for feature_name, features in summaries.items():
        report["parameters"][feature_name] = {
            parameter: _parameter_readout(
                features, labels, parameter,
                seed_offset=index * 1000,
                bootstrap_replicates=bootstrap_replicates,
            )
            for index, parameter in enumerate(("mass", "friction", "stiffness"))
        }
    return report


def run(data_dir: Path, output: Path, *,
        bootstrap_replicates: int = BOOTSTRAP_REPLICATES):
    with np.load(data_dir / "sensor_inputs.npz") as archive:
        sensor = {key: archive[key] for key in archive.files}
    with np.load(data_dir / "evaluation_only.npz") as archive:
        evaluation = {key: archive[key] for key in archive.files}
    x_all, y, meta = make_samples(sensor, evaluation)
    report = {
        "experiment": "M2.5 randomized sensorimotor prediction and planetary-context transfer",
        "sensor_only_target": "future pusher proprioception, tactile force, and IMU observations",
        "training_normalization": "fit on the training partition for each comparison",
        "window": {"history_steps": HISTORY_STEPS, "forecast_horizon": FORECAST_HORIZON,
                   "stride_steps": WINDOW_STRIDE},
        "sample_count": int(len(y)),
        "episode_seed_clusters": int(len(np.unique(meta["episode_seed"]))),
        "splits": {},
        "touch_increment_over_command_proprioception": {},
        "evaluation_only_parameter_identification": _parameter_identification(
            sensor, evaluation, bootstrap_replicates=bootstrap_replicates
        ),
        "limitations": [
            "The linear ridge predictor is a baseline, not a JEPA or foundation model.",
            "Planet-like contexts vary gravity and ground friction together; this pilot cannot attribute a context effect to either factor alone.",
            "The evaluation-only parameter readout is a scorer, not the sensorimotor learner.",
            "The two-dimensional square-pusher fixture is not a planetary robot or a validated material model.",
        ],
    }
    for split_index, (split_name, (train_mask, test_mask, split_info)) in enumerate(
        _split_masks(meta).items()
    ):
        if not train_mask.any() or not test_mask.any():
            raise ValueError(f"Split {split_name} has an empty train or test partition")
        report["splits"][split_name] = {
            **split_info,
            "train_samples": int(train_mask.sum()),
            "test_samples": int(test_mask.sum()),
            "train_seed_blocks": int(len(np.unique(meta["episode_seed"][train_mask]))),
            "test_seed_blocks": int(len(np.unique(meta["episode_seed"][test_mask]))),
            "input_ablation_results": {},
        }
        # Mean and persistence baselines use the same test episodes and the
        # training-only target scale as every learned ablation.
        train_target_mean = y[train_mask].mean(axis=0)
        train_target_scale = y[train_mask].std(axis=0)
        train_target_scale[train_target_scale < 1e-8] = 1.0
        target_normalized = (y[test_mask] - train_target_mean) / train_target_scale
        mean_prediction = np.zeros_like(target_normalized)
        last_step = (HISTORY_STEPS - 1) * 21
        persistence_raw = x_all[test_mask][:, last_step + 2:last_step + 21]
        persistence_prediction = (persistence_raw - train_target_mean) / train_target_scale
        clusters = meta["episode_seed"][test_mask]
        report["splits"][split_name]["baselines"] = {
            "training_mean": _prediction_metrics(
                mean_prediction, target_normalized, train_target_scale, clusters,
                seed=20264216 + split_index * 10,
                bootstrap_replicates=bootstrap_replicates,
            ),
            "sensor_persistence": _prediction_metrics(
                persistence_prediction, target_normalized, train_target_scale, clusters,
                seed=20264217 + split_index * 10,
                bootstrap_replicates=bootstrap_replicates,
            ),
        }
        errors_by_name = {}
        channel_errors_by_name = {}
        for ablation_index, (name, modalities) in enumerate(INPUT_ABLATIONS.items()):
            cols = _selected_columns(modalities, HISTORY_STEPS)
            prediction, target, scales = _predict(
                x_all[train_mask][:, cols], y[train_mask],
                x_all[test_mask][:, cols], y[test_mask],
            )
            error = prediction - target
            squared_by_channel = error ** 2
            squared = np.mean(squared_by_channel, axis=1)
            normalized_rmse = float(np.sqrt(np.mean(squared)))
            raw_rmse = np.sqrt(np.mean((error * scales) ** 2, axis=0))
            cluster_ci = _cluster_ci(
                squared, meta["episode_seed"][test_mask],
                seed=20261216 + split_index * 100 + ablation_index,
                replicates=bootstrap_replicates,
            )
            report["splits"][split_name]["input_ablation_results"][name] = {
                "modalities": list(modalities),
                "normalized_rmse": normalized_rmse,
                "rmse_by_target_channel": {
                    target_name: float(value)
                    for target_name, value in zip(TARGET_NAMES, raw_rmse)
                },
                "uncertainty": cluster_ci,
            }
            errors_by_name[name] = (squared, meta["episode_seed"][test_mask])
            channel_errors_by_name[name] = squared_by_channel
        base, base_clusters = errors_by_name["command_plus_proprioception"]
        touch, touch_clusters = errors_by_name["command_proprioception_touch"]
        if not np.array_equal(base_clusters, touch_clusters):
            raise RuntimeError("Touch comparisons must use identical test clusters")
        report["touch_increment_over_command_proprioception"][split_name] = (
            _paired_touch_delta(
                base, touch, base_clusters, seed=20263216 + split_index,
                replicates=bootstrap_replicates,
            )
        )
        report["touch_increment_over_command_proprioception"][split_name][
            "future_touch_force_vector_channels"
        ] = _paired_touch_delta(
            np.mean(channel_errors_by_name["command_plus_proprioception"][:, 4:7], axis=1),
            np.mean(channel_errors_by_name["command_proprioception_touch"][:, 4:7], axis=1),
            base_clusters, seed=20265216 + split_index,
            replicates=bootstrap_replicates,
        )

    # One replicate seed block at the held-out gravity is permitted adaptation data.
    gravity_test = np.isclose(meta["gravity"], 3.71)
    support = gravity_test & (meta["replicate_id"] == 0)
    target_test = gravity_test & (meta["replicate_id"] != 0)
    train_adapted = ~gravity_test | support
    fewshot = {}
    for name in ("command_plus_proprioception",
                 "command_proprioception_touch", "all_permitted_inputs"):
        modalities = INPUT_ABLATIONS[name]
        cols = _selected_columns(modalities, HISTORY_STEPS)
        prediction, target, _ = _predict(
            x_all[train_adapted][:, cols], y[train_adapted],
            x_all[target_test][:, cols], y[target_test],
        )
        fewshot[name] = {
            "support_replicate_id": 0,
            "support_seed_blocks": int(len(np.unique(meta["episode_seed"][support]))),
            "evaluation_seed_blocks": int(len(np.unique(meta["episode_seed"][target_test]))),
            "normalized_rmse": float(np.sqrt(np.mean(np.mean((prediction - target) ** 2, axis=1)))),
        }
    report["few_shot_gravity_adaptation"] = {
        "heldout_gravity_m_s2": 3.71,
        "adaptation": "fit with one replicate seed block of permitted sensor data at held-out gravity",
        "results": fewshot,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    console_summary = {
        "experiment": report["experiment"],
        "sample_count": report["sample_count"],
        "episode_seed_clusters": report["episode_seed_clusters"],
        "splits": {
            split: {
                "train_samples": values["train_samples"],
                "test_samples": values["test_samples"],
                "normalized_rmse": {
                    name: round(result["normalized_rmse"], 4)
                    for name, result in values["input_ablation_results"].items()
                },
                "touch_increment_ci": report[
                    "touch_increment_over_command_proprioception"
                ][split]["rmse_reduction_95ci"],
            }
            for split, values in report["splits"].items()
        },
        "few_shot_gravity_adaptation": report["few_shot_gravity_adaptation"],
        "full_report": str(output),
    }
    print(json.dumps(console_summary, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("m2.5_benchmark.json"))
    parser.add_argument("--bootstrap-replicates", type=int, default=BOOTSTRAP_REPLICATES)
    args = parser.parse_args()
    run(args.data_dir, args.output, bootstrap_replicates=args.bootstrap_replicates)


if __name__ == "__main__":
    main()
