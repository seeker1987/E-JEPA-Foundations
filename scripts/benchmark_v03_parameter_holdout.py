"""Leave-one-physical-parameter-level-out outcome prediction benchmark."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from benchmark_v03_outcomes import make_samples, ridge_fit_predict, regression_metrics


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

    report = {
        "split": "leave one physical parameter value out; all conditions at that value held out",
        "warning": "One pilot dataset with two episodes per condition; time samples are autocorrelated.",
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
                x, y, condition = make_samples(sensor, evaluation, horizon)
                test = np.isin(condition, list(test_conditions))
                train = np.isin(condition, list(train_conditions))
                pred = ridge_fit_predict(x[train], y[train], x[test], alpha=10.0)
                report["parameters"][parameter][str(held_value)]["horizons"][str(horizon)] = {
                    "samples_train": int(train.sum()),
                    "samples_test": int(test.sum()),
                    "zero_baseline": regression_metrics(y[test], np.zeros_like(y[test])),
                    "ridge_sensor_history": regression_metrics(y[test], pred),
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
