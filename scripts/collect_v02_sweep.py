"""Collect a crossed grid of controlled pusher/object interactions.

Sensor streams are learner inputs. Object state and physical parameters remain
in a separate evaluation archive. Split downstream benchmarks by condition_id,
never by randomly shuffled timesteps.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from itertools import product
from pathlib import Path

import numpy as np

# Load the sibling collector by file path so this script works both as a CLI
# (python scripts/collect_v02_sweep.py) and when imported by pytest.
_COLLECTOR_PATH = Path(__file__).resolve().with_name("collect_v02_controlled_pushes.py")
_SPEC = importlib.util.spec_from_file_location("collect_v02_controlled_pushes", _COLLECTOR_PATH)
_MODULE = importlib.util.module_from_spec(_SPEC)
assert _SPEC is not None and _SPEC.loader is not None
_SPEC.loader.exec_module(_MODULE)
collect = _MODULE.collect


def collect_sweep(
    masses: list[float],
    frictions: list[float],
    stiffnesses: list[float],
    damping: float = 20.0,
    cycles: int = 3,
) -> tuple[dict, dict, list[dict]]:
    if not masses or not frictions or not stiffnesses:
        raise ValueError("Each parameter grid must contain at least one value")

    sensor_parts: dict[str, list[np.ndarray]] = {
        "command": [], "pusher_position_velocity": [], "touch_force": [],
    }
    evaluation_parts: dict[str, list[np.ndarray]] = {
        "object_position": [], "object_velocity": [], "mass": [], "friction": [],
        "stiffness": [], "damping": [], "condition_id": [],
    }
    condition_reports = []

    for condition_id, (mass, friction, stiffness) in enumerate(
        product(masses, frictions, stiffnesses)
    ):
        sensors, evaluation = collect(
            cycles=cycles, mass=mass, friction=friction,
            stiffness=stiffness, damping=damping,
        )
        n = len(sensors["command"])
        for key, value in sensors.items():
            sensor_parts[key].append(value)
        for key in ("object_position", "object_velocity"):
            evaluation_parts[key].append(evaluation[key])
        for key in ("mass", "friction", "stiffness", "damping"):
            evaluation_parts[key].append(
                np.full((n, 1), float(evaluation[key][0]), dtype=np.float32)
            )
        evaluation_parts["condition_id"].append(
            np.full((n, 1), condition_id, dtype=np.int32)
        )
        displacement = float(np.linalg.norm(
            evaluation["object_position"][-1] - evaluation["object_position"][0]
        ))
        condition_reports.append({
            "condition_id": condition_id, "mass_kg": mass, "friction": friction,
            "stiffness": stiffness, "damping": damping, "steps": n,
            "contact_samples_above_0_01N": int((sensors["touch_force"] > 0.01).sum()),
            "maximum_touch_force_N": float(sensors["touch_force"].max()),
            "object_displacement_m": displacement,
        })

    return (
        {key: np.concatenate(parts, axis=0) for key, parts in sensor_parts.items()},
        {key: np.concatenate(parts, axis=0) for key, parts in evaluation_parts.items()},
        condition_reports,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("runs/v0.2-sweep"))
    parser.add_argument("--masses", type=float, nargs="+", default=[0.5, 1.0, 2.0])
    parser.add_argument("--frictions", type=float, nargs="+", default=[0.2, 0.8, 1.4])
    parser.add_argument("--stiffnesses", type=float, nargs="+", default=[750.0, 1500.0])
    parser.add_argument("--damping", type=float, default=20.0)
    parser.add_argument("--cycles", type=int, default=3)
    args = parser.parse_args()
    sensors, evaluation, conditions = collect_sweep(
        args.masses, args.frictions, args.stiffnesses, args.damping, args.cycles
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output_dir / "sensor_inputs.npz", **sensors)
    np.savez_compressed(args.output_dir / "evaluation_only.npz", **evaluation)
    report = {
        "condition_count": len(conditions), "total_steps": len(sensors["command"]),
        "sensor_archive": "sensor_inputs.npz", "evaluation_archive": "evaluation_only.npz",
        "split_warning": "Hold out complete condition_id values; never split random timesteps.",
        "conditions": conditions,
    }
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
