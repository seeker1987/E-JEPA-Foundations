"""Generate a law-grounded first-person physics stimulus dataset."""
from __future__ import annotations

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np

from e_jepa.physics_stimulator import (
    PhysicsWorld,
    rank_stimuli,
    simulate_stimulus,
    standard_physics_stimuli,
)


MASS_LEVELS_KG = (0.5, 1.0, 2.0)
FRICTION_LEVELS = (0.2, 0.8, 1.4)
GRAVITY_LEVELS_M_S2 = (0.0, 1.62, 3.71, 9.81)
STIFFNESS_LEVELS_N_M = (500.0, 1500.0, 3500.0)
DAMPING_LEVELS_N_S_M = (5.0, 20.0, 80.0)


def _world_grid() -> list[PhysicsWorld]:
    return [
        PhysicsWorld(
            object_mass_kg=mass,
            surface_friction=friction,
            gravity_m_s2=gravity,
            contact_stiffness_N_m=stiffness,
            contact_damping_N_s_m=damping,
        )
        for mass, friction, gravity, stiffness, damping in product(
            MASS_LEVELS_KG, FRICTION_LEVELS, GRAVITY_LEVELS_M_S2,
            STIFFNESS_LEVELS_N_M, DAMPING_LEVELS_N_S_M,
        )
    ]


def collect_dataset(output_dir: Path, *, replicates: int = 1, base_seed: int = 31000,
                    timestep_s: float = 0.002) -> dict:
    """Collect a fully crossed world grid; keep labels out of sensor archive."""
    if replicates < 1:
        raise ValueError("replicates must be at least one")
    worlds = _world_grid()
    stimuli = standard_physics_stimuli(timestep_s)
    sensor_parts: dict[str, list[np.ndarray]] = {}
    truth_parts: dict[str, list[np.ndarray]] = {}
    episode_offsets = []
    episode_rows = []
    offset = 0
    episode_id = 0

    for world_id, world in enumerate(worlds):
        for stimulus_id, stimulus in enumerate(stimuli):
            for replicate_id in range(replicates):
                seed = base_seed + world_id * 10007 + stimulus_id * 101 + replicate_id
                rng = np.random.default_rng(seed)
                object_x = float(rng.uniform(-0.003, 0.003))
                initial_gap_jitter = float(rng.uniform(-0.001, 0.001))
                robot_x = (
                    object_x - world.robot_radius_m - world.object_radius_m
                    + initial_gap_jitter
                )
                sensors, truth = simulate_stimulus(
                    world, stimulus, initial_robot_position_m=robot_x,
                    initial_object_position_m=object_x,
                )
                length = len(stimulus.force_command_N)
                for key, value in sensors.items():
                    sensor_parts.setdefault(key, []).append(value)
                for key, value in truth.items():
                    truth_parts.setdefault(key, []).append(value)
                for key, value in (
                    ("episode_id", episode_id),
                    ("world_id", world_id),
                    ("stimulus_id", stimulus_id),
                    ("replicate_id", replicate_id),
                    ("seed", seed),
                ):
                    truth_parts.setdefault(key, []).append(
                        np.full((length, 1), value, dtype=np.int64)
                    )
                episode_offsets.append([offset, offset + length])
                episode_rows.append({
                    "episode_id": episode_id,
                    "world_id": world_id,
                    "stimulus_id": stimulus_id,
                    "stimulus_name": stimulus.name,
                    "replicate_id": replicate_id,
                    "seed": seed,
                    "steps": length,
                    "initial_robot_position_m": robot_x,
                    "initial_object_position_m": object_x,
                })
                episode_id += 1
                offset += length

    output_dir.mkdir(parents=True, exist_ok=True)
    sensor_archive = {key: np.concatenate(value) for key, value in sensor_parts.items()}
    truth_archive = {key: np.concatenate(value) for key, value in truth_parts.items()}
    np.savez_compressed(output_dir / "sensor_inputs.npz", **sensor_archive)
    np.savez_compressed(
        output_dir / "evaluation_only.npz",
        **truth_archive,
        episode_offsets=np.asarray(episode_offsets, dtype=np.int64),
    )

    nominal = PhysicsWorld()
    contrast_worlds = [
        PhysicsWorld(object_mass_kg=mass) for mass in (0.5, 2.0)
    ] + [
        PhysicsWorld(surface_friction=friction) for friction in (0.2, 1.4)
    ] + [
        PhysicsWorld(gravity_m_s2=gravity) for gravity in (0.0, 9.81)
    ] + [
        PhysicsWorld(contact_stiffness_N_m=value) for value in (500.0, 3500.0)
    ] + [
        PhysicsWorld(contact_damping_N_s_m=value) for value in (5.0, 80.0)
    ]
    ranking = rank_stimuli(stimuli, [nominal, *contrast_worlds])
    report = {
        "name": "law-grounded first-person physics stimuli",
        "coverage": [
            "Newtonian translational dynamics",
            "inertial response to applied force",
            "gravity-dependent normal force",
            "unilateral spring-damper contact",
            "static and kinetic Coulomb friction",
        ],
        "not_implemented": [
            "rotation and articulated multibody dynamics",
            "granular and fluid dynamics",
            "thermal, chemical, and electromagnetic effects",
            "relativistic and quantum regimes",
            "orientation-dependent noisy IMU and actuator calibration",
        ],
        "integration": "semi-implicit Euler",
        "timestep_s": timestep_s,
        "world_count": len(worlds),
        "stimulus_count": len(stimuli),
        "replicates_per_world_stimulus": replicates,
        "episode_count": episode_id,
        "sample_count": offset,
        "sensor_fields": sorted(sensor_archive),
        "hidden_evaluation_fields": sorted(truth_archive),
        "stimuli": [
            {
                "name": stimulus.name,
                "law_targets": stimulus.law_targets,
                "duration_s": len(stimulus.force_command_N) * timestep_s,
                "max_abs_force_N": float(np.max(np.abs(stimulus.force_command_N))),
            }
            for stimulus in stimuli
        ],
        "candidate_world_probe_ranking": [score.__dict__ for score in ranking],
        "episodes": episode_rows,
        "random_seed": base_seed,
        "sensor_boundary": (
            "Only commands and robot position/velocity, tactile force, and IMU "
            "specific force are in sensor_inputs.npz. Object state, world "
            "parameters, stimulus IDs, and episode metadata are in the separate "
            "evaluation_only.npz archive."
        ),
    }
    (output_dir / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--replicates", type=int, default=1)
    parser.add_argument("--base-seed", type=int, default=31000)
    parser.add_argument("--timestep", type=float, default=0.002)
    args = parser.parse_args()
    report = collect_dataset(
        args.output_dir,
        replicates=args.replicates,
        base_seed=args.base_seed,
        timestep_s=args.timestep,
    )
    print(json.dumps({
        "output_dir": str(args.output_dir),
        "world_count": report["world_count"],
        "episode_count": report["episode_count"],
        "sample_count": report["sample_count"],
        "recommended_probe": report["candidate_world_probe_ranking"][0]["name"],
    }, indent=2))


if __name__ == "__main__":
    main()
