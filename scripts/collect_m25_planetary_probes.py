"""Collect randomized, sensor-only probes across mechanical contexts.

The predictor may consume command, pusher proprioception, tactile force, and
IMU streams. Object state, parameters, gravity, and probe metadata are written
to a separate evaluation archive and are never used to build learner inputs.
"""
from __future__ import annotations

import argparse
import json
from itertools import product
from pathlib import Path

import mujoco
import numpy as np


MASS_LEVELS = (0.5, 1.0, 2.0)
FRICTION_LEVELS = (0.2, 0.8, 1.4)
STIFFNESS_LEVELS = (500.0, 1500.0, 3500.0)
PLANET_CONTEXTS = (
    {"name": "low_g", "gravity": 1.62, "ground_friction": 0.65},
    {"name": "mid_g", "gravity": 3.71, "ground_friction": 0.35},
    {"name": "high_g", "gravity": 9.81, "ground_friction": 1.0},
)
PROBE_DIRECTIONS_DEG = (0.0, 90.0, 45.0)
CONTACT_OFFSETS_M = (0.0, 0.035)
SIMULATION_TIMESTEP_S = 0.002


def _model_xml(mass: float, friction: float, stiffness: float,
               gravity: float, ground_friction: float, damping: float) -> str:
    return f"""<mujoco model="e_jepa_m25">
      <compiler angle="radian" autolimits="true"/>
      <option timestep="{SIMULATION_TIMESTEP_S}" integrator="implicitfast"
              gravity="0 0 -{gravity}"/>
      <default>
        <joint damping="0.2" armature="0.01"/>
        <geom friction="0.8 0.005 0.0001" solref="0.02 1"
              solimp="0.9 0.95 0.001" condim="3"/>
      </default>
      <worldbody>
        <light pos="0 0 3" dir="0 0 -1"/>
        <geom name="floor" type="plane" size="3 3 0.1"
              friction="{ground_friction} 0.005 0.0001"/>
        <body name="object" pos="0 0 0">
          <freejoint name="object_free"/>
          <geom name="object_geom" type="box" pos="0 0 0.09"
                size="0.10 0.10 0.09" mass="{mass}"
                friction="{friction} 0.005 0.0001"
                solref="-{stiffness} -{damping}"/>
        </body>
        <body name="pusher" pos="0 0 0.09">
          <inertial pos="0 0 0" mass="0.5" diaginertia="0.001 0.001 0.001"/>
          <joint name="pusher_x" type="slide" axis="1 0 0"
                 range="-1.2 1.2" damping="0.2"/>
          <joint name="pusher_y" type="slide" axis="0 1 0"
                 range="-1.2 1.2" damping="0.2"/>
          <site name="pusher_imu_site" pos="0 0 0" size="0.005"/>
          <body name="tactile_carriage">
            <joint name="pad_x" type="slide" axis="1 0 0" range="-0.03 0.03"
                   stiffness="250" damping="2"/>
            <joint name="pad_y" type="slide" axis="0 1 0" range="-0.03 0.03"
                   stiffness="250" damping="2"/>
            <joint name="pad_z" type="slide" axis="0 0 1" range="-0.02 0.02"
                   stiffness="250" damping="2"/>
            <geom name="pusher_geom" type="box" size="0.035 0.035 0.07"
                  mass="0.5" solref="-{stiffness} -{damping}"/>
          </body>
        </body>
      </worldbody>
      <actuator>
        <position name="pusher_x_position" joint="pusher_x" kp="350" kv="25"
                  ctrlrange="-1.2 1.2"/>
        <position name="pusher_y_position" joint="pusher_y" kp="350" kv="25"
                  ctrlrange="-1.2 1.2"/>
      </actuator>
      <sensor>
        <accelerometer name="pusher_accel" site="pusher_imu_site"/>
        <gyro name="pusher_gyro" site="pusher_imu_site"/>
      </sensor>
    </mujoco>"""


def _id(model, kind, name: str) -> int:
    value = int(mujoco.mj_name2id(model, kind, name))
    if value < 0:
        raise ValueError(f"MuJoCo model is missing {name!r}")
    return value


def _episode_targets(rng: np.random.Generator, start: np.ndarray,
                     direction: np.ndarray, tangent: np.ndarray):
    """Yield piecewise-linear commands with independently varied timing/depth."""
    # One long randomized stroke guarantees a contact opportunity; subsequent
    # waypoints vary depth, approach/retract timing, pauses, and lateral drift.
    progress = [float(rng.uniform(0.42, 0.48))]
    progress.extend(float(x) for x in rng.uniform(-0.04, 0.46, size=3))
    progress.append(0.0)
    previous = start.copy()
    for waypoint_index, amount in enumerate(progress):
        lateral = float(rng.uniform(-0.022, 0.022))
        target = start + amount * direction + lateral * tangent
        duration = int(rng.integers(35, 81)) if waypoint_index == 0 else int(rng.integers(14, 61))
        for step in range(duration):
            fraction = (step + 1) / duration
            yield previous + fraction * (target - previous)
        previous = target
        pause = int(rng.integers(0, 13))
        for _ in range(pause):
            yield target.copy()


def run_episode(model, parameters: dict, seed: int, episode_id: int,
                condition_id: int, replicate_id: int, probe_id: int,
                direction_deg: float, contact_offset_m: float):
    """Run one fresh reset; return policy-visible and evaluation-only streams."""
    rng = np.random.default_rng(seed)
    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)
    x_joint = _id(model, mujoco.mjtObj.mjOBJ_JOINT, "pusher_x")
    y_joint = _id(model, mujoco.mjtObj.mjOBJ_JOINT, "pusher_y")
    xq, yq = int(model.jnt_qposadr[x_joint]), int(model.jnt_qposadr[y_joint])
    xv, yv = int(model.jnt_dofadr[x_joint]), int(model.jnt_dofadr[y_joint])
    object_joint = _id(model, mujoco.mjtObj.mjOBJ_JOINT, "object_free")
    oq = int(model.jnt_qposadr[object_joint])
    object_body = _id(model, mujoco.mjtObj.mjOBJ_BODY, "object")
    accel_sensor = _id(model, mujoco.mjtObj.mjOBJ_SENSOR, "pusher_accel")
    gyro_sensor = _id(model, mujoco.mjtObj.mjOBJ_SENSOR, "pusher_gyro")
    pad_qpos = np.asarray([
        int(model.jnt_qposadr[_id(model, mujoco.mjtObj.mjOBJ_JOINT, name)])
        for name in ("pad_x", "pad_y", "pad_z")
    ])
    pad_qvel = np.asarray([
        int(model.jnt_dofadr[_id(model, mujoco.mjtObj.mjOBJ_JOINT, name)])
        for name in ("pad_x", "pad_y", "pad_z")
    ])
    sensor_slices = {}
    for name, sensor_id in (("imu_acceleration", accel_sensor),
                            ("imu_angular_velocity", gyro_sensor)):
        start_adr = int(model.sensor_adr[sensor_id])
        width = int(model.sensor_dim[sensor_id])
        sensor_slices[name] = slice(start_adr, start_adr + width)

    theta = np.deg2rad(direction_deg)
    direction = np.asarray([np.cos(theta), np.sin(theta)], dtype=np.float64)
    tangent = np.asarray([-direction[1], direction[0]], dtype=np.float64)
    object_xy = rng.uniform(-0.006, 0.006, size=2)
    start = object_xy - 0.43 * direction + contact_offset_m * tangent
    data.qpos[oq:oq + 3] = [object_xy[0], object_xy[1], 0.0]
    data.qpos[xq], data.qpos[yq] = start
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    command, proprio, touch, deflection, deflection_velocity = [], [], [], [], []
    imu_accel, imu_gyro = [], []
    object_position, object_velocity = [], []
    for target in _episode_targets(rng, start, direction, tangent):
        data.ctrl[:] = target
        mujoco.mj_step(model, data)
        command.append(target.copy())
        proprio.append([data.qpos[xq], data.qpos[yq], data.qvel[xv], data.qvel[yv]])
        sensor_data = data.sensordata
        pad_position = data.qpos[pad_qpos].copy()
        pad_velocity = data.qvel[pad_qvel].copy()
        deflection.append(pad_position)
        deflection_velocity.append(pad_velocity)
        # A compliant three-axis pad exposes local deformation and a
        # spring-damper force estimate, matching the M0 tactile interface.
        touch.append(250.0 * pad_position + 2.0 * pad_velocity)
        imu_accel.append(sensor_data[sensor_slices["imu_acceleration"]].copy())
        imu_gyro.append(sensor_data[sensor_slices["imu_angular_velocity"]].copy())
        object_position.append(data.xpos[object_body, :2].copy())
        object_velocity.append(data.cvel[object_body, 3:5].copy())

    count = len(command)
    sensor_stream = {
        "command": np.asarray(command, dtype=np.float32),
        "pusher_position_velocity": np.asarray(proprio, dtype=np.float32),
        "touch_force": np.asarray(touch, dtype=np.float32),
        "tactile_pad_deflection": np.asarray(deflection, dtype=np.float32),
        "tactile_pad_deflection_velocity": np.asarray(deflection_velocity, dtype=np.float32),
        "imu_acceleration": np.asarray(imu_accel, dtype=np.float32),
        "imu_angular_velocity": np.asarray(imu_gyro, dtype=np.float32),
    }
    evaluation = {
        "object_position": np.asarray(object_position, dtype=np.float32),
        "object_velocity": np.asarray(object_velocity, dtype=np.float32),
        "mass": np.full((count, 1), parameters["mass"], dtype=np.float32),
        "friction": np.full((count, 1), parameters["friction"], dtype=np.float32),
        "stiffness": np.full((count, 1), parameters["stiffness"], dtype=np.float32),
        "gravity": np.full((count, 1), parameters["gravity"], dtype=np.float32),
        "ground_friction": np.full((count, 1), parameters["ground_friction"], dtype=np.float32),
        "context_id": np.full((count, 1), parameters["context_id"], dtype=np.int32),
        "condition_id": np.full((count, 1), condition_id, dtype=np.int32),
        "probe_id": np.full((count, 1), probe_id, dtype=np.int32),
        "probe_direction_deg": np.full((count, 1), direction_deg, dtype=np.float32),
        "contact_offset_m": np.full((count, 1), contact_offset_m, dtype=np.float32),
        "episode_id": np.full((count, 1), episode_id, dtype=np.int32),
        "episode_seed": np.full((count, 1), seed, dtype=np.int64),
        "replicate_id": np.full((count, 1), replicate_id, dtype=np.int32),
    }
    summary = {
        "episode_id": episode_id,
        "condition_id": condition_id,
        "probe_id": probe_id,
        "episode_seed": seed,
        "replicate_id": replicate_id,
        "steps": count,
        "touch_samples_above_0_01N": int(
            (np.linalg.norm(sensor_stream["touch_force"], axis=1) > 0.01).sum()
        ),
        "maximum_touch_force_N": float(np.linalg.norm(
            sensor_stream["touch_force"], axis=1
        ).max()),
        "object_displacement_m": float(np.linalg.norm(
            evaluation["object_position"][-1] - evaluation["object_position"][0]
        )),
    }
    return sensor_stream, evaluation, summary


def collect_sweep(output_dir: Path, *, episodes_per_condition: int = 5,
                  base_seed: int = 17000, masses=MASS_LEVELS,
                  frictions=FRICTION_LEVELS, stiffnesses=STIFFNESS_LEVELS,
                  contexts=PLANET_CONTEXTS,
                  directions=PROBE_DIRECTIONS_DEG,
                  contact_offsets=CONTACT_OFFSETS_M):
    if episodes_per_condition < 2:
        raise ValueError("At least two independent replicate seeds are required")
    sensor_parts: dict[str, list[np.ndarray]] = {}
    evaluation_parts: dict[str, list[np.ndarray]] = {}
    summaries = []
    condition_rows = []
    episode_id = 0
    probe_conditions = list(product(directions, contact_offsets))

    for context_id, context in enumerate(contexts):
        for mass, friction, stiffness in product(masses, frictions, stiffnesses):
            condition_id = len(condition_rows)
            parameters = {
                "mass": float(mass), "friction": float(friction),
                "stiffness": float(stiffness), "gravity": float(context["gravity"]),
                "ground_friction": float(context["ground_friction"]),
                "context_id": context_id,
            }
            model = mujoco.MjModel.from_xml_string(_model_xml(
                mass, friction, stiffness, context["gravity"],
                context["ground_friction"], damping=20.0,
            ))
            condition_rows.append({"condition_id": condition_id, **parameters,
                                   "context_name": context["name"]})
            for probe_id, (direction_deg, contact_offset) in enumerate(probe_conditions):
                for replicate_id in range(episodes_per_condition):
                    # The exact same randomized motor trace is replayed across
                    # physics conditions for a probe/replicate block.
                    seed = int(base_seed + probe_id * 1000 + replicate_id * 37)
                    sensors, evaluation, summary = run_episode(
                        model, parameters, seed, episode_id, condition_id,
                        replicate_id, probe_id, float(direction_deg),
                        float(contact_offset),
                    )
                    for key, value in sensors.items():
                        sensor_parts.setdefault(key, []).append(value)
                    for key, value in evaluation.items():
                        evaluation_parts.setdefault(key, []).append(value)
                    summaries.append(summary)
                    episode_id += 1
            model = None

    sensors = {key: np.concatenate(parts, axis=0)
               for key, parts in sensor_parts.items()}
    evaluation = {key: np.concatenate(parts, axis=0)
                  for key, parts in evaluation_parts.items()}
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_dir / "sensor_inputs.npz", **sensors)
    np.savez_compressed(output_dir / "evaluation_only.npz", **evaluation)
    report = {
        "experiment": "M2.5 randomized sensorimotor probes",
        "learner_input_archive": "sensor_inputs.npz",
        "evaluation_only_archive": "evaluation_only.npz",
        "episode_count": episode_id,
        "condition_count": len(condition_rows),
        "episodes_per_probe_condition": episodes_per_condition,
        "probe_conditions": [
            {"probe_id": i, "direction_deg": float(d), "contact_offset_m": float(o)}
            for i, (d, o) in enumerate(probe_conditions)
        ],
        "physics_conditions": condition_rows,
        "seed_design": (
            "Matched randomized motor traces across physics conditions within each "
            "probe/replicate block; bootstrap units must preserve episode_seed blocks."
        ),
        "input_restriction": (
            "No object state, object/condition identity, physical parameters, gravity, "
            "or probe metadata in sensor_inputs.npz."
        ),
    }
    (output_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items()
                      if key not in {"physics_conditions"}}, indent=2))
    return sensors, evaluation, summaries


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("runs/m2.5-planetary"))
    parser.add_argument("--episodes-per-condition", type=int, default=5)
    parser.add_argument("--base-seed", type=int, default=17000)
    args = parser.parse_args()
    collect_sweep(args.output_dir, episodes_per_condition=args.episodes_per_condition,
                  base_seed=args.base_seed)


if __name__ == "__main__":
    main()
