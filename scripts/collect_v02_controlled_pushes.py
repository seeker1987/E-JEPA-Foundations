"""Collect controlled pusher-object interaction episodes in a minimal MuJoCo rig.

This fixture isolates action -> contact resistance -> object motion. Its
observable archive excludes object pose and physical-property ground truth.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np


def _model_xml(mass: float, friction: float, stiffness: float, damping: float) -> str:
    return f"""<mujoco model="e_jepa_controlled_probe">
      <compiler angle="radian" autolimits="true"/>
      <option timestep="0.002" integrator="implicitfast" gravity="0 0 -9.81"/>
      <default>
        <joint damping="0.2" armature="0.01"/>
        <geom friction="0.8 0.005 0.0001" solref="0.02 1" solimp="0.9 0.95 0.001" condim="3"/>
      </default>
      <worldbody>
        <light pos="0 0 3" dir="0 0 -1"/>
        <geom name="floor" type="plane" size="2 1 0.1"/>
        <body name="pusher" pos="-0.45 0 0.10">
          <joint name="pusher_slide" type="slide" axis="1 0 0" range="0 0.85"/>
          <geom name="pusher_geom" type="box" size="0.08 0.14 0.10" mass="0.5"/>
          <site name="pusher_touch_site" type="box" size="0.079 0.139 0.099"/>
        </body>
        <body name="object" pos="0.12 0 0.09">
          <freejoint name="object_free"/>
          <geom name="object_geom" type="box" size="0.09 0.09 0.09"
                mass="{mass}" friction="{friction} 0.005 0.0001"
                solref="-{stiffness} -{damping}"/>
        </body>
      </worldbody>
      <actuator>
        <position name="pusher_position" joint="pusher_slide"
                  kp="350" kv="25" ctrlrange="0 0.85"/>
      </actuator>
      <sensor>
        <touch name="pusher_touch" site="pusher_touch_site"/>
      </sensor>
    </mujoco>"""


def collect(seed: int = 2028, cycles: int = 3, mass: float = 1.0,
            friction: float = 0.8, stiffness: float = 1500.0,
            damping: float = 20.0) -> tuple[dict, dict]:
    if cycles < 1 or mass <= 0 or friction <= 0 or stiffness <= 0 or damping < 0:
        raise ValueError("cycles, mass, friction and stiffness must be positive; damping non-negative")
    model = mujoco.MjModel.from_xml_string(_model_xml(mass, friction, stiffness, damping))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    pusher_joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "pusher_slide")
    pusher_qpos = int(model.jnt_qposadr[pusher_joint])
    pusher_dof = int(model.jnt_dofadr[pusher_joint])
    object_joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "object_free")
    object_qpos = int(model.jnt_qposadr[object_joint])
    object_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "object")
    object_dof = int(model.jnt_dofadr[object_joint])
    touch_sensor = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "pusher_touch")
    touch_adr = int(model.sensor_adr[touch_sensor])

    commands, pusher_state, touch, object_position, object_velocity = [], [], [], [], []
    # Each cycle approaches, holds under load, then retracts.
    schedule = [(0.02, 100), (0.72, 180), (0.72, 80), (0.02, 140)]
    for _ in range(cycles):
        for target, count in schedule:
            for _ in range(count):
                data.ctrl[0] = target
                mujoco.mj_step(model, data)
                commands.append([target])
                pusher_state.append([data.qpos[pusher_qpos], data.qvel[pusher_dof]])
                touch.append([data.sensordata[touch_adr]])
                object_position.append(data.xpos[object_body].copy())
                object_velocity.append(data.qvel[object_dof:object_dof + 3].copy())

    sensor_archive = {
        "command": np.asarray(commands, dtype=np.float32),
        "pusher_position_velocity": np.asarray(pusher_state, dtype=np.float32),
        "touch_force": np.asarray(touch, dtype=np.float32),
    }
    evaluation_archive = {
        "object_position": np.asarray(object_position, dtype=np.float32),
        "object_velocity": np.asarray(object_velocity, dtype=np.float32),
        "mass": np.asarray([mass], dtype=np.float32),
        "friction": np.asarray([friction], dtype=np.float32),
        "stiffness": np.asarray([stiffness], dtype=np.float32),
        "damping": np.asarray([damping], dtype=np.float32),
    }
    return sensor_archive, evaluation_archive


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("runs/v0.2-controlled"))
    parser.add_argument("--seed", type=int, default=2028)
    parser.add_argument("--cycles", type=int, default=3)
    parser.add_argument("--mass", type=float, default=1.0)
    parser.add_argument("--friction", type=float, default=0.8)
    parser.add_argument("--stiffness", type=float, default=1500.0)
    parser.add_argument("--damping", type=float, default=20.0)
    args = parser.parse_args()
    sensors, evaluation = collect(args.seed, args.cycles, args.mass, args.friction,
                                  args.stiffness, args.damping)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output_dir / "sensor_inputs.npz", **sensors)
    np.savez_compressed(args.output_dir / "evaluation_only.npz", **evaluation)
    displacement = np.linalg.norm(evaluation["object_position"][-1] -
                                  evaluation["object_position"][0])
    report = {
        "steps": len(sensors["command"]),
        "touch_samples_above_0_01N": int((sensors["touch_force"] > 0.01).sum()),
        "maximum_touch_force_N": float(sensors["touch_force"].max()),
        "object_displacement_m": float(displacement),
        "sensor_archive": "sensor_inputs.npz",
        "evaluation_archive": "evaluation_only.npz",
        "note": "Fixture-level controlled probing; not yet the quadruped's learned probing policy.",
    }
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
