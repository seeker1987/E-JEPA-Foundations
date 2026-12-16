"""MuJoCo M0 environment for the E-JEPA/RSM developmental prototype.

The policy-facing observation contains only proprioception, inertial sensing,
local touch and an efference copy of the motor command. Object parameters and
identity are available only through the explicit evaluation API.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import xml.etree.ElementTree as ET

import numpy as np

try:
    import mujoco
except ImportError as exc:  # pragma: no cover - exercised on missing optional install
    mujoco = None
    _MUJOCO_IMPORT_ERROR = exc
else:
    _MUJOCO_IMPORT_ERROR = None


LEG_NAMES = ("front_left", "front_right", "rear_left", "rear_right")
JOINT_NAMES = tuple(
    name
    for leg in LEG_NAMES
    for name in (f"hip_{leg}", f"knee_{leg}")
)
TOUCH_NAMES = ("touch_torso", *(f"touch_{leg}" for leg in LEG_NAMES))
PAD_AXES = ("x", "y", "z")
TACTILE_JOINT_NAMES = tuple(
    f"pad_{axis}_{leg}" for leg in LEG_NAMES for axis in PAD_AXES
)
TACTILE_PAD_STIFFNESS = 250.0
TACTILE_PAD_DAMPING = 2.0
ACTION_SIZE = len(JOINT_NAMES)


@dataclass(frozen=True)
class ObjectParameters:
    """Episode-level object properties; never included in policy observations."""

    object_id: int
    shape: str
    mass: float
    friction: float
    stiffness: float
    damping: float
    size: tuple[float, ...]
    colour: tuple[float, float, float, float]


class RSMEnvironment:
    """Small articulated body and randomized 3-D contact environment.

    This is a lightweight Gymnasium-style API without a Gymnasium dependency:
    ``reset(seed) -> (observation, info)`` and
    ``step(action) -> (observation, reward, terminated, truncated, info)``.
    M0 has no task reward, so reward is always zero.
    """

    def __init__(
        self,
        *,
        timestep: float = 0.002,
        frame_skip: int = 5,
        max_episode_steps: int = 1_000,
        object_count: int = 5,
        randomize_objects: bool = True,
    ) -> None:
        if mujoco is None:
            raise ImportError(
                "MuJoCo is required. Install with `pip install 'mujoco>=3.1'`."
            ) from _MUJOCO_IMPORT_ERROR
        if timestep <= 0 or frame_skip < 1 or max_episode_steps < 1:
            raise ValueError("timestep, frame_skip and max_episode_steps must be positive")
        if object_count < 0 or object_count > 10:
            raise ValueError("object_count must be between 0 and 10")
        self.timestep = float(timestep)
        self.frame_skip = int(frame_skip)
        self.max_episode_steps = int(max_episode_steps)
        self.object_count = int(object_count)
        self.randomize_objects = bool(randomize_objects)
        self.np_random = np.random.default_rng()
        self.model = None
        self.data = None
        self.steps = 0
        self.last_action = np.zeros(ACTION_SIZE, dtype=np.float64)
        self.object_parameters: list[ObjectParameters] = []
        self._joint_qpos_addresses: list[int] = []
        self._joint_qvel_addresses: list[int] = []
        self._pad_qpos_addresses: list[int] = []
        self._pad_qvel_addresses: list[int] = []
        self._sensor_slices: dict[str, slice] = {}
        self._actuator_ids: list[int] = []

    def _sample_objects(self) -> list[ObjectParameters]:
        objects: list[ObjectParameters] = []
        shapes = ("box", "sphere", "cylinder")
        palette = np.asarray(
            [
                [0.75, 0.30, 0.22, 1.0],
                [0.20, 0.48, 0.72, 1.0],
                [0.72, 0.62, 0.20, 1.0],
                [0.32, 0.65, 0.42, 1.0],
                [0.62, 0.38, 0.70, 1.0],
            ],
            dtype=np.float64,
        )
        for index in range(self.object_count):
            shape = str(self.np_random.choice(shapes))
            if shape == "box":
                size = tuple(self.np_random.uniform(0.07, 0.14, size=3))
            elif shape == "sphere":
                size = (float(self.np_random.uniform(0.08, 0.15)),)
            else:
                size = (
                    float(self.np_random.uniform(0.07, 0.13)),
                    float(self.np_random.uniform(0.08, 0.16)),
                )
            if self.randomize_objects:
                mass = float(np.exp(self.np_random.uniform(np.log(0.15), np.log(8.0))))
                friction = float(np.exp(self.np_random.uniform(np.log(0.15), np.log(2.0))))
                stiffness = float(np.exp(self.np_random.uniform(np.log(300.0), np.log(5_000.0))))
                damping = float(np.exp(self.np_random.uniform(np.log(5.0), np.log(80.0))))
            else:
                mass, friction, stiffness, damping = 1.0, 0.8, 1_000.0, 20.0
            # Shape, colour and physical parameters are sampled independently.
            colour = tuple(float(x) for x in palette[int(self.np_random.integers(0, len(palette)))])
            objects.append(
                ObjectParameters(index, shape, mass, friction, stiffness, damping, size, colour)
            )
        return objects

    @staticmethod
    def _add_geom(parent: ET.Element, **attributes: Any) -> ET.Element:
        return ET.SubElement(parent, "geom", {key: str(value) for key, value in attributes.items()})

    def _build_xml(self) -> str:
        root = ET.Element("mujoco", {"model": "e_jepa_m0"})
        ET.SubElement(root, "compiler", {"angle": "radian", "autolimits": "true"})
        ET.SubElement(
            root,
            "option",
            {
                "timestep": str(self.timestep),
                "integrator": "implicitfast",
                "gravity": "0 0 -9.81",
                "cone": "elliptic",
            },
        )
        default = ET.SubElement(root, "default")
        ET.SubElement(
            default,
            "joint",
            {"damping": "0.25", "armature": "0.01", "limited": "true"},
        )
        ET.SubElement(
            default,
            "geom",
            {
                "friction": "0.8 0.005 0.0001",
                "solref": "0.02 1",
                "solimp": "0.9 0.95 0.001",
                "condim": "3",
            },
        )
        ET.SubElement(default, "motor", {"ctrllimited": "true", "ctrlrange": "-1 1"})

        world = ET.SubElement(root, "worldbody")
        ET.SubElement(world, "light", {"pos": "0 0 4", "dir": "0 0 -1"})
        self._add_geom(
            world,
            name="floor",
            type="plane",
            size="2.5 2.5 0.1",
            rgba="0.72 0.72 0.70 1",
            friction="1.0 0.01 0.001",
        )
        # Static boundary walls keep objects inside the experimental arena.
        wall_specs = (
            ("wall_x_pos", "2.45 0 0.25", "0.05 2.5 0.25"),
            ("wall_x_neg", "-2.45 0 0.25", "0.05 2.5 0.25"),
            ("wall_y_pos", "0 2.45 0.25", "2.5 0.05 0.25"),
            ("wall_y_neg", "0 -2.45 0.25", "2.5 0.05 0.25"),
        )
        for name, pos, size in wall_specs:
            self._add_geom(world, name=name, type="box", pos=pos, size=size, rgba="0.45 0.45 0.45 1")

        torso = ET.SubElement(world, "body", {"name": "torso", "pos": "0 0 0.48"})
        ET.SubElement(torso, "freejoint", {"name": "root"})
        self._add_geom(torso, name="torso_geom", type="ellipsoid", size="0.20 0.15 0.09", mass="1.4", rgba="0.25 0.28 0.31 1")
        ET.SubElement(torso, "site", {"name": "imu_site", "pos": "0 0 0", "size": "0.01"})
        # A broad torso site provides the second, independently addressable
        # tactile perspective for controlled self-touch experiments.
        ET.SubElement(torso, "site", {
            "name": "torso_touch_site", "type": "box",
            "pos": "0 0 0", "size": "0.19 0.14 0.085"
        })

        leg_positions = {
            "front_left": (0.13, 0.11),
            "front_right": (0.13, -0.11),
            "rear_left": (-0.13, 0.11),
            "rear_right": (-0.13, -0.11),
        }
        for leg, (x, y) in leg_positions.items():
            upper = ET.SubElement(torso, "body", {"name": f"upper_{leg}", "pos": f"{x} {y} 0"})
            ET.SubElement(upper, "joint", {"name": f"hip_{leg}", "type": "hinge", "axis": "0 1 0", "range": "-0.9 0.9"})
            self._add_geom(upper, name=f"upper_geom_{leg}", type="capsule", fromto="0 0 0 0 0 -0.18", size="0.035", mass="0.16")
            lower = ET.SubElement(upper, "body", {"name": f"lower_{leg}", "pos": "0 0 -0.18"})
            ET.SubElement(lower, "joint", {"name": f"knee_{leg}", "type": "hinge", "axis": "0 1 0", "range": "-1.4 1.4"})
            self._add_geom(lower, name=f"lower_geom_{leg}", type="capsule", fromto="0 0 0 0 0 -0.18", size="0.027", mass="0.12")
            foot = ET.SubElement(lower, "body", {"name": f"foot_{leg}", "pos": "0 0 -0.18"})
            # Three orthogonal slide joints share one sensor body so its
            # mass/inertia is physically defined by the tactile-pad geom.
            pad = ET.SubElement(foot, "body", {"name": f"pad_{leg}"})
            for axis, axis_vector in zip(PAD_AXES, ("1 0 0", "0 1 0", "0 0 1")):
                ET.SubElement(pad, "joint", {
                    "name": f"pad_{axis}_{leg}", "type": "slide",
                    "axis": axis_vector, "range": "-0.02 0.02",
                    "limited": "true",
                    "stiffness": str(TACTILE_PAD_STIFFNESS),
                    "damping": str(TACTILE_PAD_DAMPING),
                })
            self._add_geom(
                pad, name=f"foot_geom_{leg}", type="sphere",
                size="0.045", mass="0.08", friction="1.2 0.01 0.001"
            )
            ET.SubElement(pad, "site", {
                "name": f"pad_{leg}", "type": "box", "size": "0.05 0.05 0.05"
            })

        # Movable objects are placed around the agent, with enough clearance at reset.
        positions = (
            # First four objects sit within reach of the forward/rear leg sweep.
            (0.52, 0.11), (0.52, -0.11), (-0.52, 0.11), (-0.52, -0.11),
            (0.0, 0.62), (0.0, -0.62), (1.15, 0.45), (1.15, -0.45),
            (-1.15, 0.45), (-1.15, -0.45),
        )
        for obj in self.object_parameters:
            px, py = positions[obj.object_id]
            body = ET.SubElement(world, "body", {"name": f"object_{obj.object_id}", "pos": f"{px} {py} 0.2"})
            ET.SubElement(body, "freejoint", {"name": f"object_free_{obj.object_id}"})
            if obj.shape == "box":
                size = " ".join(f"{v:.6f}" for v in obj.size)
            elif obj.shape == "sphere":
                size = f"{obj.size[0]:.6f}"
            else:
                size = f"{obj.size[0]:.6f} {obj.size[1]:.6f}"
            self._add_geom(
                body,
                name=f"object_geom_{obj.object_id}",
                type=obj.shape,
                size=size,
                mass=f"{obj.mass:.8f}",
                friction=f"{obj.friction:.6f} 0.005 0.0001",
                # MuJoCo direct-format solref encodes contact stiffness and damping.
                solref=f"-{obj.stiffness:.6f} -{obj.damping:.6f}",
                solimp="0.9 0.95 0.001",
                rgba=" ".join(f"{v:.5f}" for v in obj.colour),
            )

        actuator = ET.SubElement(root, "actuator")
        for joint_name in JOINT_NAMES:
            ET.SubElement(actuator, "motor", {"name": f"motor_{joint_name}", "joint": joint_name, "gear": "5"})

        sensor = ET.SubElement(root, "sensor")
        ET.SubElement(sensor, "accelerometer", {"name": "imu_accel", "site": "imu_site"})
        ET.SubElement(sensor, "gyro", {"name": "imu_gyro", "site": "imu_site"})
        ET.SubElement(sensor, "touch", {"name": "touch_torso", "site": "torso_touch_site"})
        for leg in LEG_NAMES:
            ET.SubElement(sensor, "touch", {"name": f"touch_{leg}", "site": f"pad_{leg}"})
        return ET.tostring(root, encoding="unicode")

    def _cache_addresses(self) -> None:
        self._joint_qpos_addresses = []
        self._joint_qvel_addresses = []
        for name in JOINT_NAMES:
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            self._joint_qpos_addresses.append(int(self.model.jnt_qposadr[jid]))
            self._joint_qvel_addresses.append(int(self.model.jnt_dofadr[jid]))
        self._pad_qpos_addresses = []
        self._pad_qvel_addresses = []
        for name in TACTILE_JOINT_NAMES:
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            self._pad_qpos_addresses.append(int(self.model.jnt_qposadr[jid]))
            self._pad_qvel_addresses.append(int(self.model.jnt_dofadr[jid]))
        self._sensor_slices = {}
        for name in ("imu_accel", "imu_gyro", *TOUCH_NAMES):
            sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, name)
            start = int(self.model.sensor_adr[sid])
            width = int(self.model.sensor_dim[sid])
            self._sensor_slices[name] = slice(start, start + width)
        self._actuator_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"motor_{name}")
            for name in JOINT_NAMES
        ]

    def reset(self, seed: int | None = None) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        if seed is not None:
            self.np_random = np.random.default_rng(seed)
        self.steps = 0
        self.last_action = np.zeros(ACTION_SIZE, dtype=np.float64)
        self.object_parameters = self._sample_objects()
        xml = self._build_xml()
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        self._cache_addresses()
        mujoco.mj_resetData(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)
        info = {
            "seed": seed,
            "episode_step": self.steps,
            "simulator": "MuJoCo",
            "simulator_version": getattr(mujoco, "__version__", "unknown"),
            "domain_randomization": {
                "object_count": self.object_count,
                "mass_kg": [0.15, 8.0] if self.randomize_objects else [1.0, 1.0],
                "friction": [0.15, 2.0] if self.randomize_objects else [0.8, 0.8],
                "contact_stiffness_parameter": [300.0, 5000.0] if self.randomize_objects else [1000.0, 1000.0],
                "contact_damping_parameter": [5.0, 80.0] if self.randomize_objects else [20.0, 20.0],
                "shapes": ["box", "sphere", "cylinder"],
                "shape_colour_sampled_independently": True,
            },
        }
        return self._observation(), info

    def _observation(self) -> dict[str, np.ndarray]:
        if self.data is None:
            raise RuntimeError("call reset() before requesting observations")
        qpos = np.asarray([self.data.qpos[i] for i in self._joint_qpos_addresses], dtype=np.float32)
        qvel = np.asarray([self.data.qvel[i] for i in self._joint_qvel_addresses], dtype=np.float32)
        sensors = self.data.sensordata
        touch = np.asarray(
            [sensors[self._sensor_slices[name]].copy() for name in TOUCH_NAMES], dtype=np.float32
        ).reshape(len(TOUCH_NAMES))
        pad_deflection = np.asarray(
            [self.data.qpos[i] for i in self._pad_qpos_addresses],
            dtype=np.float32,
        ).reshape(len(LEG_NAMES), len(PAD_AXES))
        pad_deflection_velocity = np.asarray(
            [self.data.qvel[i] for i in self._pad_qvel_addresses],
            dtype=np.float32,
        ).reshape(len(LEG_NAMES), len(PAD_AXES))
        # Calibrated quasi-static estimate from the pad's spring-damper model.
        # Dynamic inertial effects are not included; use as a sensor estimate,
        # not as exact simulator contact-force ground truth.
        pad_force_estimate = (
            TACTILE_PAD_STIFFNESS * pad_deflection
            + TACTILE_PAD_DAMPING * pad_deflection_velocity
        ).astype(np.float32)
        return {
            "proprioception": np.concatenate([qpos, qvel]).astype(np.float32),
            "imu_acceleration": sensors[self._sensor_slices["imu_accel"]].astype(np.float32).copy(),
            "imu_angular_velocity": sensors[self._sensor_slices["imu_gyro"]].astype(np.float32).copy(),
            "touch_force": touch,
            "sensor_time": np.asarray([self.data.time], dtype=np.float64),
            "tactile_pad_deflection": pad_deflection,
            "tactile_pad_deflection_velocity": pad_deflection_velocity,
            "tactile_pad_force_estimate": pad_force_estimate,
            "efference_copy": self.last_action.astype(np.float32).copy(),
        }

    def step(
        self, action: np.ndarray | list[float] | tuple[float, ...]
    ) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        if self.data is None:
            raise RuntimeError("call reset() before step()")
        command = np.asarray(action, dtype=np.float64)
        if command.shape != (ACTION_SIZE,):
            raise ValueError(f"action must have shape ({ACTION_SIZE},), got {command.shape}")
        if not np.isfinite(command).all():
            raise ValueError("action must contain only finite values")
        self.last_action = np.clip(command, -1.0, 1.0)
        self.data.ctrl[:] = self.last_action
        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)
        self.steps += 1
        observation = self._observation()
        info = {
            "episode_step": self.steps,
            "actuator_output": self.data.actuator_force[self._actuator_ids].astype(np.float32).copy(),
        }
        truncated = self.steps >= self.max_episode_steps
        return observation, 0.0, False, truncated, info

    def get_evaluation_state(self) -> dict[str, Any]:
        """Return simulator ground truth for evaluation only; never feed to a policy."""
        if self.data is None:
            raise RuntimeError("call reset() before requesting evaluation state")
        object_states = []
        for obj in self.object_parameters:
            body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"object_{obj.object_id}")
            object_states.append(
                {
                    "parameters": obj,
                    "position": self.data.xpos[body_id].copy(),
                    "orientation": self.data.xquat[body_id].copy(),
                }
            )
        return {"time": float(self.data.time), "objects": object_states}

    def get_evaluation_object_contact_mask(self) -> np.ndarray:
        """Return per-pad object-contact labels for evaluation only.

        The labels are computed from MuJoCo's internal contact table and must
        never be used as policy observations, training masks or pair labels.
        Floor and wall contacts are excluded.
        """
        if self.data is None or self.model is None:
            raise RuntimeError("call reset() before requesting evaluation contacts")
        pad_geom_ids = [
            mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_GEOM, f"foot_geom_{leg}"
            )
            for leg in LEG_NAMES
        ]
        object_geom_ids = {
            mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_GEOM,
                f"object_geom_{obj.object_id}",
            )
            for obj in self.object_parameters
        }
        labels = np.zeros(len(LEG_NAMES), dtype=bool)
        for index in range(self.data.ncon):
            contact = self.data.contact[index]
            pair = {int(contact.geom1), int(contact.geom2)}
            if not pair.intersection(object_geom_ids):
                continue
            for pad_index, pad_geom_id in enumerate(pad_geom_ids):
                if pad_geom_id in pair:
                    labels[pad_index] = True
        return labels

    def close(self) -> None:
        self.model = None
        self.data = None


__all__ = ["RSMEnvironment", "ObjectParameters", "ACTION_SIZE", "JOINT_NAMES", "LEG_NAMES"]
