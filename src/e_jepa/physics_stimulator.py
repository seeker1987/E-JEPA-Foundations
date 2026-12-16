"""Law-grounded stimuli for first-person robot physics experiments.

This reduced-order model covers low-speed Newtonian translation on a level
surface: actuator force, gravity, unilateral compliant contact, and Coulomb
friction. It generates action/sensor traces; hidden simulator state is returned
separately for evaluation. It is an experiment generator, not a universal
multi-physics engine.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
import math

import numpy as np


@dataclass(frozen=True)
class PhysicsWorld:
    """One candidate world, with SI units and physically meaningful bounds."""

    object_mass_kg: float = 1.0
    surface_friction: float = 0.6
    gravity_m_s2: float = 9.81
    contact_stiffness_N_m: float = 1500.0
    contact_damping_N_s_m: float = 20.0
    robot_mass_kg: float = 0.5
    robot_damping_N_s_m: float = 0.2
    robot_radius_m: float = 0.05
    object_radius_m: float = 0.10

    def __post_init__(self):
        fields = (
            "object_mass_kg", "surface_friction", "gravity_m_s2",
            "contact_stiffness_N_m", "contact_damping_N_s_m",
            "robot_mass_kg", "robot_damping_N_s_m",
            "robot_radius_m", "object_radius_m",
        )
        if not all(np.isfinite(getattr(self, name)) for name in fields):
            raise ValueError("world parameters must be finite")
        positive = (
            "object_mass_kg", "contact_stiffness_N_m", "robot_mass_kg",
            "robot_radius_m", "object_radius_m",
        )
        for name in positive:
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.surface_friction < 0 or self.gravity_m_s2 < 0 or self.contact_damping_N_s_m < 0:
            raise ValueError("friction, gravity, and contact damping must be nonnegative")
        if self.robot_damping_N_s_m < 0:
            raise ValueError("robot damping must be nonnegative")


@dataclass(frozen=True)
class PhysicsStimulus:
    """A robot effort waveform and the laws it is intended to excite."""

    name: str
    law_targets: tuple[str, ...]
    force_command_N: np.ndarray
    timestep_s: float

    def __post_init__(self):
        command = np.asarray(self.force_command_N, dtype=np.float64)
        if command.ndim != 1 or command.size == 0 or not np.isfinite(command).all():
            raise ValueError("force_command_N must be a nonempty finite 1D array")
        if not np.isfinite(self.timestep_s) or self.timestep_s <= 0:
            raise ValueError("timestep_s must be finite and positive")
        object.__setattr__(self, "force_command_N", command)


@dataclass(frozen=True)
class StimulusScore:
    """Predicted sensor separation and safety for one candidate stimulus."""

    name: str
    law_targets: tuple[str, ...]
    expected_sensor_separation: float
    safe: bool
    maximum_touch_force_N: float
    maximum_speed_m_s: float
    maximum_travel_m: float


def _segments(timestep_s: float, segments: tuple[tuple[float, float], ...]) -> np.ndarray:
    chunks = [
        np.full(max(1, int(round(duration_s / timestep_s))), force_N, dtype=np.float64)
        for force_N, duration_s in segments
    ]
    return np.concatenate(chunks)


def standard_physics_stimuli(timestep_s: float = 0.002) -> tuple[PhysicsStimulus, ...]:
    """Return repeatable probes for gravity, inertia, friction, and compliance.

    The profiles are bounded force commands. Each begins with the robot pad at
    contact, so the suite can compare material response without spending most
    of every episode on an approach trajectory.
    """
    if not np.isfinite(timestep_s) or timestep_s <= 0:
        raise ValueError("timestep_s must be finite and positive")
    profiles = (
        (
            "gravity_reference", ("gravity", "inertial_frame"),
            ((0.0, 0.6),),
        ),
        (
            "impulse_and_coast", ("inertia", "momentum", "dissipation"),
            ((12.0, 0.10), (0.0, 0.65)),
        ),
        (
            "friction_threshold_sweep", ("friction", "inertia", "gravity"),
            ((2.0, 0.12), (6.0, 0.12), (12.0, 0.12), (24.0, 0.12), (0.0, 0.35)),
        ),
        (
            "compliance_rate_reversal", ("contact", "stiffness", "damping"),
            ((20.0, 0.08), (8.0, 0.10), (0.0, 0.10), (-6.0, 0.10), (0.0, 0.35)),
        ),
        (
            "surface_direction_reversal", ("friction", "slip", "contact"),
            ((16.0, 0.22), (-16.0, 0.22), (0.0, 0.30)),
        ),
    )
    return tuple(
        PhysicsStimulus(name, laws, _segments(timestep_s, segments), timestep_s)
        for name, laws, segments in profiles
    )


def simulate_stimulus(
    world: PhysicsWorld,
    stimulus: PhysicsStimulus,
    *,
    initial_robot_position_m: float | None = None,
    initial_object_position_m: float = 0.0,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Simulate one first-person probe and return sensors, then hidden truth.

    The robot and object move along one horizontal axis. The robot command is
    applied force in newtons. Contact is a unilateral Kelvin-Voigt element;
    the object's surface interaction uses a static/kinetic Coulomb-friction
    approximation with normal force ``mass * gravity``. Integration is
    semi-implicit Euler. The ideal IMU reports x acceleration and the fixed
    sensor-frame gravity component; it omits orientation and sensor noise.
    """
    if stimulus.timestep_s <= 0:
        raise ValueError("stimulus timestep must be positive")
    if not math.isfinite(initial_object_position_m):
        raise ValueError("initial_object_position_m must be finite")
    if initial_robot_position_m is not None and not math.isfinite(initial_robot_position_m):
        raise ValueError("initial_robot_position_m must be finite")
    dt = stimulus.timestep_s
    robot_x = (
        -world.robot_radius_m - world.object_radius_m
        if initial_robot_position_m is None
        else float(initial_robot_position_m)
    )
    object_x = float(initial_object_position_m)
    robot_v = object_v = 0.0
    sensor_rows: list[list[float]] = []
    truth_rows: list[list[float]] = []
    friction_limit = world.surface_friction * world.object_mass_kg * world.gravity_m_s2

    for command in stimulus.force_command_N:
        overlap = max(
            0.0,
            robot_x + world.robot_radius_m - (object_x - world.object_radius_m),
        )
        relative_velocity = robot_v - object_v
        contact_force = max(
            0.0,
            world.contact_stiffness_N_m * overlap
            + world.contact_damping_N_s_m * relative_velocity,
        )

        if abs(object_v) < 1e-5 and contact_force <= friction_limit:
            surface_force = -contact_force
        elif abs(object_v) >= 1e-5:
            surface_force = -friction_limit * math.copysign(1.0, object_v)
        else:
            surface_force = -friction_limit * math.copysign(1.0, contact_force)

        robot_acceleration = (
            command - contact_force - world.robot_damping_N_s_m * robot_v
        ) / world.robot_mass_kg
        object_acceleration = (contact_force + surface_force) / world.object_mass_kg

        # Semi-implicit Euler is stable for this bounded stiffness/timestep range.
        robot_v += robot_acceleration * dt
        object_v += object_acceleration * dt
        robot_x += robot_v * dt
        object_x += object_v * dt

        sensor_rows.append([
            float(command), robot_x, robot_v, contact_force,
            robot_acceleration, world.gravity_m_s2,
        ])
        truth_rows.append([
            object_x, object_v, overlap, surface_force, relative_velocity,
        ])

    sensors = np.asarray(sensor_rows, dtype=np.float32)
    truth = np.asarray(truth_rows, dtype=np.float32)
    sensor_stream = {
        "command_force_N": sensors[:, 0:1],
        "robot_position_velocity": sensors[:, 1:3],
        "touch_force_N": sensors[:, 3:4],
        "imu_specific_force_m_s2": sensors[:, 4:6],
    }
    evaluation_only = {
        "object_position_velocity": truth[:, 0:2],
        "contact_overlap_m": truth[:, 2:3],
        "surface_friction_force_N": truth[:, 3:4],
        "contact_relative_velocity_m_s": truth[:, 4:5],
        "object_mass_kg": np.full((len(truth), 1), world.object_mass_kg, dtype=np.float32),
        "surface_friction": np.full((len(truth), 1), world.surface_friction, dtype=np.float32),
        "gravity_m_s2": np.full((len(truth), 1), world.gravity_m_s2, dtype=np.float32),
        "contact_stiffness_N_m": np.full((len(truth), 1), world.contact_stiffness_N_m, dtype=np.float32),
        "contact_damping_N_s_m": np.full((len(truth), 1), world.contact_damping_N_s_m, dtype=np.float32),
    }
    return sensor_stream, evaluation_only


def rank_stimuli(
    stimuli: tuple[PhysicsStimulus, ...] | list[PhysicsStimulus],
    candidate_worlds: tuple[PhysicsWorld, ...] | list[PhysicsWorld],
    *,
    sensor_scales: tuple[float, ...] = (1.0, 0.02, 0.2, 2.0, 2.0, 2.0),
    max_touch_force_N: float = 80.0,
    max_speed_m_s: float = 4.0,
    max_travel_m: float = 1.0,
) -> list[StimulusScore]:
    """Rank probes by how differently candidate laws predict first-person data.

    This is a simple model-ensemble design heuristic, not a Bayesian posterior.
    The world hypotheses belong to the stimulator; their parameters are not
    returned as predictor inputs or targets. Unsafe candidates are ranked last.
    """
    if len(candidate_worlds) < 2:
        raise ValueError("at least two candidate worlds are required")
    scale = np.asarray(sensor_scales, dtype=np.float64)
    if scale.shape != (6,) or not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError("sensor_scales must contain six positive values")
    limits = (max_touch_force_N, max_speed_m_s, max_travel_m)
    if not all(np.isfinite(limit) and limit > 0 for limit in limits):
        raise ValueError("all safety limits must be finite and positive")

    scores = []
    for stimulus in stimuli:
        predicted: list[np.ndarray] = []
        peak_force = peak_speed = peak_travel = 0.0
        for world in candidate_worlds:
            sensors, _ = simulate_stimulus(world, stimulus)
            trace = np.concatenate([
                sensors["command_force_N"],
                sensors["robot_position_velocity"],
                sensors["touch_force_N"],
                sensors["imu_specific_force_m_s2"],
            ], axis=1)
            predicted.append(trace.astype(np.float64))
            peak_force = max(peak_force, float(np.max(sensors["touch_force_N"])))
            peak_speed = max(peak_speed, float(np.max(np.abs(
                sensors["robot_position_velocity"][:, 1]
            ))))
            initial_x = -world.robot_radius_m - world.object_radius_m
            peak_travel = max(peak_travel, float(np.max(np.abs(
                sensors["robot_position_velocity"][:, 0] - initial_x
            ))))

        pairwise = [
            float(np.sqrt(np.mean(((a - b) / scale) ** 2)))
            for a, b in combinations(predicted, 2)
        ]
        safe = (
            peak_force <= max_touch_force_N
            and peak_speed <= max_speed_m_s
            and peak_travel <= max_travel_m
        )
        scores.append(StimulusScore(
            name=stimulus.name,
            law_targets=stimulus.law_targets,
            expected_sensor_separation=float(np.mean(pairwise)),
            safe=safe,
            maximum_touch_force_N=peak_force,
            maximum_speed_m_s=peak_speed,
            maximum_travel_m=peak_travel,
        ))
    return sorted(
        scores,
        key=lambda row: (row.safe, row.expected_sensor_separation),
        reverse=True,
    )
