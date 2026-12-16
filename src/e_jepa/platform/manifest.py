"""Dependency-free core validation for world, robot, and benchmark manifests."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any


def _mapping(value: Any, label: str, issues: list[str]) -> dict:
    if not isinstance(value, dict):
        issues.append(f"{label}: expected an object")
        return {}
    return value


def _list(value: Any, label: str, issues: list[str], *, nonempty: bool = False) -> list:
    if not isinstance(value, list):
        issues.append(f"{label}: expected an array")
        return []
    if nonempty and not value:
        issues.append(f"{label}: must not be empty")
    return value


def _string(value: Any, label: str, issues: list[str]) -> str | None:
    if not isinstance(value, str) or not value.strip():
        issues.append(f"{label}: expected a non-empty string")
        return None
    return value


def _finite_number(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _positive_number(value: Any, label: str, issues: list[str]) -> None:
    if not _finite_number(value) or value <= 0:
        issues.append(f"{label}: expected a finite number greater than zero")


def _vector3(value: Any, label: str, issues: list[str]) -> None:
    if (
        not isinstance(value, list)
        or len(value) != 3
        or any(not _finite_number(component) for component in value)
    ):
        issues.append(f"{label}: expected three finite SI values")


def _choice(value: Any, allowed: set[str]) -> bool:
    return isinstance(value, str) and value in allowed


def _reference_exists(manifest_path: Path, reference: Any, label: str, issues: list[str]) -> None:
    if reference is None:
        return
    ref = _string(reference, label, issues)
    if ref is None:
        return
    if ref.startswith(("generated:", "asset://", "https://", "http://")):
        return
    candidate = Path(ref)
    if candidate.is_absolute():
        issues.append(f"{label}: use a project-relative path or a supported URI")
    elif not (manifest_path.parent / candidate).is_file():
        issues.append(f"{label}: referenced file does not exist: {ref}")


def _unique_ids(rows: list, label: str, field: str, issues: list[str]) -> None:
    values: set[str] = set()
    duplicates: set[str] = set()
    for index, row in enumerate(rows):
        item = _mapping(row, f"{label}[{index}]", issues)
        value = _string(item.get(field), f"{label}[{index}].{field}", issues)
        if value:
            if value in values:
                duplicates.add(value)
            values.add(value)
    for value in sorted(duplicates):
        issues.append(f"{label}: duplicate {field} {value!r}")


def _validate_world(path: Path, data: dict, issues: list[str]) -> None:
    fields = _mapping(data.get("fields"), "fields", issues)
    _vector3(fields.get("gravity_m_s2"), "fields.gravity_m_s2", issues)

    terrain = _mapping(data.get("terrain"), "terrain", issues)
    collision = _mapping(terrain.get("collision"), "terrain.collision", issues)
    _string(collision.get("kind"), "terrain.collision.kind", issues)
    material_id = _string(collision.get("material_id"), "terrain.collision.material_id", issues)
    _reference_exists(path, collision.get("asset"), "terrain.collision.asset", issues)
    _reference_exists(path, terrain.get("visual_asset"), "terrain.visual_asset", issues)

    materials = _list(data.get("materials"), "materials", issues, nonempty=True)
    _unique_ids(materials, "materials", "id", issues)
    material_ids = {
        row.get("id") for row in materials
        if isinstance(row, dict) and isinstance(row.get("id"), str)
    }
    if material_id and material_id not in material_ids:
        issues.append(f"terrain.collision.material_id: unknown material {material_id!r}")

    physics = _mapping(data.get("physics"), "physics", issues)
    _positive_number(physics.get("timestep_s"), "physics.timestep_s", issues)
    profiles = _list(physics.get("backend_profiles"), "physics.backend_profiles", issues, nonempty=True)
    _unique_ids(profiles, "physics.backend_profiles", "id", issues)
    for index, profile in enumerate(profiles):
        row = _mapping(profile, f"physics.backend_profiles[{index}]", issues)
        if not _choice(row.get("engine"), {"mujoco", "project_chrono", "isaac_sim", "custom"}):
            issues.append(f"physics.backend_profiles[{index}].engine: unsupported backend engine")
        if not _choice(row.get("availability"), {"implemented", "prototype", "planned"}):
            issues.append(f"physics.backend_profiles[{index}].availability: expected implemented, prototype, or planned")


def _validate_robot(path: Path, data: dict, issues: list[str]) -> None:
    source = _mapping(data.get("source"), "source", issues)
    _string(source.get("simulation_format"), "source.simulation_format", issues)
    _reference_exists(path, source.get("simulation_model"), "source.simulation_model", issues)

    cad = _mapping(data.get("cad"), "cad", issues)
    if not _choice(cad.get("status"), {"available", "partial", "not_available"}):
        issues.append("cad.status: expected available, partial, or not_available")
    cad_sources = _list(cad.get("source_files"), "cad.source_files", issues)
    for index, source_file in enumerate(cad_sources):
        row = _mapping(source_file, f"cad.source_files[{index}]", issues)
        if not _choice(row.get("format"), {"fcstd", "step", "iges", "stl", "obj", "ply", "dxf", "dwg"}):
            issues.append(f"cad.source_files[{index}].format: unsupported CAD format")
        _reference_exists(path, row.get("path"), f"cad.source_files[{index}].path", issues)
    _reference_exists(path, cad.get("assembly_file"), "cad.assembly_file", issues)

    actuators = _list(data.get("actuators"), "actuators", issues, nonempty=True)
    _unique_ids(actuators, "actuators", "id", issues)
    for index, actuator in enumerate(actuators):
        row = _mapping(actuator, f"actuators[{index}]", issues)
        _string(row.get("joint"), f"actuators[{index}].joint", issues)
        _string(row.get("control_mode"), f"actuators[{index}].control_mode", issues)
        for key in ("control_min", "control_max"):
            value = row.get(key)
            if not _finite_number(value):
                issues.append(f"actuators[{index}].{key}: expected a finite number")
        if all(_finite_number(row.get(k)) for k in ("control_min", "control_max")) and row["control_min"] >= row["control_max"]:
            issues.append(f"actuators[{index}]: control_min must be less than control_max")
        if not _choice(row.get("control_mode"), {"effort", "position", "velocity", "force", "custom"}):
            issues.append(f"actuators[{index}].control_mode: unsupported control mode")

    sensors = _list(data.get("sensors"), "sensors", issues, nonempty=True)
    _unique_ids(sensors, "sensors", "id", issues)
    for index, sensor in enumerate(sensors):
        row = _mapping(sensor, f"sensors[{index}]", issues)
        if not _choice(row.get("type"), {"joint_state", "imu", "force_torque", "touch", "camera", "depth_camera", "lidar", "audio", "power", "temperature", "custom"}):
            issues.append(f"sensors[{index}].type: unsupported sensor type")
        _string(row.get("mount_frame"), f"sensors[{index}].mount_frame", issues)
        _positive_number(row.get("rate_hz"), f"sensors[{index}].rate_hz", issues)
        channels = _list(row.get("channels"), f"sensors[{index}].channels", issues, nonempty=True)
        for channel_index, channel in enumerate(channels):
            _string(channel, f"sensors[{index}].channels[{channel_index}]", issues)


def _validate_benchmark(path: Path, data: dict, issues: list[str]) -> None:
    _reference_exists(path, data.get("world_manifest"), "world_manifest", issues)
    robot_paths = _list(data.get("robot_manifests"), "robot_manifests", issues, nonempty=True)
    for index, reference in enumerate(robot_paths):
        _reference_exists(path, reference, f"robot_manifests[{index}]", issues)

    tasks = _list(data.get("tasks"), "tasks", issues, nonempty=True)
    _unique_ids(tasks, "tasks", "id", issues)
    for index, task in enumerate(tasks):
        row = _mapping(task, f"tasks[{index}]", issues)
        _string(row.get("objective"), f"tasks[{index}].objective", issues)
        if not _choice(row.get("status"), {"planned", "implemented"}):
            issues.append(f"tasks[{index}].status: expected planned or implemented")

    seeds = _list(data.get("seeds"), "seeds", issues, nonempty=True)
    if any(isinstance(seed, bool) or not isinstance(seed, int) or seed < 0 for seed in seeds):
        issues.append("seeds: expected nonnegative integers")
    elif len(seeds) != len(set(seeds)):
        issues.append("seeds: values must be unique")

    splits = _mapping(data.get("splits"), "splits", issues)
    axes = _list(splits.get("holdout_axes"), "splits.holdout_axes", issues, nonempty=True)
    for index, axis in enumerate(axes):
        if not _choice(axis, {"world", "gravity", "terrain", "material", "robot_morphology", "action_seed"}):
            issues.append(f"splits.holdout_axes[{index}]: unsupported holdout axis")

    metrics = _list(data.get("metrics"), "metrics", issues, nonempty=True)
    _unique_ids(metrics, "metrics", "id", issues)
    for index, metric in enumerate(metrics):
        row = _mapping(metric, f"metrics[{index}]", issues)
        _string(row.get("unit"), f"metrics[{index}].unit", issues)
        if not _choice(row.get("direction"), {"minimize", "maximize", "target"}):
            issues.append(f"metrics[{index}].direction: expected minimize, maximize, or target")


def validate_manifest(path: str | Path) -> tuple[dict | None, list[str]]:
    """Load and validate core structure and file references for a manifest."""
    manifest_path = Path(path).expanduser().resolve()
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except OSError as exc:
        return None, [f"cannot read manifest: {exc}"]
    except json.JSONDecodeError as exc:
        return None, [f"invalid JSON at line {exc.lineno}, column {exc.colno}: {exc.msg}"]

    issues: list[str] = []
    if not isinstance(data, dict):
        return None, ["manifest root must be an object"]
    if data.get("manifest_version") != "0.1":
        issues.append("manifest_version: expected '0.1'")
    kind = data.get("kind")
    if not _choice(kind, {"world", "robot", "benchmark"}):
        issues.append("kind: expected world, robot, or benchmark")
    for key in ("id", "name"):
        _string(data.get(key), key, issues)
    status_values = {
        "world": {"design", "prototype", "supported"},
        "robot": {"design", "prototype", "supported"},
        "benchmark": {"draft", "prototype", "supported"},
    }
    if isinstance(kind, str) and kind in status_values and not _choice(data.get("status"), status_values[kind]):
        issues.append(f"status: unsupported status for {kind}")
    if data.get("units") != "SI":
        issues.append("units: version 0.1 requires SI")

    validators = {"world": _validate_world, "robot": _validate_robot, "benchmark": _validate_benchmark}
    validator = validators.get(kind) if isinstance(kind, str) else None
    if validator is not None:
        validator(manifest_path, data, issues)
    return data, issues
