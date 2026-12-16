"""Portable ExoStudio project creation and storage."""
from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
from typing import Any


PROJECT_SUFFIX = ".exostudio"
LEGACY_PROJECT_SUFFIX = ".prfproj"


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


@dataclass
class Project:
    project_file: Path
    document: dict[str, Any]
    world: dict[str, Any]
    robot: dict[str, Any]
    benchmark: dict[str, Any]

    @property
    def root(self) -> Path:
        return self.project_file.parent

    @property
    def world_path(self) -> Path:
        return self.root / self.document["world_manifest"]

    @property
    def robot_path(self) -> Path:
        return self.root / self.document["robot_manifest"]

    @property
    def benchmark_path(self) -> Path:
        return self.root / self.document["benchmark_manifest"]

    @property
    def model_path(self) -> Path | None:
        source = self.robot.get("source", {})
        model = source.get("simulation_model")
        if not isinstance(model, str) or model.startswith(("asset://", "generated:")):
            return None
        path = Path(model)
        return path if path.is_absolute() else self.robot_path.parent / path

    def save(self) -> None:
        _write_json(self.project_file, self.document)
        _write_json(self.world_path, self.world)
        _write_json(self.robot_path, self.robot)
        _write_json(self.benchmark_path, self.benchmark)


def create_project(path: str | Path, name: str = "Mars Scout Project") -> Project:
    target = Path(path).expanduser()
    if target.suffix in {PROJECT_SUFFIX, LEGACY_PROJECT_SUFFIX}:
        root = target.with_suffix("")
        project_file = root / target.name
    else:
        root = target
        project_file = root / f"{root.name}{PROJECT_SUFFIX}"
    if project_file.exists():
        raise FileExistsError(f"Project already exists: {project_file}")
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f"Refusing to create a project in a non-empty folder: {root}")
    root.mkdir(parents=True, exist_ok=True)
    assets = root / "assets"
    assets.mkdir(exist_ok=True)

    default_model = files("e_jepa").joinpath("assets/default_hexapod.xml")
    with default_model.open("rb") as source, (assets / "hexapod_scout.xml").open("wb") as destination:
        shutil.copyfileobj(source, destination)

    world = {
        "manifest_version": "0.1", "kind": "world", "id": "mars_crater_demo",
        "name": "Mars Crater Demo", "description": "Seeded low-gravity terrain preview.",
        "status": "prototype", "units": "SI",
        "frame": {"handedness": "right", "up_axis": "Z"},
        "fields": {"gravity_m_s2": [0.0, 0.0, -3.71], "linear_drag_kg_s": 0.0,
                   "flow_velocity_m_s": [0.0, 0.0, 0.0]},
        "terrain": {"visual_asset": None,
                    "collision": {"kind": "rocks", "asset": None,
                                  "material_id": "loose_regolith", "generator": "seeded_boulders",
                                  "parameters": {"seed": 4301, "rock_count": 12,
                                                 "radius_range_m": [0.08, 0.24]}}},
        "materials": [{"id": "loose_regolith", "model": "rigid_coulomb_preview",
                       "friction_static": 0.85, "friction_kinetic": 0.65,
                       "parameters": {"calibration_status": "illustrative_only"}}],
        "physics": {"timestep_s": 0.002, "backend_profiles": [
            {"id": "mujoco_baseline", "engine": "mujoco", "availability": "implemented",
             "contact_model": "MuJoCo rigid contact; seeded spheres for obstacle rocks"}]},
        "rendering": {"backend": "native", "camera": "orbit", "style": "exostudio_dark"},
    }

    robot = {
        "manifest_version": "0.1", "kind": "robot", "id": "hexapod_scout",
        "name": "Hexapod Scout", "description": "Editable 3D robot template with named actions and sensors.",
        "status": "prototype", "units": "SI",
        "source": {"simulation_format": "mjcf", "simulation_model": "assets/hexapod_scout.xml",
                   "model_version": "exostudio-template-0.1"},
        "cad": {"status": "not_available", "source_files": [], "assembly_file": None,
                "geometry_units": "m", "collision_mesh_policy": "MJCF collision geometry"},
        "actuators": [], "sensors": [],
        "rendering": {"camera": "top_camera", "visual_source": "simulation_model"},
    }

    # The example robot manifest is the canonical named action/sensor inventory.
    example_robot = Path(__file__).resolve().parents[3] / "examples/platform/robots/hexapod_scout.json"
    if example_robot.is_file():
        sample = json.loads(example_robot.read_text(encoding="utf-8"))
        robot["actuators"] = sample["actuators"]
        robot["sensors"] = sample["sensors"]
    else:
        import xml.etree.ElementTree as ET
        xml_root = ET.parse(assets / "hexapod_scout.xml").getroot()
        robot["actuators"] = [
            {"id": item.get("name"), "joint": item.get("joint"), "control_mode": "effort",
             "control_min": float(item.get("ctrlrange", "-1 1").split()[0]),
             "control_max": float(item.get("ctrlrange", "-1 1").split()[1])}
            for item in xml_root.findall("./actuator/*")
        ]
        robot["sensors"] = [
            {"id": item.get("name"), "type": "custom", "mount_frame": "body_imu",
             "rate_hz": 500.0, "channels": [item.get("name")]}
            for item in xml_root.findall("./sensor/*")
        ]

    benchmark = {
        "manifest_version": "0.1", "kind": "benchmark", "id": "mars_mobility_draft",
        "name": "Mars Scout Mobility — Draft", "units": "SI", "status": "draft",
        "description": "Mission design exists; scoring runner is not yet implemented.",
        "world_manifest": "world.json", "robot_manifests": ["robot.json"],
        "tasks": [{"id": "rocky_surface_traverse", "status": "planned",
                   "objective": "Traverse seeded rocks without a tip event."}],
        "seeds": [4301, 4302, 4303],
        "splits": {"holdout_axes": ["terrain", "material", "gravity"]},
        "metrics": [{"id": "elapsed_time", "unit": "s", "direction": "minimize"},
                    {"id": "peak_contact_force", "unit": "N", "direction": "minimize"}],
    }
    document = {"project_version": "0.1", "name": name, "world_manifest": "world.json",
                "robot_manifest": "robot.json", "benchmark_manifest": "benchmark.json"}
    project = Project(project_file, document, world, robot, benchmark)
    project.save()
    return project


def open_project(path: str | Path) -> Project:
    target = Path(path).expanduser()
    if target.is_dir():
        project_files = sorted((*target.glob(f"*{PROJECT_SUFFIX}"), *target.glob(f"*{LEGACY_PROJECT_SUFFIX}")))
        if not project_files:
            raise FileNotFoundError(f"No ExoStudio project file found in {target}")
        target = project_files[0]
    if not target.is_file():
        raise FileNotFoundError(target)
    document = json.loads(target.read_text(encoding="utf-8"))
    required = ("world_manifest", "robot_manifest", "benchmark_manifest")
    if any(not isinstance(document.get(key), str) for key in required):
        raise ValueError("This is not an ExoStudio project file (manifest paths are missing).")
    root = target.parent
    world = json.loads((root / document["world_manifest"]).read_text(encoding="utf-8"))
    robot = json.loads((root / document["robot_manifest"]).read_text(encoding="utf-8"))
    benchmark = json.loads((root / document["benchmark_manifest"]).read_text(encoding="utf-8"))
    return Project(target, document, world, robot, benchmark)
