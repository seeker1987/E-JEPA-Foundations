"""Compile a versioned world manifest into the current MuJoCo 3D baseline."""
from __future__ import annotations

import random
import xml.etree.ElementTree as ET
from pathlib import Path

from e_jepa.embodied_3d import Embodied3D, WorldFields


def world_fields(world: dict) -> WorldFields:
    fields = world.get("fields", {})
    gravity = tuple(float(value) for value in fields.get("gravity_m_s2", (0.0, 0.0, -9.81)))
    gradient = fields.get("gravity_gradient_s2", ((0.0, 0.0, 0.0),) * 3)
    drag = float(fields.get("linear_drag_kg_s", 0.0))
    flow = tuple(float(value) for value in fields.get("flow_velocity_m_s", (0.0, 0.0, 0.0)))
    return WorldFields(gravity_m_s2=gravity,
                       gravity_gradient_s2=tuple(tuple(float(v) for v in row) for row in gradient),
                       linear_drag_kg_s=drag,
                       flow_velocity_m_s=flow)


def _asset_files(model_path: Path) -> dict[str, bytes]:
    """Collect only referenced MJCF file assets for from_xml_string()."""
    root = ET.parse(model_path).getroot()
    assets: dict[str, bytes] = {}
    for element in root.iter():
        relative = element.get("file")
        if not relative:
            continue
        source = (model_path.parent / relative).resolve()
        if not source.is_file():
            continue
        key = Path(relative).as_posix()
        assets[key] = source.read_bytes()
    return assets


def compile_world_xml(model_path: str | Path, world: dict) -> tuple[str, dict[str, bytes]]:
    """Add declared gravity/timestep and deterministic rock collisions to MJCF.

    The manifest's rock preview uses simple rigid spheres in this baseline.
    It is not a granular-soil or sinkage solver.
    """
    source = Path(model_path).expanduser().resolve()
    try:
        tree = ET.parse(source)
    except (OSError, ET.ParseError) as exc:
        raise ValueError(f"Could not read MJCF model: {exc}") from exc
    root = tree.getroot()
    fields = world.get("fields", {})
    gravity = fields.get("gravity_m_s2", [0.0, 0.0, -9.81])
    if len(gravity) != 3:
        raise ValueError("fields.gravity_m_s2 must have three components")
    option = root.find("option")
    if option is None:
        option = ET.SubElement(root, "option")
    option.set("gravity", " ".join(str(float(value)) for value in gravity))
    physics = world.get("physics", {})
    if "timestep_s" in physics:
        option.set("timestep", str(float(physics["timestep_s"])))

    terrain = world.get("terrain", {})
    collision = terrain.get("collision", {})
    parameters = collision.get("parameters", {})
    rock_count = max(0, min(250, int(parameters.get("rock_count", 0))))
    seed = int(parameters.get("seed", 0))
    radius_range = parameters.get("radius_range_m", [0.08, 0.24])
    if len(radius_range) != 2:
        raise ValueError("terrain rock radius_range_m must have two values")
    min_radius, max_radius = (float(radius_range[0]), float(radius_range[1]))
    if min_radius <= 0 or max_radius < min_radius:
        raise ValueError("terrain rock radii must be positive and ordered")
    materials = world.get("materials") or [{}]
    material_id = collision.get("material_id")
    material = next((row for row in materials if row.get("id") == material_id), materials[0])
    mu = float(material.get("friction_kinetic", 0.65))

    worldbody = root.find("worldbody")
    if worldbody is None:
        raise ValueError("MJCF model must define a worldbody")
    planes = [geom for geom in worldbody.findall("geom") if geom.get("type") == "plane"]
    if not planes:
        planes.append(ET.SubElement(worldbody, "geom", {
            "name": "foundry_ground", "type": "plane", "size": "50 50 0.1",
            "pos": "0 0 0", "condim": "3", "solref": "0.02 1",
            "solimp": "0.9 0.95 0.001",
        }))
    for plane in planes:
        plane.set("friction", f"{mu:.4f} 0.01 0.001")
        plane.set("condim", "3")
    for geom in list(worldbody.findall("geom")):
        if geom.get("name", "").startswith("foundry_rock_"):
            worldbody.remove(geom)
    rng = random.Random(seed)
    placed: list[tuple[float, float, float]] = []
    for index in range(rock_count):
        candidate = None
        for _attempt in range(80):
            radius = rng.uniform(min_radius, max_radius)
            # Keep the initial 0.6 m around the robot free for a deterministic reset.
            x = rng.choice((-1.0, 1.0)) * rng.uniform(0.75, 3.8)
            y = rng.uniform(-3.7, 3.7)
            if all((x - px) ** 2 + (y - py) ** 2 >= (radius + pr + 0.04) ** 2
                   for px, py, pr in placed):
                candidate = (x, y, radius)
                break
        if candidate is None:
            break
        x, y, radius = candidate
        placed.append(candidate)
        geom = ET.SubElement(worldbody, "geom", {
            "name": f"foundry_rock_{index:03d}", "type": "sphere",
            "pos": f"{x:.5f} {y:.5f} {radius:.5f}",
            "size": f"{radius:.5f}", "rgba": "0.54 0.48 0.39 1",
            "friction": f"{mu:.4f} 0.01 0.001", "condim": "3",
            "solref": "0.02 1", "solimp": "0.9 0.95 0.001",
        })
    xml = ET.tostring(root, encoding="unicode")
    return xml, _asset_files(source)


def create_simulator(model_path: str | Path, world: dict) -> Embodied3D:
    xml, assets = compile_world_xml(model_path, world)
    return Embodied3D(mjcf_xml=xml, fields=world_fields(world), assets=assets)
