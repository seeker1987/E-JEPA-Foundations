"""CAD preview import for DXF/DWG, OBJ, and STL source files."""
from __future__ import annotations

import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


Point3 = tuple[float, float, float]


@dataclass
class CADLayer:
    source_path: Path
    display_path: Path
    vertices: list[Point3]
    faces: list[tuple[int, ...]]
    lines: list[tuple[Point3, Point3]]
    kind: str
    source_format: str


class CADImportError(RuntimeError):
    pass


def _converter_candidates() -> list[str]:
    candidates = [os.environ.get("EJEPA_DWGREAD", ""), shutil.which("dwgread") or "",
                  "/opt/homebrew/bin/dwgread", "/usr/local/bin/dwgread",
                  shutil.which("dwg2dxf") or "", "/opt/homebrew/bin/dwg2dxf",
                  "/usr/local/bin/dwg2dxf"]
    if getattr(sys, "frozen", False):
        resources = Path(sys.executable).resolve().parents[1] / "Resources" / "libredwg" / "bin"
        candidates.extend((str(resources / "dwgread"), str(resources / "dwg2dxf")))
    return [item for item in candidates if item and Path(item).exists()]


def find_dwg_converter() -> str | None:
    """Return the first available local or application-bundled DWG converter."""
    return next(iter(_converter_candidates()), None)


def _freecad_candidates() -> list[str]:
    candidates = [os.environ.get("EJEPA_FREECADCMD", ""), shutil.which("FreeCADCmd") or "",
                  shutil.which("freecadcmd") or "",
                  "/Applications/FreeCAD.app/Contents/Resources/bin/FreeCADCmd",
                  "/Applications/FreeCAD.app/Contents/MacOS/FreeCADCmd"]
    return [item for item in candidates if item and Path(item).exists()]


def convert_dwg_to_dxf(source: Path, destination: Path, converter: str | None = None) -> Path:
    executable = converter or next(iter(_converter_candidates()), None)
    if not executable:
        raise CADImportError(
            "DWG needs a DWG-to-DXF converter. This app bundle includes LibreDWG. "
            "For a source install, install LibreDWG (brew install libredwg) or choose its "
            "dwgread executable."
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    if Path(executable).name == "dwg2dxf":
        args = [executable, "-o", str(destination), str(source)]
    else:
        args = [executable, "-O", "DXF", "-o", str(destination), str(source)]
    try:
        result = subprocess.run(args, capture_output=True, text=True, timeout=120, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise CADImportError(f"Could not run the DWG converter: {exc}") from exc
    if result.returncode != 0 or not destination.is_file():
        detail = (result.stderr or result.stdout or "converter returned no output").strip()
        raise CADImportError(f"DWG conversion failed: {detail[-1200:]}")
    return destination


def convert_cad_to_stl(source: Path, destination: Path, freecadcmd: str | None = None) -> Path:
    executable = freecadcmd or next(iter(_freecad_candidates()), None)
    if not executable:
        raise CADImportError(
            "STEP/IGES/FreeCAD documents need FreeCADCmd to create a mesh preview. "
            "Install FreeCAD or export this assembly to STL/OBJ and import that file."
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    macro = f'''import FreeCAD as App
import Part, MeshPart
source_path = {str(source)!r}
output_path = {str(destination)!r}
doc = App.openDocument(source_path)
shapes = [obj.Shape for obj in doc.Objects if hasattr(obj, "Shape") and not obj.Shape.isNull()]
if not shapes:
    raise RuntimeError("The CAD document contains no solid or surface shapes")
compound = Part.makeCompound(shapes)
mesh = MeshPart.meshFromShape(Shape=compound, LinearDeflection=0.08, AngularDeflection=0.35, Relative=False)
mesh.write(output_path)
App.closeDocument(doc.Name)
'''
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".FCMacro", encoding="utf-8") as stream:
            stream.write(macro)
            stream.flush()
            result = subprocess.run([executable, stream.name], capture_output=True, text=True,
                                    timeout=300, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise CADImportError(f"Could not run FreeCADCmd: {exc}") from exc
    if result.returncode != 0 or not destination.is_file():
        detail = (result.stderr or result.stdout or "FreeCADCmd returned no mesh").strip()
        raise CADImportError(f"CAD tessellation failed: {detail[-1200:]}")
    return destination


def _point3(values: Iterable[float], scale: float = 1.0) -> Point3:
    values = tuple(float(v) for v in values)
    return (values[0] * scale, values[1] * scale, values[2] * scale if len(values) > 2 else 0.0)


def _dxf_layer(path: Path, source_path: Path) -> CADLayer:
    try:
        import ezdxf
    except ImportError as exc:
        raise CADImportError("DXF import requires the desktop extra (ezdxf).") from exc
    try:
        drawing = ezdxf.readfile(path)
    except Exception as exc:
        raise CADImportError(f"Could not read DXF file: {exc}") from exc
    msp = drawing.modelspace()
    # DXF INSUNITS code -> metres. Unitless and uncommon engineering units
    # stay at native scale rather than being guessed.
    unit_scales = {
        1: 0.0254, 2: 0.3048, 3: 1609.344, 4: 0.001, 5: 0.01,
        6: 1.0, 7: 1000.0, 8: 2.54e-8, 9: 2.54e-5, 10: 0.9144,
        11: 1e-10, 12: 1e-9, 13: 1e-6, 14: 0.1, 15: 10.0,
        16: 100.0, 17: 1e9, 18: 149597870700.0, 19: 9.4607304725808e15,
        20: 3.085677581491367e16, 21: 1200.0 / 3937.0,
        22: 100.0 / 3937.0, 23: 3600.0 / 3937.0, 24: 6336000.0 / 3937.0,
    }
    unit_code = int(drawing.header.get("$INSUNITS", 0) or 0)
    unit_scale = unit_scales.get(unit_code, 1.0)
    vertices: list[Point3] = []
    faces: list[tuple[int, ...]] = []
    lines: list[tuple[Point3, Point3]] = []

    def add_polyline(points: list[Point3], closed: bool = False) -> None:
        if len(points) < 2:
            return
        lines.extend(zip(points, points[1:]))
        if closed:
            lines.append((points[-1], points[0]))
        start = len(vertices)
        vertices.extend(points)
        if closed and len(points) >= 3:
            faces.append(tuple(range(start, start + len(points))))

    for entity in msp:
        kind = entity.dxftype()
        try:
            if kind == "LINE":
                lines.append((_point3(entity.dxf.start, unit_scale), _point3(entity.dxf.end, unit_scale)))
            elif kind == "LWPOLYLINE":
                points = [_point3(row[:2], unit_scale) for row in entity.get_points("xy")]
                add_polyline(points, bool(entity.closed))
            elif kind == "POLYLINE":
                points = [_point3(vertex.dxf.location, unit_scale) for vertex in entity.vertices]
                add_polyline(points, bool(entity.is_closed))
            elif kind in {"CIRCLE", "ARC"}:
                center = _point3(entity.dxf.center, unit_scale)
                radius = float(entity.dxf.radius)
                start = float(entity.dxf.start_angle) if kind == "ARC" else 0.0
                end = float(entity.dxf.end_angle) if kind == "ARC" else 360.0
                span = 360.0 if kind == "CIRCLE" else (end - start) % 360.0
                if kind == "ARC" and span == 0:
                    span = 360.0
                n = max(12, min(160, int(span / 5) + 1))
                points = []
                for index in range(n + 1):
                    angle = math.radians(start + span * index / n)
                    points.append((center[0] + radius * unit_scale * math.cos(angle),
                                   center[1] + radius * unit_scale * math.sin(angle), center[2]))
                add_polyline(points, kind == "CIRCLE")
            elif kind in {"3DFACE", "SOLID", "TRACE"}:
                count = 4
                points = [_point3(entity.dxf.get(f"vtx{index}"), unit_scale) for index in range(count)]
                if points[2] == points[3]:
                    points = points[:3]
                add_polyline(points, True)
        except (AttributeError, TypeError, ValueError, IndexError):
            # Keep the rest of an engineering drawing usable if it contains an unsupported entity.
            continue
    if not lines and not faces:
        raise CADImportError("The drawing has no supported model-space geometry.")
    return CADLayer(source_path, path, vertices, faces, lines, "drawing", source_path.suffix.lower()[1:])


def _obj_layer(path: Path) -> CADLayer:
    vertices: list[Point3] = []
    faces: list[tuple[int, ...]] = []
    try:
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            parts = line.strip().split()
            if not parts:
                continue
            if parts[0] == "v" and len(parts) >= 4:
                vertices.append((float(parts[1]), float(parts[2]), float(parts[3])))
            elif parts[0] == "f" and len(parts) >= 4:
                indexes = []
                for field in parts[1:]:
                    index = int(field.split("/", 1)[0])
                    indexes.append(index - 1 if index > 0 else len(vertices) + index)
                for index in range(1, len(indexes) - 1):
                    faces.append((indexes[0], indexes[index], indexes[index + 1]))
    except (OSError, ValueError) as exc:
        raise CADImportError(f"Could not read OBJ mesh: {exc}") from exc
    if not vertices or not faces:
        raise CADImportError("OBJ needs vertices and polygon faces for preview.")
    lines = []
    for face in faces:
        for first, second in zip(face, (*face[1:], face[0])):
            lines.append((vertices[first], vertices[second]))
    return CADLayer(path, path, vertices, faces, lines, "mesh", "obj")


def _stl_layer(path: Path) -> CADLayer:
    raw = path.read_bytes()
    vertices: list[Point3] = []
    faces: list[tuple[int, ...]] = []
    if len(raw) >= 84:
        triangle_count = struct.unpack_from("<I", raw, 80)[0]
        if 84 + triangle_count * 50 == len(raw):
            offset = 84
            for _ in range(triangle_count):
                offset += 12  # facet normal
                start = len(vertices)
                for _vertex in range(3):
                    vertices.append(struct.unpack_from("<fff", raw, offset))
                    offset += 12
                faces.append((start, start + 1, start + 2))
                offset += 2  # attribute byte count
    if not faces:
        import re
        try:
            content = raw.decode("utf-8", errors="replace")
        except UnicodeDecodeError as exc:
            raise CADImportError(f"Could not read STL mesh: {exc}") from exc
        values = re.findall(r"\bvertex\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)", content)
        for index in range(0, len(values) - 2, 3):
            start = len(vertices)
            vertices.extend(tuple(float(v) for v in row) for row in values[index:index + 3])
            faces.append((start, start + 1, start + 2))
    if not faces:
        raise CADImportError("STL contains no readable triangles.")
    lines = []
    for face in faces:
        for first, second in ((face[0], face[1]), (face[1], face[2]), (face[2], face[0])):
            lines.append((vertices[first], vertices[second]))
    return CADLayer(path, path, vertices, faces, lines, "mesh", "stl")


def load_cad_layer(path: str | Path, *, dwg_converter: str | None = None,
                   converted_path: Path | None = None, freecadcmd: str | None = None) -> CADLayer:
    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise CADImportError(f"CAD file does not exist: {source}")
    suffix = source.suffix.lower()
    if suffix == ".dwg":
        if converted_path is None:
            converted_path = source.with_suffix(".exostudio-import.dxf")
        display = convert_dwg_to_dxf(source, converted_path, dwg_converter)
        return _dxf_layer(display, source)
    if suffix == ".dxf":
        return _dxf_layer(source, source)
    if suffix == ".obj":
        return _obj_layer(source)
    if suffix == ".stl":
        return _stl_layer(source)
    if suffix in {".step", ".stp", ".iges", ".igs", ".fcstd"}:
        if converted_path is None:
            converted_path = source.with_suffix(".exostudio-preview.stl")
        mesh_path = convert_cad_to_stl(source, converted_path, freecadcmd)
        layer = _stl_layer(mesh_path)
        layer.source_path = source
        layer.display_path = mesh_path
        layer.source_format = {"stp": "step", "igs": "iges"}.get(suffix.lstrip("."), suffix.lstrip("."))
        return layer
    raise CADImportError(f"Unsupported preview format {suffix or '(no extension)'}. Use DWG, DXF, OBJ, STL, STEP, IGES, or FCStd.")


def layer_bounds(layer: CADLayer) -> tuple[Point3, Point3] | None:
    if not layer.vertices:
        points = [point for segment in layer.lines for point in segment]
    else:
        points = layer.vertices
    if not points:
        return None
    low = tuple(min(point[axis] for point in points) for axis in range(3))
    high = tuple(max(point[axis] for point in points) for axis in range(3))
    return low, high
