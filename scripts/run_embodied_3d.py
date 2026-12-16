"""Run a named action stream against an arbitrary MJCF robot model."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from e_jepa.embodied_3d import Embodied3D, WorldFields


def run_model(model_path: Path, actions: list[dict[str, float]], output_dir: Path,
              fields: WorldFields, *, substeps: int = 1, camera: str | None = None,
              camera_width: int = 320, camera_height: int = 240,
              render_every: int = 1) -> dict:
    if not actions:
        raise ValueError("at least one action step is required")
    if render_every < 1:
        raise ValueError("render_every must be positive")
    with Embodied3D(mjcf_path=model_path, fields=fields) as world:
        world.reset()
        sensor_parts = {name: [] for name in world.sensor_names}
        action_parts = {name: [] for name in world.actuator_names}
        times = []
        camera_frames = []
        camera_steps = []
        for step_index, action in enumerate(actions):
            result = world.step(action, substeps=substeps)
            times.append(result["time_s"])
            for name in world.actuator_names:
                action_parts[name].append(result["action"].get(name, 0.0))
            for name, values in result["sensors"].items():
                sensor_parts[name].append(values)
            if camera is not None and step_index % render_every == 0:
                camera_frames.append(world.render_camera(
                    camera, width=camera_width, height=camera_height
                ))
                camera_steps.append(step_index)

        output_dir.mkdir(parents=True, exist_ok=True)
        arrays = {f"sensor__{name}": np.asarray(rows, dtype=np.float32)
                  for name, rows in sensor_parts.items()}
        arrays.update({f"action__{name}": np.asarray(rows, dtype=np.float32)[:, None]
                       for name, rows in action_parts.items()})
        arrays["time_s"] = np.asarray(times, dtype=np.float64)
        np.savez_compressed(output_dir / "sensorimotor_streams.npz", **arrays)
        if camera_frames:
            np.savez_compressed(
                output_dir / "camera_frames.npz",
                rgb=np.asarray(camera_frames, dtype=np.uint8),
                step_index=np.asarray(camera_steps, dtype=np.int64),
            )
        report = {
            "model_path": str(model_path),
            "model_name": model_path.stem,
            "steps": len(actions),
            "substeps": substeps,
            "duration_s": float(world.data.time),
            "gravity_m_s2": fields.gravity_m_s2,
            "linear_drag_kg_s": fields.linear_drag_kg_s,
            "action_spec": world.action_spec,
            "sensor_spec": world.sensor_spec,
            "sensorimotor_archive": "sensorimotor_streams.npz",
            "camera": camera,
            "camera_archive": "camera_frames.npz" if camera_frames else None,
        }
        (output_dir / "report.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="MJCF XML robot/world model")
    parser.add_argument("--actions-json", type=Path, help="JSON list of named actuator dictionaries")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=1000,
                        help="zero-action steps if --actions-json is omitted")
    parser.add_argument("--substeps", type=int, default=1)
    parser.add_argument("--gravity", nargs=3, type=float, default=(0.0, 0.0, -9.81),
                        metavar=("GX", "GY", "GZ"))
    parser.add_argument("--linear-drag", type=float, default=0.0)
    parser.add_argument("--camera", help="optional named MJCF camera to render")
    parser.add_argument("--camera-width", type=int, default=320)
    parser.add_argument("--camera-height", type=int, default=240)
    parser.add_argument("--render-every", type=int, default=1)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    actions = (
        json.loads(args.actions_json.read_text(encoding="utf-8"))
        if args.actions_json
        else [{} for _ in range(args.steps)]
    )
    if not isinstance(actions, list) or not all(isinstance(row, dict) for row in actions):
        raise ValueError("actions JSON must be a list of named actuator dictionaries")
    report = run_model(
        args.model,
        actions,
        args.output_dir,
        WorldFields(gravity_m_s2=tuple(args.gravity), linear_drag_kg_s=args.linear_drag),
        substeps=args.substeps,
        camera=args.camera,
        camera_width=args.camera_width,
        camera_height=args.camera_height,
        render_every=args.render_every,
    )
    print(json.dumps({
        "output_dir": str(args.output_dir),
        "steps": report["steps"],
        "duration_s": report["duration_s"],
        "sensor_count": len(report["sensor_spec"]),
        "actuator_count": len(report["action_spec"]),
    }, indent=2))


if __name__ == "__main__":
    main()
