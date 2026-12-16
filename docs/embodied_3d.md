# Configurable 3D robot embodiment

## What this adds

`src/e_jepa/embodied_3d.py` wraps MuJoCo's 3D multibody, actuator, and contact
solver behind a named sensorimotor interface. A robot's body topology,
geometry, mass/inertia, joints, actuators, contact materials, sensors, and
cameras are supplied in MJCF. Primitive geometries and mesh assets allow
different robot shapes without changing the runner.

The generalized mechanical equations being integrated are:

```text
M(q) q_ddot + C(q, q_dot) + g(q) = B u + J(q)^T lambda + tau_field
```

Here `q` describes articulated body configuration, `u` is the named actuator
action, and contact forces `lambda` are solved by MuJoCo subject to its
unilateral contact and friction model. The runner provides vector gravity,
linear spatial gravity gradients, linear drag relative to a flow velocity, and
custom force/torque callbacks on each dynamic body.

## Robot, action, and sensor interfaces

- **Shape and morphology:** load an MJCF model with any supported geometry,
  mesh, articulated tree, joint type, mass, and inertia.
- **Actions:** send a mapping from actuator name to control value. The model's
  actuator defines whether that value is torque, position, velocity, or
  another supported control; bounded controls are clamped to the declared
  range.
- **Numeric sensors:** every named sensor in the model is exposed as a named
  vector. MJCF supports joint position/velocity, touch, force/torque,
  accelerometer/gyroscope, range and frame sensors, among others.
- **Vision:** named cameras can be rendered as RGB frames through
  `render_camera`.
- **Environment fields:** set any 3D uniform gravity vector, add a linear
  gravity gradient and flow-relative drag, or supply custom field callbacks
  returning force and torque vectors in world coordinates.

`examples/hexapod_scout.xml` is a six-legged morphology with 12 motor actions,
body IMU, joint sensors, foot touch sensors, foot force/torque sensors, and a
camera. It is an example model, not a claim that all robots share this shape or
sensor suite.

## Run a model

```bash
python scripts/run_embodied_3d.py \
  --model examples/hexapod_scout.xml \
  --steps 500 \
  --output-dir runs/hexapod-scout
```

Add `--camera top_camera --render-every 5` to save an RGB frame every five
action steps. Rendering needs an available MuJoCo graphics backend; the current
headless macOS session has no active CoreGraphics context.

For a control sequence, pass a JSON list such as
`[{"front_left_hip_motor": 0.4}, {}, {"front_left_hip_motor": -0.4}]` using
`--actions-json`. Missing actuators receive zero control for that step. The
runner writes named actions and sensor streams to `sensorimotor_streams.npz`
and model metadata to `report.json`.

The Python interface also permits additional world fields:

```python
from e_jepa.embodied_3d import Embodied3D, WorldFields

fields = WorldFields(
    gravity_m_s2=(0.0, 0.0, -3.71),
    linear_drag_kg_s=0.15,
    flow_velocity_m_s=(0.0, 0.5, 0.0),
)
with Embodied3D(mjcf_path="examples/hexapod_scout.xml", fields=fields) as robot:
    sensors = robot.reset()
    result = robot.step({"front_left_hip_motor": 0.3}, substeps=5)
```

## Physics coverage boundary

This is a 3D classical rigid-body and articulated-body simulator with contact.
It does not solve Navier–Stokes fluid flow, granular regolith, heat transfer,
electromagnetic field equations, radiation transport, general relativity, or
quantum physics. Linear drag is a force approximation, not a fluid solution.
MJCF must provide valid geometry and inertial properties. Numeric sensor noise,
actuator calibration/latency, and hardware agreement require separate models
and experiments. Planetary transfer has not been established.
