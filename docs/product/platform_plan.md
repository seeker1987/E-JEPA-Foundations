# Planetary Robotics World Builder — product plan

**Working product name:** Planetary Robotics Foundry (placeholder)

**Product promise:** design a robot from CAD, place it in a versioned physical
world, run a reproducible mission benchmark, inspect its actions and sensor
forces, and render the same run for review.

The product should make it easy for teams to contribute robot models, physics
backends, worlds, missions, sensors, and benchmark tasks. It should keep every
result tied to the exact assets, parameters, simulator version, code revision,
and random seeds that produced it.

## Product boundary

This is a workflow and benchmark platform around specialist tools. It owns the
portable project format, robot/world configuration, simulation orchestration,
sensorimotor logging, benchmark definitions, result reports, and plugin
interfaces. It uses dedicated CAD, physics, and rendering applications for
their respective jobs.

The first release targets robot-scale mechanics: articulated rigid bodies,
contact, friction, motors, sensors, gravity, and terrain interaction. Granular
soil, deformable structures, fluids, thermal effects, and other field models
enter as separately versioned solver modules with stated accuracy limits.
The platform must never describe a configuration as physically supported just
because a renderer can display it.

## Terminology and ecosystem

Asimov is a humanoid robot and developer platform with published CAD/BOM and a
robot-specific digital simulator. It is a valuable robot import and benchmark
target. It is not a general-purpose physics engine. Isaac Sim is a separate
NVIDIA robotics simulator; this plan refers to it by its full name to avoid
confusion.

## Proposed stack

| Need | Initial choice | Role and boundary |
|---|---|---|
| Product contract | Versioned JSON manifests plus JSON Schema | Stable public world, robot, sensor, action, and benchmark descriptions. |
| CAD authoring | FreeCAD | Parametric assemblies, source dimensions, materials, and joint intent. Keep CAD as source geometry; generate separate visual and collision representations. |
| Scene interchange | OpenUSD, introduced after manifests stabilize | Compose assets, variants, transforms, cameras, and time-sampled simulation output. Keep backend-specific physical parameters in adapter records where interchange schemas differ. |
| Fast robot mechanics | MuJoCo adapter | Continue the existing baseline for articulated rigid-body/contact work and fast iteration. Replace it only after a conformance suite shows an alternative preserves needed behavior. |
| Terrain and granular mechanics | Project Chrono adapter candidate | Prototype terramechanics and DEM/regolith workloads separately from the fast baseline. Select modules by measured accuracy and runtime. |
| Rendering | Blender background renderer | Render imported CAD/scene assets and recorded simulation trajectories with synchronized sensor overlays. The rendered geometry is never the source of simulation truth. |
| Optional comparison backend | Isaac Sim adapter | Use for interoperability and comparison when a user has a supported NVIDIA environment. Keep it optional because the source and Omniverse Kit/runtime components have different redistribution terms. |
| Robot import target | Asimov CAD/SDK adapter | Import robot geometry/configuration when its published file terms permit; map its controls and sensors to the platform contract. |

MuJoCo's source is Apache-2.0. Project Chrono is BSD-3 and advertises
multibody dynamics, granular flows, terramechanics, and fluid-solid interaction.
FreeCAD is LGPL-2.1. Blender is GPL-licensed. Isaac Sim source is Apache-2.0,
while its documentation identifies separate terms for Omniverse Kit and
turnkey redistribution. The repository needs a file-level software and asset
license audit before a commercial bundle or hosted service ships. The product
must not bundle third-party applications or robot CAD until their exact
licenses and assets are reviewed.

## Architecture

```mermaid
flowchart LR
    CAD[FreeCAD / STEP / mesh] --> RC[Robot compiler]
    WM[World manifest + terrain assets] --> OR[Experiment orchestrator]
    RM[Robot manifest + sensor/action map] --> RC
    RC --> IR[Portable robot/world/benchmark IR]
    IR --> OR
    OR --> MJ[MuJoCo adapter]
    OR --> CH[Chrono adapter]
    OR --> IS[Optional Isaac Sim adapter]
    MJ --> LOG[Versioned action/sensor/state logs]
    CH --> LOG
    IS --> LOG
    LOG --> SCORE[Benchmark metrics and reports]
    LOG --> USD[USD trajectory/scene export]
    USD --> BL[Blender render and review]
    SCORE --> UI[CLI / desktop / hosted workspace]
    BL --> UI
```

### Canonical project objects

- **World:** coordinate convention, SI units, gravity vector/profile, field
  models, terrain geometry, materials, atmosphere/temperature options, and
  backend capability requirements.
- **Robot:** CAD sources, link/joint graph, inertial values, visual meshes,
  collision proxies, actuator limits/control mode, sensor frames/rates/noise,
  and backend-specific compiled model references.
- **Mission:** initial conditions, objective, action/policy entry point, safety
  bounds, termination conditions, and allowed sensor interface.
- **Benchmark:** pinned world/robot/mission versions, seeds, train/validation/
  held-out split rules, metrics, baseline policies, and report format.
- **Run record:** source hashes, backend and solver versions, timestep,
  configuration, code revision, seed, action/sensor streams, hidden evaluator
  state, metrics, and render provenance.

Hidden simulator state stays in the evaluation stream. Controllers and learned
models receive only their declared action and sensor interfaces.

## Physics and first-person contract

The first solver target is 3D robot-scale mechanics. For a robot with
generalized position `q`, the backend adapter should expose the equivalent of

```text
M(q) q_ddot + C(q, q_dot) + g(q)
    = B(q) u + J(q)^T lambda + Q_field
```

where `u` is the named actuator command, `lambda` is contact force, and
`Q_field` contains declared external forces such as gravity or drag. Rigid
unilateral contact must respect non-penetration and non-attraction
(`gap >= 0`, `normal_force >= 0`, `gap * normal_force = 0`) plus a documented
friction law. Each adapter records its solver/contact approximation and
capabilities; equal manifests do not imply numerically identical solvers.

The controller receives only named sensor samples and submits only named
actions. It should infer terrain, material, pose, and contact state from
first-person signals such as proprioception, IMU, tactile, force/torque, camera,
or lidar channels. Ground-truth material parameters, terrain labels, and hidden
world state stay with the evaluator. Regolith deformation, granular flow,
thermal conduction, atmosphere, and other coupled fields are separate solver
capabilities with explicit validity ranges; a visual approximation is never
reported as a physical simulation.

## Step-by-step execution roadmap

### Phase 0 — Product and repository inventory

1. Freeze and tag research results so prototype cleanup cannot erase evidence.
2. Inventory every module, dataset, model, dependency, license, and user-facing
   command.
3. Mark each item `keep as research`, `promote to product core`, `replace`, or
   `retire after parity`.
4. Define the public target: local Python SDK/CLI first, with a possible hosted
   run service later.

**Exit:** dependency and licensing inventory; migration map; product scope and
compatibility promise.

### Phase 1 — Portable manifests and validation (starting now)

1. Publish versioned world, robot, and benchmark schemas.
2. Add a validator that checks core manifest fields and local asset references;
   the JSON Schemas define the fuller editor/integration contract.
3. Describe the current hexapod and a Mars low-gravity world as manifests.
4. Record unsupported features explicitly instead of silently approximating.

**Exit:** a clean checkout can validate the example project without Blender,
FreeCAD, or a GPU.

### Phase 2 — CAD-to-robot compiler

1. Add a FreeCAD macro/plugin that reads assembly links, joints, units,
   materials, and part mass properties.
2. Generate a robot manifest with link frames, center of mass, and inertia
   tensors.
3. Generate distinct visual meshes and simplified collision meshes; never
   substitute render meshes for solver geometry by default.
4. Add a report for missing joints, invalid inertias, duplicate frames,
   watertightness/mesh issues, and unit conversions.
5. Import one Asimov model only after verifying its published CAD terms and
   mapping to a supported backend.

**Exit:** a FreeCAD assembly compiles into a valid robot manifest and a
repeatable MuJoCo model; generated inertias and transforms are compared with
CAD values.

### Phase 3 — Backend protocol and parity

1. Define `SimulationBackend` operations: load, reset, apply named action,
   step, read named sensors, export state, and close.
2. Move the current MuJoCo runner behind that interface.
3. Add backend capability declarations for contacts, friction, sensors,
   soft bodies, DEM, fluids, field forces, rendering, and batch execution.
4. Build a cross-backend conformance set: free fall, impulse, pendulum,
   spring contact, friction threshold, and energy/contact regressions.
5. Add Project Chrono for the world tasks that need granular terrain; keep
   backend disagreement visible in results.

**Exit:** both adapters run the same action/sensor protocol and publish
capability and error reports; no solver is called universal.

### Phase 4 — World builder and planetary terrain

1. Add procedural flat, slope, step, boulder, crater, and obstacle fields.
2. Add loose-soil/regolith presets with explicit model parameters for bulk
   density, particle size, cohesion, friction, and compaction.
3. Vary gravity, terrain, mass, material, and atmospheric factors
   independently.
4. Create an asset recipe and deterministic seed for every generated world.
5. Separate visual terrain from collision/soil representation and report the
   mapping error.

**Exit:** the same world manifest produces stable geometry and physics inputs
on supported platforms; held-out terrain/material tests are available.

### Phase 5 — Actions, sensors, and first-person data

1. Standardize torque, force, position, and velocity action modes, units,
   control rate, saturation, latency, and safety bounds.
2. Standardize joint state, IMU, force/torque, tactile, camera/depth, lidar,
   power, temperature, and custom sensor channels.
3. Add sensor rate, coordinate frame, noise, bias, calibration, dropout, and
   timestamp models.
4. Store controller-visible streams separately from hidden evaluator state.
5. Add closed-loop teleoperation and policy hooks after deterministic scripted
   probes work.

**Exit:** identical schemas record synthetic runs and physical robot logs with
clock/frame/unit metadata intact.

### Phase 6 — Space/mining benchmark suite

Start with missions where physics matters and results are measurable:

1. **Traverse:** slopes, loose soil, rocks, sinkage, slip, and recovery.
2. **Stability:** brace, push, drill, and resist reaction torque without
   tipping or exceeding structural loads.
3. **Prospect:** survey a surface, select a probe site, contact the ground, and
   infer material properties from action/sensor traces.
4. **Sample:** dig, collect, retain, and deliver a specified mass while
   reporting energy, time, wear, and contamination.
5. **Probe placement:** navigate, stabilize, deploy, and verify an instrument.

Report metric vectors before introducing a single composite score: task
success, completion time, energy, traction loss, sinkage, tip/impact events,
peak force/torque, material estimate error, recovered sample mass, and recovery
interventions. Use held-out worlds, materials, gravity levels, robot shapes,
and seed blocks. Pin policy access to first-person signals.

**Exit:** every task has a machine-readable manifest, baseline controller,
repeated seeds, held-out tests, and an independently reproducible report.

### Phase 7 — Rendering and review

1. Export simulation transforms and sensor traces with timestamps.
2. Compose USD scene layers for world, robot, materials, camera, and run data.
3. Use Blender for high-quality stills and short clips with synchronized
   sensor/force overlays.
4. Tag generated art, actual simulator renders, and sensor traces separately.
5. Create a report page with world setup, robot CAD, benchmark score vectors,
   and replay controls.

**Exit:** every rendered result can be traced to an exact physics run and asset
hash.

### Phase 8 — Developer product and distribution

1. Ship a local CLI/Python SDK and sample projects.
2. Add a GUI only after manifest workflows stabilize.
3. Add plugin APIs for CAD importers, physics backends, sensor models, tasks,
   and renderers.
4. Offer hosted GPU runs/leaderboards as an optional service; preserve local
   execution for reproducibility and sensitive designs.
5. Complete license, asset-provenance, security, packaging, and support reviews
   before bundling external applications.

**Exit:** installable release, versioned schemas, migration policy, examples,
contributor guide, and reproducible benchmark report.

## Immediate execution in this repository

This change starts Phase 1. It adds the first world/robot/benchmark schemas,
three example manifests, and a dependency-free validation CLI. The examples
describe the current hexapod and a Mars low-gravity world; they are manifest
artifacts and do not claim that every field is already connected to the
simulator.

## Cleanup policy

Do not mass-delete the E-JEPA research prototypes. They contain experimental
baselines and negative results needed to understand why the platform is being
built. During Phase 0, promote shared utilities, move standalone experiments
under a clearly labeled research area, and retire duplicated code only after
its results and reproductions are preserved.

## External references

- [MuJoCo source and license](https://github.com/google-deepmind/mujoco)
- [Project Chrono capabilities and license](https://www.projectchrono.org/)
- [FreeCAD source and license](https://github.com/FreeCAD/FreeCAD)
- [Blender Python API](https://docs.blender.org/api/current/)
- [OpenUSD introduction](https://openusd.org/dev/intro.html)
- [Isaac Sim license FAQ](https://docs.isaacsim.omniverse.nvidia.com/latest/common/license-faq.html)
- [Asimov robot and CAD/BOM description](https://asimov.inc/asimov-1)
- [Asimov SDK documentation](https://docs.asimov.inc/sdk/quickstart)
