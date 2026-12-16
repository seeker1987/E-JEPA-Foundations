# E-JEPA Foundations

**E-JEPA** is a developmental architecture for embodied predictive intelligence. Its first implementation target is deliberately narrow: learn the consequences of self-generated actions, detect external contact from prediction error, and build resistance signatures from interaction.

This repository begins with the **RSM (Resistance Significance Model) physical-interaction core**. It does not claim that the full E-JEPA architecture has been demonstrated.

## Development principle
Build and test the smallest falsifiable system before adding complexity.

1. **M0 — Simulation and sensor interface:** an articulated agent with proprioception, balance, touch and efference copy.
2. **M1 — Self-dynamics:** predict next proprioceptive state from current state and action in free space.
3. **M2 — Resistance:** detect structured prediction residuals and encode action–force–motion traces.
4. **M3 — Significance:** test whether internal viability variables improve action selection.
5. **M4 — Additional modalities:** train vision/audio encoders to predict touch-grounded latents.
6. **M5 — Relational JEPA:** predict object/event latents and learn physical relations.
7. **M6 — Language:** add language grounding only after physical interaction concepts are measurable.

Validate M1 and M2 before treating higher layers as established.

## Current implementation

- MuJoCo M0 environment: four two-joint legs, scalar touch sensors plus compliant three-axis tactile pads, torso IMU, floor, walls and randomized movable objects.
- Seeded reset/step interface with policy observations separated from hidden evaluation state.
- Aligned sensorimotor episode recorder.
- Linear free-space dynamics baseline and M1 contact-free collector/evaluator.
- Prediction-residual contact detector.
- M2 learned resistance encoder prototype with cross-probe prediction and contrastive contact-track learning.
- M2 probe-trace extraction uses vector tactile-force estimates and local pad deformation; floor-calibrated lateral-contact candidates, evaluation-only MuJoCo contact labels and an exploratory calibration collector are available. Force calibration, object-relative motion and segmentation validation remain open.
- M2.5 randomized sensorimotor pilot uses a 2D pusher, self-supervised future-sensor prediction, matched input ablations and held-out gravity, probe-direction and contact-point conditions. It is a small physics-learning baseline, not evidence of a planetary foundation model or a passed resistance gate; see docs/m25_experiment.md.
- Law-grounded physics stimulator adds first-person force probes for Newtonian inertia, gravity, unilateral compliant contact, and Coulomb friction, with candidate-world probe ranking. It is a reduced 1D mechanics engine; see docs/physics_stimulator.md.
- Configurable 3D embodiment runner loads arbitrary MJCF robot morphology, named actuators and numeric sensors, camera streams, 3D gravity/drag fields, and custom body force/torque fields. It is a classical rigid-body/contact simulator, not a complete multiphysics solver; see docs/embodied_3d.md.
- ExoStudio Mac desktop MVP: portable workspaces, Earth/Mars/Moon/Europa/Titan/Super-Earth gravity presets, arbitrary MJCF robot hierarchy, 3D physics preview, named action/sensor tables, run recording, CAD/DWG reference import adapters, and Apple-silicon app packaging. Presets change gravity and illustrative friction; atmospheres, geology, terrain generation, and benchmark scoring are not implemented. See [the Mac desktop guide](docs/product/mac_desktop.md) and [product plan](docs/product/platform_plan.md).
- M3 simulator-independent viability scaffold: bounded energy/integrity, effort drain, nutrient-contact refill, impact damage, viability-change valence and curiosity reward combination. No task policy or M3 gate result yet.
- Unit tests and GitHub Actions CI.

## Quick start

Python 3.10+ is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
python examples/m0_smoke.py
python scripts/run_m1.py --output-dir runs/m1
pytest
```

Validate the starter world, robot, or benchmark manifest without installing
simulation or rendering tools:

```bash
e-jepa-platform validate examples/platform/worlds/mars_crater_demo.json
e-jepa-platform validate examples/platform/robots/hexapod_scout.json
e-jepa-platform validate examples/platform/benchmarks/mars_mobility_draft.json
```

Launch ExoStudio from source with `pip install -e ".[desktop]"`
then `exostudio` (or the legacy `planetary-foundry` command). Build an Apple-silicon app on macOS with
`scripts/build_macos_app.sh`; details and DWG/STEP adapter requirements are in
the [Mac desktop guide](docs/product/mac_desktop.md).

The platform CLI is included when the package is installed with `pip install -e .`.
For a source checkout without installation, run
`PYTHONPATH=src python -m e_jepa.platform validate <manifest.json>`.

## Research constraints

- No vision, language model or LLM in the first milestone.
- Simulator ground-truth object parameters are evaluation-only; they must not enter model observations or training targets.
- A single push cannot reliably identify mass, friction and stiffness. Use multiple probing actions and report parameter confounds.
- Evaluate on held-out object instances and held-out combinations of physical parameters.
- Treat tactile-first development as an experimental hypothesis, not an assumed law.
- Do not describe functional viability signals as feelings or consciousness.

## Repository map

- src/e_jepa/simulation.py — MuJoCo body, world and sensor interface.
- src/e_jepa/logging.py — aligned sensorimotor episode recorder.
- src/e_jepa/prediction.py — free-space dynamics baseline.
- src/e_jepa/free_space.py — contact-free M1 environment.
- src/e_jepa/m1.py — transition collection and evaluation metrics.
- src/e_jepa/rsm.py — residual contact detection and resistance features.
- src/e_jepa/m2.py and m2_data.py — cross-probe resistance learning and data protocol.
- src/e_jepa/m3.py — interoceptive viability dynamics and reward utility.
- scripts/train_m2.py — M2 resistance encoder fitting.
- scripts/collect_m25_planetary_probes.py and scripts/benchmark_m25_physics.py — randomized sensor-only probes and M2.5 transfer/ablation benchmarks.
- src/e_jepa/physics_stimulator.py and scripts/run_physics_stimuli.py — law-based probe dynamics and sensor-only physics stimulus collection.
- src/e_jepa/embodied_3d.py and scripts/run_embodied_3d.py — named action/sensor interface for configurable 3D robots.
- examples/hexapod_scout.xml — six-legged robot example with IMU, joint, foot touch, force/torque, and camera sensors.
- schemas/platform/ and examples/platform/ — initial platform schemas and Mars mobility project manifests.
- src/e_jepa/platform/ — dependency-free manifest validator and CLI.
- docs/physics_stimulator.md, docs/embodied_3d.md — law-grounded probe engine and configurable 3D simulator protocols.
- docs/m2_experiment.md, docs/m25_experiment.md, docs/m3_experiment.md — M2/M2.5/M3 experiment protocols.
- docs/roadmap.md — staged development plan.
- docs/experiment_protocol.md — evaluation and reporting rules.

## Status

Early research prototype. M1/M2, M2.5 and M3 must be judged by their stated held-out scientific gates, not by unit tests alone. The planetary contexts in M2.5 are a limited simulation stress test; the full architecture remains proposed, and no result here establishes operation on another planet.

## First executable neural model (v0.1)

The first learned model is a compact two-hidden-layer neural forward model.
It predicts the next proprioceptive state from current proprioception and
motor command, trained on contact-free MuJoCo transitions. The experiment
compares it on held-out episode seeds against both a linear dynamics model
and a persistence baseline.

```bash
python scripts/train_v01.py --output-dir runs/v0.1 --epochs 300
```

Outputs include train/validation datasets, saved neural and linear models,
and a JSON report. This is the first executable neural component; it is not
yet the complete JEPA latent-prediction system. Contact-conditioned prediction
and active resistance learning follow after this baseline is measured.
