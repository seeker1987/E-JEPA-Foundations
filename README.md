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

The immediate engineering priority is M0–M2. Failure at M1 or M2 is a reason to diagnose or revise the design, not to add higher layers.

## Current implementation

- MuJoCo M0 environment: four two-joint legs, scalar touch sensors plus compliant three-axis tactile pads, torso IMU, floor, walls and randomized movable objects.
- Seeded reset/step interface with policy observations separated from hidden evaluation state.
- Aligned sensorimotor episode recorder.
- Linear free-space dynamics baseline.
- M1 contact-free collector, seed-separated validation, and per-dimension metrics against persistence.
- Prediction-residual contact detector.
- M2 learned resistance encoder prototype with cross-probe prediction and contrastive contact-track learning.
- M2 probe-trace extraction uses vector tactile-force estimates and local pad deformation; floor-calibrated lateral-contact candidates, evaluation-only MuJoCo contact labels and an exploratory data-collection script are available. Force calibration, object-relative motion and segmentation validation remain open.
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

The smoke script saves sensorimotor streams to `runs/m0_smoke.npz`. Hidden simulator parameters are not written into that file.

## Research constraints

- No vision, language model or LLM in the first milestone.
- Simulator ground-truth object parameters are evaluation-only; they must not enter model observations or training targets.
- A single push cannot reliably identify mass, friction and stiffness. Use multiple probing actions and report parameter confounds.
- Evaluate on held-out object instances and held-out combinations of physical parameters.
- Treat tactile-first development as an experimental hypothesis, not an assumed law.
- Do not describe functional viability signals as feelings or consciousness.

## Repository map

- `src/e_jepa/simulation.py` — MuJoCo body, world and sensor interface.
- `src/e_jepa/logging.py` — aligned sensorimotor episode recorder.
- `src/e_jepa/prediction.py` — free-space dynamics baseline.
- `src/e_jepa/free_space.py` — contact-free M1 environment.
- `src/e_jepa/m1.py` — transition collection and evaluation metrics.
- `scripts/run_m1.py` — reproducible M1 experiment runner.
- `docs/m1_experiment.md` — M1 dataset schema and run protocol.
- `src/e_jepa/rsm.py` — residual contact detection and resistance features.
- `src/e_jepa/m2.py` — learned cross-probe resistance encoder and evaluation metrics.
- `src/e_jepa/m2_data.py` — contact-probe extraction and training dataset I/O.
- `scripts/train_m2.py` — fit the M2 resistance encoder from prepared probe traces.
- `scripts/collect_m2_calibration.py` — collect floor-only and exploratory object-interaction sensor streams with separate evaluation labels.
- `docs/m2_experiment.md` — M2 data protocol, evaluation and limitations.
- `examples/m0_smoke.py` — headless randomized-action smoke run.
- `docs/m0_simulation.md` — M0 specification and implementation notes.
- `docs/roadmap.md` — staged development plan.
- `docs/experiment_protocol.md` — evaluation and reporting rules.

## Status

Early research prototype. M0 must pass MuJoCo compilation and runtime tests before it is considered validated. The full architecture remains proposed; performance and novelty claims require controlled experiments.
