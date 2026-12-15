# E-JEPA Foundations

**E-JEPA** is a developmental architecture for embodied predictive intelligence. Its first implementation target is deliberately narrow: learn the consequences of self-generated actions, detect external contact from prediction error, and build resistance signatures from interaction.

This repository begins with the **RSM (Resistance Significance Model) physical-interaction core**. It does not claim that the full E-JEPA architecture has been demonstrated.

## Development principle

Build and test the smallest falsifiable system before adding complexity.

1. **M0 — Simulation and sensor interface:** an agent with proprioception, action commands and contact-force observations.
2. **M1 — Self-dynamics:** predict next proprioceptive state from current state and action in free space.
3. **M2 — Resistance:** detect structured prediction residuals and encode action–force–motion traces.
4. **M3 — Significance:** test whether internal viability variables improve action selection.
5. **M4 — Additional modalities:** train vision/audio encoders to predict touch-grounded latents.
6. **M5 — Relational JEPA:** predict object/event latents and learn physical relations.
7. **M6 — Language:** add language grounding only after physical interaction concepts are measurable.

The immediate engineering priority is M0–M2. Failure at M1 or M2 is a reason to diagnose or revise the design, not to add higher layers.

## Current implementation

The initial code provides:
- a linear free-space dynamics baseline;
- a prediction-residual contact detector;
- a descriptive resistance-signature baseline computed from force and displacement traces;
- unit tests for these components.

The resistance signature is currently a **handcrafted diagnostic baseline**, not a trained neural encoder and not evidence of unsupervised object identity learning.

## Quick start

Python 3.10+ is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

## Research constraints

- No vision, language model or LLM in the first milestone.
- Simulator ground-truth object parameters are evaluation-only; they must not enter model observations or training targets.
- A single push cannot reliably identify mass, friction and stiffness. Use multiple probing actions and report parameter confounds.
- Evaluate on held-out object instances and held-out combinations of physical parameters.
- Treat tactile-first development as an experimental hypothesis, not an assumed law.
- Do not describe functional viability signals as feelings or consciousness.

## Repository map

- `src/e_jepa/prediction.py` — free-space dynamics baseline.
- `src/e_jepa/rsm.py` — residual contact detection and resistance features.
- `tests/` — unit tests.
- `docs/roadmap.md` — staged development plan.
- `docs/experiment_protocol.md` — evaluation and reporting rules.

## Status

Early research prototype. The full architecture remains proposed; performance and novelty claims require controlled experiments.
