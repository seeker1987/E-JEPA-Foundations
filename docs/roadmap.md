# Development Roadmap

## M0 — Simulation and sensor interface

**Goal:** establish a reproducible environment and a clean separation between observations, actions and evaluation-only simulator state.

Required signals:
- proprioception: joint positions and velocities;
- balance sense: accelerations and rotation rate from a torso IMU;
- local contact force per tactile pad;
- efference copy of the agent's own motor command;
- actuator output available separately for diagnostics.

The environment contains a flat floor under gravity, boundary walls and movable blocks, spheres and cylinders. Mass, friction, stiffness and damping are randomized per episode; shape and colour are sampled independently. Object identity and physical ground truth remain evaluation-only.

**Implementation:** `src/e_jepa/simulation.py` provides a headless MuJoCo ant-style body with eight actuated joints, four scalar foot touch sensors, a torso accelerometer/gyroscope, boundary walls and randomized movable objects. `src/e_jepa/logging.py` records aligned sensorimotor streams without simulator ground truth.

**Exit condition:** deterministic reset/step interface, logged sensor streams, domain randomisation and an automated smoke test. MuJoCo compilation and runtime CI must pass before M0 is marked complete.

## M1 — Self-dynamics and free-space prediction

Train a model on transitions collected without external contact:
`s_t, a_t -> s_(t+1)`.

Begin with the linear baseline in this repository. Compare it with a small recurrent neural predictor only after the baseline is measured.

**Exit condition:** prediction error is characterised on held-out free-space motor sequences. Contact data is excluded from fitting the free-space model.

## M2 — Contact and resistance signatures

Compute the free-space prediction residual:
`epsilon_t = s_(t+1) - F(s_t, a_t)`.

Test whether structured residuals identify contact more reliably than raw-force thresholds. Extract action–force–motion traces and build resistance representations.

A signature must predict responses to a *different* probe on the same object. A feature vector that only clusters the probe that created it is insufficient.

Required probes should vary direction, magnitude, pressing versus dragging, contact point, agent posture and approach speed.

**Primary gate:** held-out object re-identification across an interaction gap, with invariance to probe direction/strength and sensitivity to relevant physical differences. Report top-1 accuracy and confidence intervals. A 10-way 90% target may be used as a pre-registered engineering target, not as a result.

## M3 — Significance and viability

Add explicit internal state variables such as available energy and structural integrity. Test whether these variables improve task outcomes and prevent damaging strategies.

Treat the signal as a functional control variable. Do not infer subjective feeling or consciousness from it.

## M4 — Additional modalities

Add vision or audio only after touch-grounded representations are measurable. Train new encoders to predict touch-derived latents. Include visually similar objects with different physical properties and visually different objects with similar resistance profiles.

## M5 — Relational JEPA

Add object- and event-level latent prediction for support, obstruction, containment, stability and multi-step interaction. Use held-out layouts and frozen probes.

## M6 — Language

Add language alignment after the physical concepts have operational tests. Keep provenance tags so language-derived knowledge is distinguishable from interaction-grounded knowledge.

## Stage-boundary safeguards

- Freeze or reduce learning rates for earlier modules at stage boundaries.
- Retain representative M1–M2 data for rehearsal.
- Run frozen probes after each later stage to detect regression.
- Use at least five random seeds for headline comparisons where compute permits.
- Report means, uncertainty intervals, ablations and failed runs.
