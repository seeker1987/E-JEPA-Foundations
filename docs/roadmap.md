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

**Implementation:** src/e_jepa/simulation.py provides a headless MuJoCo ant-style body with eight actuated joints, four scalar touch sensors, compliant three-axis tactile carriages, pad deflection/velocity and a quasi-static vector force estimate, a torso accelerometer/gyroscope, boundary walls and randomized movable objects. The pad-force estimate omits pad inertia and requires calibration. src/e_jepa/logging.py records aligned sensorimotor streams without simulator ground truth.

**Exit condition:** deterministic reset/step interface, logged sensor streams, domain randomisation and an automated smoke test. MuJoCo compilation and runtime CI must pass before M0 is marked complete.

## M1 — Self-dynamics and free-space prediction

Train a model on transitions collected without external contact:
s_t, a_t -> s_(t+1).

Begin with the linear baseline in this repository. Compare it with a small recurrent neural predictor only after the baseline is measured.

**Exit condition:** prediction error is characterised on held-out free-space motor sequences. Contact data is excluded from fitting the free-space model.

## M2 — Contact and resistance signatures

Compute the free-space prediction residual:
epsilon_t = s_(t+1) - F(s_t, a_t).

**Implementation:** src/e_jepa/m2.py provides a learned resistance encoder trained with cross-probe response prediction and a contrastive term. Pair positives use uninterrupted contact-track continuity; object IDs and physical parameters are excluded from fitting. Evaluation functions cover cross-probe prediction, held-out re-identification, nuisance invariance, physical-property sensitivity and residual-vs-touch contact detection. src/e_jepa/m2_data.py extracts fixed windows from logged episodes using a separately supplied sensor-derived contact mask. See docs/m2_experiment.md.

A signature must predict responses to a *different* probe on the same object. A feature vector that only clusters the probe that created it is insufficient. Probes should vary direction, magnitude, pressing versus dragging, contact point, posture and approach speed.

**Primary gate:** held-out object re-identification across an interaction gap, with invariance to probe direction/strength and sensitivity to relevant physical differences. Report top-1 accuracy and confidence intervals. A 10-way 90% target is illustrative, not a result.

**Current limitation:** M0 compliant pads provide local sensor deformation and a quasi-static force estimate, not whole-object displacement/deformation. A floor-only lateral-shear threshold and sensor-derived contact-candidate helper are implemented, with separate hidden MuJoCo object-contact labels for evaluation only. The candidate detector can miss normal-only contacts and is not validated. Pad-force calibration and the Stage 2 gate remain open.

## M3 — Significance and viability

**Implementation:** src/e_jepa/m3.py provides bounded energy/integrity state variables, deterministic effort drain, nutrient-contact refill, impact damage, viability-change valence and a curiosity-plus-viability reward utility. See docs/m3_experiment.md.

**Current boundary:** this is a simulator-independent scaffold. No nutrient-site task, learned policy, resistance ablation or M3 viability comparison has been implemented. Its inputs must be derived from policy-visible actuator, tactile and IMU signals; nutrient contact must be an observable event.

**Gate:** compare matched resistance-enabled and resistance-ablated policies on held-out tasks and seeds. The resistance-enabled policy must achieve higher viability, while task completion and damage metrics are reported. The M3 gate remains open.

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
- Use at least five random seeds for headline results where compute permits.
- Report means, uncertainty intervals, ablations and failed runs.
