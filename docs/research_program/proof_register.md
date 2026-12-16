# Proof Register — E-JEPA Embodied Foundation

This file is the running register for falsifiable claims. Status is updated only when the corresponding experiment is run and its artifacts are reviewed.

## Status vocabulary

- **NOT STARTED** — no implementation or data.
- **IMPLEMENTED / UNVALIDATED** — code exists; scientific behaviour has not been established.
- **EXPLORATORY** — pilot data exists; protocol or thresholds may still change.
- **CONFIRMATORY RUNNING** — frozen protocol and held-out evaluation are in progress.
- **PASS** — predeclared gate met on held-out data with baselines and uncertainty.
- **FAIL / REVISE** — gate not met or evidence contradicts the hypothesis.
- **BLOCKED** — a required sensor, dataset or dependency is missing.

No status may be set to PASS from unit tests alone.

## P0 — Sensor calibration and synchronisation

**Status:** IMPLEMENTED / UNVALIDATED (initial timestamp and channel instrumentation only).\n\nThe MuJoCo observation now exposes a torso touch channel alongside four limb touch channels and a simulation timestamp. This provides independently addressable torso/limb tactile streams for subsequent experiments. It does not yet demonstrate self-contact events, calibrated tactile force, channel latency, or reciprocal event detection.

**Required artifacts**
- calibration curves for each tactile site and actuator/force channel;
- IMU orientation/acceleration calibration;
- timestamp and latency report;
- repeatability/noise report;
- data dictionary with coordinate frames and units.

**Acceptance:** all channels have documented units, frames, latency and calibration uncertainty; dropped/misaligned samples are quantified.

## P1 — Reciprocal self-touch event detection

**Status:** NOT STARTED.

**Primary metric:** held-out self-touch event average precision and F1, plus calibration error.

**Baselines:** command-only, proprioception-only, each tactile site alone, tactile pair only, command + one tactile site, full model.

**Required controls:** asynchronous/shuffled streams, external contacts, passive disturbances, varied posture/speed/force.

**Acceptance:** full model improves over the strongest partial baseline on held-out seeds and postures; confidence intervals and false-positive rates are reported. Freeze threshold before confirmatory test.

## P2 — Self/world causal partition

**Status:** NOT STARTED.

**Primary metrics:** macro-F1 and per-class precision/recall for self-contact, external contact and passive disturbance; expected calibration error.

**Interventions:** remove/delay efference copy, independently perturb receiving limb, shift tactile timing, vary contact location and use external contacts matched in force.

**Acceptance:** performance remains above the strongest non-causal baseline under held-out interventions; ablation effects are reported.

## P3 — Functional event binding and memory

**Status:** NOT STARTED.

**Primary metrics:** event-pair association accuracy, temporal localisation error, delayed retrieval accuracy after intervening actions.

**Baselines:** timestamp buffer, nearest-neighbour event retrieval, single-stream memory.

**Acceptance:** learned event binding improves over simple baselines on held-out delays and postures. Do not interpret this as proof of phenomenal now.

## P4 — Body schema

**Status:** NOT STARTED.

**Primary metrics:** body-part configuration error, contact-location prediction error, reachable-envelope error, aperture-clearance error.

**Baselines:** fixed nominal geometry, proprioception-only predictor, learned model without self-touch calibration.

**Acceptance:** improvement on unseen postures and controlled body/sensor perturbations.

## P5 — Egocentric space, gravity and balance

**Status:** NOT STARTED.

**Primary metrics:** body-relative landmark prediction error after translation/rotation, gravity-direction error, balance recovery time, falls and collision rate.

**Baselines:** dead reckoning, IMU-only, proprioception-only, fused model without event memory.

**Acceptance:** fused model improves on held-out trajectories and perturbations; uncertainty and drift are reported.

## P6 — Resistance and object-relative outcome prediction

**Status:** BLOCKED pending calibrated force and object-relative motion.

**Primary metrics:** held-out force-trajectory error and object-relative displacement/deformation prediction error under a different probe.

**Baselines:** action-only, handcrafted physical-response features, single-probe model.

**Acceptance:** cross-probe prediction improves on baselines across held-out objects and parameter combinations. Instance identity is not the primary construct.

## P7 — Constrained navigation and contact safety

**Status:** NOT STARTED.

**Primary metrics:** collision rate, peak force/impulse, force-limit violations, clearance error, completion rate, unnecessary stop rate and calibrated abstention.

**Baselines:** fixed-geometry planner, reactive collision avoidance, learned model with self/world or body-schema components ablated.

**Acceptance:** improvement on safety metrics without unacceptable reduction in task completion, across held-out body configurations and layouts.

## Shared reporting checklist

- [ ] Protocol and primary metric frozen before confirmatory test.
- [ ] Train/validation/test seeds separated.
- [ ] Held-out configurations/layouts documented.
- [ ] No evaluation-only labels in training observations, pair construction or loss.
- [ ] Strongest simple baseline included.
- [ ] Ablations included.
- [ ] At least five seeds where compute permits; all seeds reported.
- [ ] Confidence intervals and calibration reported.
- [ ] Failed runs and exclusions documented.
- [ ] Code revision, config, environment and raw-data hashes recorded.
- [ ] Claims limited to the measured capability.

## Current first task

Before implementing a new neural architecture, add a minimal two-region self-touch fixture to the existing MuJoCo body and establish reliable sensor timing and calibration. Use a simple transparent classifier as the first baseline. This isolates whether reciprocal evidence contains useful information before investing in a JEPA encoder.
