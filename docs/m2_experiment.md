# M2 — Contact and resistance learning

## Source objective

The RSM design defines a resistance profile as the relation between an applied
action history u(t), reaction force f(t), and resulting motion/deformation
y(t). The learned resistance latent r should predict responses to actions
other than the probe that produced it.

The core identity signal during training is continuity of contact. Multiple
probes from one uninterrupted contact track are positives; probes from other
tracks provide contrastive negatives. Simulator object identity and physical
parameters are evaluation-only.

## Implemented research code

- src/e_jepa/m2.py
  - ProbeTrace: one action/force/motion window.
  - build_cross_probe_pairs: same-track positive pairs and different-track
    negative pairs. Object IDs and physical properties are not included.
  - ResistanceEncoder: a small learned tanh encoder trained with a
    cross-probe response-prediction objective and a contrastive distance loss.
  - evaluate_cross_probe: compares the learned predictor with a query-action
    only baseline.
  - evaluate_reidentification: top-1 retrieval across an interaction gap;
    object IDs are accessed only by this evaluator.
  - evaluate_nuisance_invariance: measures latent stability across probe
    direction, strength, contact location, posture or energy conditions.
  - evaluate_property_sensitivity: checks whether latent distance tracks
    differences in mass, friction, stiffness and damping.
  - evaluate_contact_detection: compares M1 prediction-residual scores with
    raw tactile-force magnitude on held-out contact labels.
- src/e_jepa/m2_data.py: extracts fixed-length windows from logged episodes
  using a sensor-derived contact mask. It includes a floor-only shear-threshold
  calibration heuristic and an evaluator that compares candidate masks with
  hidden MuJoCo object-contact labels. Evaluation labels are never used to
  construct training features or masks.
- scripts/train_m2.py: fits the encoder and saves weights plus a
  training-only report.
- tests/test_m2.py and tests/test_m2_data.py: synthetic contract tests.

## Data schema

Each probe contains:
- action: motor-command history, shape (T, A);
- force: three-axis quasi-static tactile-pad reaction-force estimate, shape (T, 3);
- motion: local tactile-skin deflection and its per-step change, shape (T, 6);
- contact_track_id: continuity identifier for one uninterrupted contact;
- probe_id: order of the probe within that contact track.

The probe builder uses non-overlapping windows from each continuous contact
segment. At least two windows per track and two tracks are required.

## Run

First create an M0 episode using EpisodeRecorder. Estimate a lateral shear
threshold from separate floor-only episodes, then create candidate masks from
normal touch force plus lateral pad deflection. Compare those candidates with
the evaluation-only object-contact labels before using them as training masks.
The helper is deliberately only a candidate detector: it can miss purely
normal contacts and has not been validated. Then extract windows:

    from e_jepa.m2_data import (
        estimate_floor_shear_threshold, derive_sensor_contact_candidates,
        evaluate_contact_candidates, extract_contact_probes, save_probe_traces,
    )

    # floor_only_deflection: (N, pads, 3), collected with object_count=0
    shear_threshold = estimate_floor_shear_threshold(floor_only_deflection)
    contact_mask = derive_sensor_contact_candidates(
        touch_force, pad_deflection, shear_threshold=shear_threshold
    )
    # Evaluate against separate simulator labels; never train on these labels.
    print(evaluate_contact_candidates(contact_mask, evaluation_contact_labels))

    traces = extract_contact_probes(
        "runs/episode.npz",
        contact_mask,
        window_steps=16,
    )
    save_probe_traces("runs/m2/probes.npz", traces)

For an initial sensor-calibration collection, run:

    python scripts/collect_m2_calibration.py --steps 1200 --seed 2026

This writes:
- floor-only sensor streams;
- object-interaction sensor streams;
- a separate evaluation file containing hidden MuJoCo pad/object contact labels;
- a JSON report comparing sensor-derived contact candidates with those labels.

The collector uses a scripted multi-leg excitation, not a learned or closed-loop
probing policy. If it records few or no object contacts, the excitation must be
redesigned before treating the dataset as useful. Evaluation labels must never
be merged into the training NPZ or used to create the training contact mask.

Fit the model only after a valid sensor-derived mask has been established:

    python scripts/train_m2.py --dataset runs/m2/probes.npz --output-dir runs/m2/model

The training command reports only training diagnostics. It does not report
held-out object re-identification or claim that the M2 gate has passed.

## Important measurement limitation

M0 now includes a compliant three-axis carriage behind each foot's tactile
pad. The policy observation exposes the carriage's x/y/z deflection and
velocity. A quasi-static three-axis reaction-force estimate is calculated from
the calibrated spring-damper relation (k x + c v). This estimate omits pad
inertia and should be calibrated against known applied loads before quantitative
material-property claims are made.

The M2 extractor uses that vector force estimate and local tactile-skin
deflection plus its per-step change. A floor-only calibration helper estimates
a threshold for lateral pad travel; a candidate mask requires both normal
touch load and lateral travel above this threshold. A separate evaluation-only
MuJoCo contact label reports whether each pad is touching a movable object,
excluding floor/wall contact, so false-positive and false-negative rates can
be measured without leaking labels into training.

This candidate detector is intentionally narrow: it may miss purely normal
contacts, and floor friction can still create lateral travel. It is not a
validated contact segmentation method. The tactile deformation channel is
still **local sensor deformation**, not a direct measurement of whole-object
displacement or object deformation. Object-relative motion remains an open
measurement problem; do not describe this channel as object motion.

Also, scalar foot touch includes support-surface contact. The contact mask must
exclude ordinary floor support and isolate object interaction using
policy-visible signals. Do not construct training masks from simulator object
IDs, object positions, mass, friction or stiffness. The current repository
does not yet provide a validated automatic object-contact segmentation method.

These limitations prevent a valid Stage 2 gate result at present. The new
compliant pad channels improve local tactile observability, but have not yet
been calibrated against known loads or validated on object interactions. The
next engineering work is to calibrate the pads, collect floor-only and
object-contact episodes, quantify false-positive/false-negative contact
segmentation, and add an independent object-relative motion channel if the
re-identification task requires it. Hidden object IDs and physical parameters
may be attached separately for evaluation, but must not enter feature
construction, pair labels, model fitting or training loss.

## Evaluation protocol

1. Freeze the M1 free-space predictor before generating residual-based contact
   scores. Compare residual and raw-touch AUROC on held-out contact labels.
2. Train on contact-track pairs, not simulator object IDs.
3. Evaluate cross-probe prediction on probe windows not used for fitting and
   compare against the query-only baseline.
4. Evaluate object re-identification across a gap with held-out objects. The
   illustrative RSM target is 10-way top-1 accuracy >= 90%; this is a
   preregistered target, not an achieved result.
5. Separately report invariance to location, direction, probe strength within
   the linear regime, posture and energy; and sensitivity to inertia/mass,
   friction, stiffness/damping, yielding, fixity and rebound.
6. Use at least five seeds for headline results where compute permits; report
   means, 95% intervals, ablations and failed runs.

## What is not yet implemented

- Active information-gain probe selection.
- A learned or closed-loop policy that deliberately presses, drags and strikes objects.
- A multi-seed calibration result showing acceptable floor false-positive and object-contact recall rates.
- Empirical pad-force calibration against known loads.
- A validated floor-support rejection/contact segmentation method.
- Direct object-relative motion/deformation sensing without leaking simulator state.
- A validated 10-way held-out-object re-identification result.
