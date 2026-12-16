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
  using a separately supplied sensor-derived contact mask. Training datasets
  omit object IDs and physical properties.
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

First create an M0 episode using EpisodeRecorder. Prepare a boolean
contact_mask array of shape (episode_steps, tactile_pads), based on
policy-visible sensor signals, then extract windows:

    from e_jepa.m2_data import extract_contact_probes, save_probe_traces

    traces = extract_contact_probes(
        "runs/episode.npz",
        contact_mask,
        window_steps=16,
    )
    save_probe_traces("runs/m2/probes.npz", traces)

Fit the model:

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
deflection plus its per-step change. This is a better sensor-side response
channel than body-proprioception change, but it is still **local sensor
deformation**, not a direct measurement of whole-object displacement or
object deformation. Object-relative motion remains an open measurement
problem; do not describe this channel as object motion.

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
- A validated policy that deliberately presses, drags and strikes objects.
- Validated pad-force calibration and floor-support rejection.
- Direct object-relative motion/deformation sensing without leaking simulator state.
- A validated 10-way held-out-object re-identification result.
