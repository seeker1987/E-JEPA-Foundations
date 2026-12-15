# Initial Experiment Protocol

## H1 — Resistance signatures support re-identification

**Question:** can an encoder derived from self-generated action, force and motion identify a previously encountered object across a gap and across different probes?

**Inputs:** action history, tactile/contact force and observed motion. Do not provide object IDs or physical parameter labels to the learner.

**Evaluation:** 10-way top-1 re-identification on held-out object instances. The reference probe and query probe must differ in at least one controlled dimension (direction, magnitude or contact point).

**Baselines:**
1. random features;
2. handcrafted signature in `e_jepa.rsm.ResistanceSignature`;
3. supervised physical-parameter upper bound;
4. classical system-identification baseline where appropriate.

**Report:** accuracy, chance level, confidence intervals, invariance gap across probe conditions, and parameter-wise generalisation.

## H2 — Residual contact detection

**Question:** does deviation from a free-space dynamics prediction detect contact better than a raw-force threshold?

**Metrics:** precision, recall, F1, false-positive rate during free motion, detection delay.

**Comparisons:** prediction residual, raw-force threshold, simulator contact flag as an evaluation-only upper bound.

## H3 — Active probing resolves physical confounds

**Question:** do multiple selected probes improve separation of mass, friction and stiffness compared with a single push?

Compare:
- one fixed push;
- a fixed multi-probe sequence;
- an information-gain or ensemble-disagreement probe policy.

Include held-out combinations of physical parameters. Do not assume one push uniquely identifies all physical properties.

## H4 — Developmental order

Only after H1–H3 are stable: compare touch-first, vision-first and matched-compute multimodal training. Measure examples and compute required to reach fixed downstream criteria.

## Data split and leakage controls

- Split by object instance, not by randomly sampled time window.
- Hold out combinations of physical parameters.
- Keep simulator ground truth out of policy observations and representation-learning targets.
- Tune thresholds on validation data only.
- Freeze the evaluation protocol before the final run.

## Reporting requirements

Every experiment record should include:
- commit hash;
- simulator and dependency versions;
- random seed;
- domain-randomisation ranges;
- train/validation/test object IDs;
- training steps and wall-clock time;
- metrics and confidence intervals;
- all ablations and failed runs.

No result should be described as demonstrated until the experiment has actually run and the logs are available.
