# Initial Experiment Protocol

## H1 — Resistance signatures support re-identification

**Question:** can an encoder derived from self-generated action, force and motion identify a previously encountered object across a gap and across different probes?

**Inputs:** action history, tactile/contact force and observed motion. Do not provide object IDs or physical parameter labels to the learner.

**Evaluation:** 10-way top-1 re-identification on held-out object instances. The reference probe and query probe must differ in at least one controlled dimension (direction, magnitude or contact point).

**Baselines:**
1. random features;
2. handcrafted signature in e_jepa.rsm.ResistanceSignature;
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

## H5 — Viability and significance (M3)

**Question:** does a resistance representation improve the agent's ability to preserve energy and integrity while completing physical tasks?

**Conditions:** resistance-enabled policy; matched resistance-ablated policy; curiosity-only control; no-viability-reward control. Keep task layouts, training budget and evaluation seeds matched.

**Tasks:** avoid damaging obstacles and move a light object off a route while maintaining access to observable nutrient sites.

**Metrics:** cumulative weighted viability, final energy, final integrity, task completion, damage events, energy depletion and intervention/failure rate.

**Controls:** freeze the M2 encoder for the first comparison; do not expose hidden object parameters or coordinates to the policy. Report held-out-seed means and 95% intervals.

M3 is not demonstrated by the viability-state unit tests. The gate requires a trained policy experiment showing higher viability with resistance enabled than with resistance ablated.
