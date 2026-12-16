# M3 — Significance and viability scaffold

## Source objective

The RSM developmental design introduces two interoceptive variables:
- an energy store that drains with effort and refills at fixed nutrient sites;
- an integrity level that falls with violent impacts.

Primitive valence is the change in weighted viability: rising energy/integrity is positive, falling is negative, and no change is neutral. Policy reward combines this signal with curiosity. This is a functional control variable, not a claim about subjective feeling.

## Implemented scaffold

src/e_jepa/m3.py provides:
- InteroceptiveState: bounded normalized energy and integrity;
- ViabilityConfig: drain, refill, impact-damage and weighting parameters;
- update_interoception: deterministic state transition from normalized effort, impact and nutrient-contact signals;
- viability_score and viability_valence: weighted viability and its change;
- combine_intrinsic_reward: viability valence plus a weighted curiosity bonus.

Inputs are intentionally supplied by the caller. Effort and impact must be derived from policy-visible actuator/tactile/IMU signals. Nutrient contact must be an observable event. Do not use hidden simulator coordinates, object IDs, mass, friction or other ground truth.

## Current boundary

This is a simulator-independent state/reward scaffold. It is not yet wired into RSMEnvironment or a learned policy. The current environment has no nutrient sites, task objective, damage-avoidance controller or explicit resistance-conditioned action selection. In particular, a nutrient-contact boolean must not be generated from hidden simulator state.

## M3 experiment still required

1. Add a task with observable fixed nutrient sites and a route containing harmless and damaging alternatives.
2. Derive effort and impact signals from agent-visible channels; calibrate their scales before training.
3. Train matched policies with viability reward and curiosity, with curiosity-only and no-viability controls.
4. Compare resistance-enabled and resistance-ablated policies on identical held-out seeds and task layouts.
5. Report cumulative viability, task completion, energy depletion, integrity loss, collision/damage events and uncertainty intervals.
6. Freeze M2 representations for the first comparison; do not silently change the resistance encoder between conditions.

**Gate:** with the resistance representation available, the agent must achieve higher viability than with it ablated on preregistered tasks, including avoiding damaging obstacles and moving a light object off a route. This gate is not tested or passed by the current scaffold.

## Run

pytest
