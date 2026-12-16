# Paper Plan — Embodied Self-Registration and Egocentric World Grounding

**Working title:** *Reciprocal Sensorimotor Verification: A Developmental Route to Embodied Self-Registration and Egocentric Spatial Grounding*  
**Alternative architecture title:** *E-JEPA: A Tactile–Proprioceptive–Vestibular Foundation for First-Person Robotic World Models*  
**Status:** outline only. No results or novelty claims are asserted.

## 1. Intended contribution

The paper should present a testable robotic foundation in which a system learns its body and surrounding world through action and sensory consequences. Its central proposed mechanism is reciprocal self-touch: one motor event produces coordinated changes at two body regions, supported by proprioceptive and efference-copy evidence. The system may use this structure to calibrate body-part relations, distinguish self-contact from external contact, and bind events into a temporally coherent sensorimotor state.

The paper then extends this body-grounded state into egocentric spatial continuity, gravity orientation, balance and external resistance learning. Visual and linguistic representations are treated as later predictive/conceptual overlays, not as substitutes for physical grounding.

## 2. Central claims — to be earned experimentally

**C1 — Reciprocal event evidence:** combining efference copy, proprioception and two-region tactile feedback improves self-touch event detection over partial-sensor baselines.

**C2 — Causal self/world partition:** the model can distinguish self-contact, external contact and passive disturbance under controlled interventions, without training on simulator contact labels.

**C3 — Functional temporal binding:** the model binds the two sensory sides of one event and retrieves its body/event structure after intervening movement.

**C4 — Body-relative continuity:** a learned body schema supports spatial predictions as the robot changes posture and orientation.

**C5 — Interaction-grounded prediction:** calibrated resistance and object-relative motion improve prediction of external interaction outcomes.

**C6 — Safety relevance:** body/world prediction improves constrained navigation and contact-force outcomes against meaningful baselines.

Do not claim that these results establish subjective selfhood, phenomenal presence or consciousness.

## 3. Proposed paper structure

### Abstract
Problem, embodied hypothesis, reciprocal sensorimotor mechanism, experimental setting, strongest validated results and limitations. Write only after confirmatory experiments.

### 1. Introduction
- Limits of passive observation for force, contact and body-relative action.
- Why robotic systems need a learned body model and a world model that moves with the body.
- Reciprocal self-touch as a potential calibration signal.
- Contributions and explicit empirical scope.

### 2. Related work
Organise by:
- reafference and sensorimotor prediction;
- tactile perception and active touch;
- body schema and multisensory integration;
- vestibular/inertial orientation and balance;
- egocentric spatial mapping and embodied navigation;
- JEPA/world-model predictive learning;
- robotic contact safety and constrained locomotion.

Use primary sources and current literature. Distinguish biological evidence, engineering analogies and the paper's own hypotheses.

### 3. Problem formulation
Define the streams:
- motor command/efference copy (u_t);
- proprioceptive state (q_t);
- tactile observations at body regions (i,j), (	au_t^i,	au_t^j);
- inertial state (v_t^{imu});
- event memory (m_t);
- external interaction action, calibrated force and object-relative outcome.

Define self-contact and external-contact tasks without providing hidden labels to the learner. Formalise event binding, self/world prediction and egocentric state update.

### 4. Architecture
- sensor calibration and timestamp alignment;
- body-part and sensor coordinate representation;
- reciprocal event encoder;
- self/world causal partition;
- temporal event memory;
- body-schema predictor;
- gravity/vestibular estimator;
- egocentric spatial state;
- resistance/action–reaction predictor;
- later multimodal predictive and language interfaces.

Include a clear distinction between executed physical state and imagined/planned rollout state if counterfactual planning is implemented.

### 5. Experimental environment and protocol
Describe the MuJoCo body, tactile sites, proprioception, IMU, external objects, controllable self-contact geometry, calibration fixtures and held-out configurations. Explain evaluation-only labels and leakage prevention.

### 6. Experiments
- E1 sensor calibration and timing.
- E2 reciprocal self-touch detection.
- E3 causal self/world discrimination and ablations.
- E4 temporal event binding and memory.
- E5 body-schema and aperture-clearance prediction.
- E6 gravity orientation, balance and perturbation recovery.
- E7 egocentric spatial continuity after translation/rotation.
- E8 resistance prediction with object-relative motion.
- E9 constrained navigation and contact safety.

Each experiment must state its hypothesis, training data, held-out conditions, baselines, metrics, uncertainty and pass/fail criterion.

### 7. Results
Report all confirmatory outcomes, including failures. Separate software validation from scientific validation. Include ablation tables and uncertainty intervals.

### 8. Discussion
What reciprocal sensing contributes; when it fails; what can be learned from self-touch versus external contact; relation between body schema and egocentric space; implications for robotics; limits of simulation transfer.

### 9. Limitations and claim boundaries
No direct evidence of phenomenal consciousness or subjective now. Simulator fidelity, sensor calibration, body morphology, contact observability, compute limits and sim-to-real transfer. Self-touch is a proposed useful signal, not a demonstrated necessary or sufficient condition for selfhood.

### 10. Conclusion
Summarise only the capabilities actually demonstrated and identify the next proof gate.

## 4. Figures to prepare

1. **Architecture overview:** body sensors → reciprocal event binding → body schema/self-world partition → egocentric spatial model → resistance model → later visual/language grounding.
2. **Self-touch event:** motor command and proprioceptive prediction aligned with tactile streams from two body regions.
3. **Causal controls:** self-contact, external contact, passive disturbance, asynchronous/shuffled contact.
4. **Body-centred spatial continuity:** same obstacle represented before and after body translation/rotation.
5. **Aperture task:** predicted body envelope, clearance and actual contact outcome.
6. **Evaluation design:** training streams separated from hidden simulator labels and held-out tests.

## 5. Claims-to-evidence table

| Claim | Required evidence | Not sufficient |
|---|---|---|
| Reciprocal evidence helps | Full model beats partial-sensor baselines on held-out trials | A diagram or correlation on training data |
| Self/world distinction | Intervention and held-out posture/contact tests | Simulator labels used in training |
| Functional now/event binding | Delayed retrieval and temporal-confound tests | Merely storing timestamps |
| Body schema | Generalisation to new postures/body perturbations | Hard-coded geometry alone |
| Egocentric space | Coherent predictions after movement and rotation | Static global map accuracy only |
| Resistance model | Held-out cross-probe force and object-motion prediction | Local pad deformation alone |
| Safety benefit | Matched task baselines and force/collision metrics | Successful demonstration video |

## 6. Publication strategy

Do not write one large paper claiming the full TE-JEPA architecture before the foundational experiments pass. Preferred sequence:

1. **Methods/benchmark paper:** reciprocal self-touch event detection, self/world causal discrimination and body-schema calibration.
2. **Follow-up paper:** egocentric spatial continuity, gravity/balance and resistance-grounded interaction.
3. **Architecture paper:** multimodal JEPA and language grounding only after those layers have measurable gains.

A single integrated paper is reasonable only if the experiments form a coherent validated story and compute permits adequate controls.

## 7. Writing and evidence rules

- Keep proposal, implementation, result and interpretation visibly separate.
- Cite primary literature for biological and computational background.
- Do not use philosophical authorities as empirical evidence.
- State whether every result is simulated or hardware-based.
- Publish code, configurations, seeds and evaluation scripts where possible.
- Never describe an illustrative target as an achieved result.
