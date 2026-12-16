# E-JEPA Embodied Foundation: Research and Proof Plan

**Status:** research programme and preregistration scaffold; no new scientific result is claimed.  
**Repository baseline:** M0–M2 implementation branch, including the M2 tactile-observability work and M3 viability scaffold.  
**Purpose:** turn the RSM and TE-JEPA design proposals into a sequence of small, falsifiable experiments.

## 1. Research objective

Build an embodied predictive system that learns a usable first-person model of its body and surrounding physical world through action and sensory consequences. It must distinguish self-generated bodily events from external interaction, maintain a temporally coherent body-centred spatial state, and predict the consequences of actions before execution.

The immediate research target is **functional embodied self-registration**, not a claim that a machine has phenomenal consciousness. The philosophical idea of touching–touched reciprocity motivates the experiments; the experiments measure sensorimotor capabilities.

## 2. Core working hypothesis

A robot can develop a more reliable body and world model when it learns from temporally aligned, reciprocal sensorimotor evidence:

- an efference copy of its motor command;
- proprioceptive evidence of the acting body's movement;
- tactile evidence at the initiating body region;
- tactile evidence at the receiving body region during self-contact;
- inertial/vestibular evidence of whole-body motion and orientation;
- memory linking these streams to one event and its subsequent consequences.

Self-touch is a particularly informative calibration case because two spatially distinct body regions participate in one contact event. It is not assumed that every self-touch produces two equally strong tactile signals, nor that dual signals alone prove selfhood. The system must learn the causal and temporal relationship and be tested against confounds.

## 3. Definitions

- **Body schema:** a predictive, updateable representation of body-part configuration, dimensions, reachable space and sensorimotor consequences.
- **Self-contact:** contact between two regions belonging to the same articulated agent.
- **External contact:** contact between the agent and an external body or surface.
- **Efference copy:** an internal copy of the issued motor command, available to predict self-generated sensory consequences.
- **Reciprocal contact evidence:** temporally related sensory changes at two body regions, interpreted together with motor and kinematic evidence.
- **Egocentric spatial state:** the state of relevant locations and objects expressed relative to the agent's current body pose and orientation.
- **Functional now:** a bounded temporal state that binds current sensory evidence, motor context and the latest event into one updateable estimate. This is an operational term, not a claim about subjective time.
- **Resistance representation:** a learned model of how external entities respond to applied actions, including reaction force and observable motion/deformation.

## 4. Architecture under test

The layers are conceptually distinct but should eventually exchange predictions bidirectionally.

1. **Sensorimotor body foundation:** motor commands, joint state, actuator effort, tactile arrays, IMU, gravity estimate and timestamps.
2. **Self-contact and body-schema learning:** discover body-part relationships and distinguish self-generated contact from external contact.
3. **Resistance and interaction model (RSM):** predict action-conditioned force and object-relative motion.
4. **Egocentric spatial-temporal model:** maintain a body-centred here/there representation as the robot moves, turns, crouches and returns.
5. **Multimodal predictive grounding:** add visual/audio features as predictions of already measurable physical and spatial states.
6. **Conceptual and language layer:** ground categories and words in persistent entities, properties, events and relations.

Language and appearance must not be used to solve early sensorimotor tests. The architecture must preserve provenance: a feature inferred from interaction must be distinguishable from one supplied by a label or pretrained semantic model.

## 5. Proof programme

### Proof P0 — Sensor validity and event synchronisation

**Question:** do all sensor channels have known coordinate frames, calibrated units, bounded latency and reliable timestamps?

- Calibrate joint encoders, tactile channels, actuator command/effort and IMU.
- Measure channel latency and clock alignment.
- Establish repeatability under no-contact, floor support, self-contact and external-contact conditions.
- Keep simulator contact labels and object state in a separate evaluation stream.

**Gate:** calibration errors, dropped samples, latency distributions and sensor noise are reported. No downstream self-touch claim proceeds with uncharacterised channels.

### Proof P1 — Reciprocal self-touch event detection

**Question:** can the system identify a self-touch event from motor, kinematic and two-region tactile correspondence without receiving a self-contact label during training?

Construct controlled trials:
- body region A deliberately contacts region B;
- A contacts an external object;
- an external object passively contacts A;
- A moves without contact;
- A and B receive independent or temporally shuffled contacts;
- self-contact occurs with different speeds, postures and force levels.

Compare:
1. motor-command only;
2. proprioception only;
3. tactile region A only;
4. tactile A+B without motor copy;
5. motor + proprioception + one tactile region;
6. full reciprocal sensorimotor model;
7. evaluation-only simulator-label upper bound.

**Gate:** held-out-seed and held-out-posture discrimination exceeds the strongest unimodal/partial baseline, with calibrated uncertainty and no use of simulator labels in training.

### Proof P2 — Self/world causal partition

**Question:** does the model distinguish self-contact from external contact and passive external disturbance, rather than merely detecting coincident touch?

Use interventions that break one expected relationship at a time:
- remove or delay the efference copy;
- perturb the receiving limb independently;
- replay tactile streams with shifted timestamps;
- alter contact location while preserving action;
- use externally imposed contact that resembles self-touch in force magnitude.

**Gate:** classification and event-source prediction remain robust on held-out configurations, and ablations show which evidence is necessary. If full reciprocal evidence does not improve on simpler baselines, revise the hypothesis.

### Proof P3 — Functional present-event binding and memory

**Question:** does the system bind the two sides of a contact event to one temporally localised event and preserve its consequences through a delay?

Tests:
- event onset/offset and temporal correspondence;
- distinguish simultaneous from delayed contacts;
- retrieve the event after intervening movement;
- predict which body regions participated and the resulting body configuration;
- test memory under changed posture and after a return to the same configuration.

**Gate:** event binding and retrieval exceed timestamp-only, nearest-neighbour and single-stream baselines. Report the temporal window and failure modes. This establishes functional temporal integration only; it does not prove phenomenal experience or a subjective feeling of now.

### Proof P4 — Body schema and body-relative prediction

**Question:** can the robot predict its own dimensions, configuration and reachable envelope from sensorimotor experience?

Tests:
- predict contact location for a commanded movement;
- estimate limb/torso configuration without vision;
- adapt after controlled changes to limb length or sensor placement;
- predict clearance through apertures and around obstacles;
- compare body-schema model with fixed geometric model and proprioception-only baseline.

**Gate:** prediction generalises to unseen postures and modest body-parameter changes; clearance decisions are evaluated for collision, unnecessary rejection and uncertainty.

### Proof P5 — Egocentric spatial continuity, gravity and balance

**Question:** does a body-centred spatial state remain coherent as the robot translates, rotates, crouches and returns?

Tests:
- estimate orientation relative to gravity from IMU fusion;
- distinguish body rotation from external object motion;
- remember obstacle/surface locations and re-express them after body movement;
- predict support, reachability and clearance;
- apply controlled pushes and measure balance recovery;
- compare inertial-only, proprioceptive-only and fused estimates.

**Gate:** spatial prediction and balance control outperform dead reckoning and single-sensor baselines on held-out trajectories and perturbations.

### Proof P6 — External resistance and object-relative motion

**Question:** does the resistance representation predict the response of an external object under a different probe?

Required measurements:
- calibrated force/torque at the contact;
- object-relative displacement or deformation independent of the robot's local tactile-pad deformation;
- probe action and contact geometry;
- separately stored evaluation-only physical parameters.

**Gate:** held-out cross-probe response prediction beats action-only and handcrafted baselines; report physical-property confounds and uncertainty. Do not define instance identity as the RSM objective: physically equivalent objects may be indistinguishable from the available probes.

### Proof P7 — Embodied safety and constrained navigation

**Question:** does the learned body/world model reduce harmful or infeasible actions?

Tasks:
- pass through narrow apertures with varied body postures;
- crawl under obstacles;
- avoid excessive force against compliant and rigid objects;
- respond safely to unexpected human-proxy contact;
- stop or request a safer action when uncertainty is high.

Metrics: collision rate, peak/contact impulse, force-limit violations, clearance error, task completion, unnecessary stops and calibrated abstention. Compare learned model, fixed-geometry planner, reactive collision avoidance and model ablations.

**Gate:** statistically supported improvement over baselines without trading safety for completion rate. Simulation results are not evidence of real-world safety; hardware validation requires separate risk controls.

## 6. Experimental discipline

- Pre-register hypotheses, primary metrics, exclusions and thresholds before confirmatory runs.
- Use separate train, validation and held-out test seeds; hold out body configurations, contact locations and environment layouts.
- Use at least five seeds for headline results where compute permits; report all seeds and confidence intervals.
- Include random, heuristic, unimodal, partial-sensor and oracle/evaluation-only baselines as appropriate.
- Keep simulator ground truth, object IDs, contact labels and physical parameters out of training observations, pair construction and loss.
- Separate exploratory runs from confirmatory runs.
- Preserve raw logs, configuration, code revision, random seeds and machine/runtime details.
- Report negative results and failed gates. Do not advance a stage by changing thresholds after seeing test results.
- A passing unit test proves software behaviour, not the research hypothesis.

## 7. Immediate engineering sequence

1. Complete M2 tactile calibration and contact-segmentation validation; add object-relative motion measurement.
2. Add a minimal two-region self-touch test fixture to MuJoCo, with evaluation labels isolated from policy observations.
3. Implement P0 sensor timing/calibration report.
4. Implement a transparent baseline for P1 (rules/logistic regression before a larger encoder).
5. Run the P1 ablation matrix and inspect failure cases.
6. Only after P1/P2, build functional event memory and the body-schema tests.
7. Extend to egocentric spatial continuity and gravity/balance.
8. Add visual prediction only after the non-visual spatial tests have frozen probes.

Do not expand the simulated body to a large humanoid or add high-frequency distributed tactile arrays yet. The current small MuJoCo body is sufficient to test the first causal claims.

## 8. What would falsify or force revision

- Dual-region self-touch evidence adds no predictive value beyond one tactile sensor and motor copy.
- The model relies on timing coincidence but fails under independent external contacts.
- Self/world separation collapses when posture, speed or contact location changes.
- Event memory is no better than a timestamp buffer or nearest-neighbour lookup.
- Body-relative predictions drift substantially after ordinary turns or posture changes.
- Apparent resistance learning disappears when local pad deformation is replaced by calibrated object-relative motion.
- Safety gains vanish against fixed-geometry or reactive baselines.

A failed gate is useful: it identifies which proposed mechanism is unsupported.

## 9. Claims boundary

The programme can establish sensor calibration, event detection, causal self/external discrimination, body-schema prediction, temporal event binding, egocentric spatial continuity, resistance prediction and simulated safety performance.

It cannot establish phenomenal consciousness, subjective feeling, phenomenal transparency, or a metaphysical subject. Those remain philosophical interpretations outside the current empirical proof programme.

## 10. Source relationship

This plan develops the RSM working design note's action-to-force/motion definition, free-space residual proposal, developmental staging, hidden-ground-truth discipline and experimental gates. It also takes the TE-JEPA proposal's reciprocal touching–touched loop, efference/afference pairing, self/world partition, nested sensorimotor timescales and predictive hierarchy as hypotheses to test. Where the source papers use phenomenal or consciousness-related language, this plan replaces it with operationally measurable claims rather than treating the interpretation as established.
