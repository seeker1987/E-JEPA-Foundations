# Source Design and Engineering Decisions

This document records how the two supplied design notes inform the initial E-JEPA implementation. It distinguishes proposed research claims from engineering choices made for the first prototype.

## Source documents

1. **Tactile-First Enactive JEPA (TE-JEPA): A Sensorimotor Action–Reaction Architecture for Grounded Embodied Intelligence.** The earlier formulation centres a high-frequency bidirectional action–reaction loop, self/world separation, tactile-first development, later distal modalities and language, and counterfactual planning.
2. **A Developmental Route to the Resistance Significance Model.** The later working design note gives a more operational sequence: simulation/body setup; self and direction; contact and force; significance; additional senses; JEPA relations; language.

## Decisions adopted for this repository

### 1. Resistance is an action-conditioned response

The operational object of learning is not a passive appearance vector. An interaction consists of an applied action/force history (u(t)), a reaction force (f(t)), and resulting motion or deformation (y(t)). A useful representation (r) should help predict responses to *new actions* on the same object.

The first implementation uses transparent handcrafted features as a baseline. A learned resistance encoder is a later experiment, not yet implemented.

### 2. Contact is tested as a prediction residual

A free-space predictor (F) estimates the next sensory state from the current state and the agent's own action. The residual

`epsilon_t = s_(t+1) - F(s_t, a_t)`

is a candidate signal for external contact. The residual is not automatically a reliable contact label: sensor noise, model error and unmodelled actuator dynamics can produce false positives. It must be compared against raw-force thresholds and simulator contact flags used only for evaluation.

### 3. Active probing is necessary

A single push is generally insufficient to disentangle mass/inertia, friction and stiffness/damping. The agent must collect different response profiles through pressing, dragging, striking and changing probe direction and magnitude. Cross-probe prediction is the core test: a signature inferred from one interaction should predict the response to a different action.

### 4. Developmental order is a hypothesis

Both documents propose tactile/sensorimotor grounding before vision and language. The RSM note explicitly proposes testing whether this order reduces later sample requirements. This repository therefore treats tactile-first order as a falsifiable hypothesis, not an architectural axiom.

### 5. Significance is delayed until physical prediction works

The RSM note introduces viability-linked valence using energy and integrity variables. The first milestone excludes this layer. When introduced, it will be treated as a functional control signal; it will not be described as evidence of subjective feeling or consciousness.

### 6. JEPA relations and language are later stages

The relational predictor should operate on object/event latents, not require reconstruction of raw pixels or forces. Language alignment is deferred until the system has tested physical concepts and relations.

## Why the first body is deliberately small

The earlier TE-JEPA proposal describes a more elaborate tactile embodiment and multi-rate architecture. The later RSM note recommends a small articulated body, ant-like in spirit, with force-sensing pads. The first implementation should prefer the smallest body that can move, probe and manipulate objects. High DoF, dense tactile skins, vision rendering and audio synthesis are deferred until the core experiments justify them.

## Claims that remain unproven

- Self/world separation can be learned without labels from reafference or self-contact.
- Resistance signatures support robust object re-identification across probe conditions.
- Tactile-first training makes later vision/language learning more sample-efficient.
- Significance-weighted representation improves viability.
- Relational JEPA concepts emerge from resistance-grounded physical interactions.

These are research hypotheses. The repository will mark a claim as demonstrated only when a reproducible experiment, evaluation split and result are committed.
