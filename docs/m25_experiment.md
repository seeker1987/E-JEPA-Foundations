# M2.5 — Randomized sensorimotor physics probes

## Research question

Does a history of tactile feedback improve prediction of the robot's future
sensorimotor response beyond motor commands and proprioception? Does a
sensor-only predictor transfer to an unseen gravity/surface context, probe
direction, or contact point?

This is a falsification pilot for action–reaction learning. It is not a
planetary robot demonstration, a complete physical ontology, or a JEPA
implementation.

## First-person input boundary

The predictor receives only:

- two-dimensional pusher position commands;
- measured pusher position and velocity;
- three-axis pad deformation, deformation velocity, and a calibrated
  spring-damper force estimate;
- pusher accelerometer and gyroscope signals.

The force estimate is computed from the simulated pad's observed three-axis
deflection and velocity using its known spring-damper constants (250 N/m and
2 N·s/m). It is a sensor model, not a force value read from MuJoCo contact
ground truth.

The target is the future value of those same observable sensor channels.
Neither object displacement nor simulator parameters are training targets.
The following values are kept in the separate evaluation archive and are used
only by split construction and evaluators: object position and velocity, mass,
friction, contact stiffness, gravity, ground friction, condition identity,
probe direction, contact point, episode ID and seed.

The evaluator also runs a supervised system-identification readout over
episode-level sensor summaries. That readout is a separate analysis tool: its
property labels are never passed to, or used to fit, the sensorimotor
predictor. Its scores measure whether physical-property information is
recoverable from the traces; they do not establish that the predictor itself
has learned those properties.

## Fixture and randomized probes

scripts/collect_m25_planetary_probes.py implements a small two-dimensional
MuJoCo box-pushing fixture. Each episode starts from a fresh reset. The motor
sequence is generated from an episode seed and varies waypoint depth,
directional drift, segment duration, pause length, and retract timing.
Matched probe/replicate seeds replay the same command trace across mechanical
conditions, allowing paired comparisons. The bootstrap keeps those seed
blocks intact.

The factorial sweep uses three levels each for object mass, object friction,
and contact stiffness, crossed with three planet-like contexts. Contexts
change gravity and floor friction together:

| Context | Gravity (m/s²) | Floor friction |
|---|---:|---:|
| low-g | 1.62 | 0.65 |
| mid-g | 3.71 | 0.35 |
| high-g | 9.81 | 1.00 |

Probes use 0°, 90°, and 45° directions and centered or 35 mm off-center
contact. The model receives no context or probe labels. Its IMU can measure
gravity directly; context transfer is therefore conditioned on an allowed
physical sensor reading.

## Comparisons and splits

scripts/benchmark_m25_physics.py fits a small ridge predictor with train-only
input and target normalization. The target is future pusher proprioception,
touch force, and IMU state. The same samples and splits are used for:

1. command only;
2. proprioception only;
3. touch only;
4. command plus proprioception;
5. command plus touch;
6. command, proprioception and touch;
7. command, proprioception and IMU;
8. all permitted inputs.

It reports training-mean and sensor-persistence baselines. Touch's incremental
value is measured by comparing command-plus-proprioception with
command-plus-proprioception-plus-touch, including a separate future-touch
error comparison.

The benchmark reports held-out physical-condition combinations, the complete
mid-g context, the 45° probe direction, and the off-center contact point.
It also holds out entire randomized action-seed blocks to measure transfer to
unseen probe schedules, even though matched traces appear in the training
conditions used for the other split analyses.
It also reports a few-shot context fit using one replicate seed block from
the held-out context, scored on the remaining seed blocks. Confidence
intervals resample the matched episode-seed block, not correlated timesteps.
They are conditional on the fitted training split and this simulator setup.

For physical-property identifiability, a separate evaluator fits a
train-only linear readout to sensor summaries and holds out one complete
mass, friction, or stiffness level at a time. It reports per-level error
against a training-mean baseline. A further held-out-combination benchmark
comes from the condition-held-out sensor predictor. Neither evaluation uses
hidden values as predictor inputs or prediction targets.

## Latest local pilot

The five-replicate pilot produced 2,430 episodes across 81 physical/context
conditions, six probe settings, and 30 matched randomized action-seed blocks.
The sensor archive contains only finite sensor streams; every episode recorded
at least 176 touch samples above 0.01 N. The held-out report uses
episode-seed-block bootstrap intervals with 500 resamples.

| Held-out test | Command + proprio RMSE | + touch RMSE | All inputs RMSE | Touch-added RMSE reduction, 95% CI |
|---|---:|---:|---:|---:|
| Physical condition combinations | 0.567 | 0.310 | 0.273 | 0.244–0.266 |
| Gravity/floor context | 0.422 | 0.280 | 0.259 | 0.131–0.152 |
| Probe direction (45°) | 0.614 | 0.320 | 0.280 | 0.277–0.307 |
| Contact point (35 mm offset) | 0.574 | 0.319 | 0.282 | 0.236–0.271 |
| Randomized action-seed blocks | 0.559 | 0.284 | 0.243 | 0.247–0.300 |

Errors are normalized across the future sensor channels using scales fitted
on each training split. The positive paired intervals support added tactile
predictive information in this fixture, including the held-out probe and
context conditions. They do not establish a general resistance representation.

The evaluation-only parameter readout was inconsistent: it beat the
training-mean baseline for some held-out mass and stiffness values, but not
for others; friction was not consistently recovered. The friction midpoint
had a perfect training-mean baseline, so relative reduction is undefined.
The physical-property identification criterion therefore **fails this
pilot**. M2.5 is not passed.

## Reproduction

    pip install -e ".[dev]"
    python scripts/collect_m25_planetary_probes.py \
      --output-dir runs/m2.5-planetary --episodes-per-condition 5
    python scripts/benchmark_m25_physics.py \
      --data-dir runs/m2.5-planetary \
      --output runs/m2.5-planetary/benchmark.json
    pytest

The collection writes sensor_inputs.npz, evaluation_only.npz, and report.json.
CI runs the same collector and benchmark with five randomized replicate seeds
and uploads the report and data as an artifact. The checked-in pilot above was
collected with the default base seed; rerun its command sequence to reproduce
the same machine-readable report.

## Interpretation boundary

- A lower error with touch supports its predictive utility for these signals
  and this fixture. It does not by itself prove a causal mechanism or a
  transferable resistance representation.
- The post-hoc property readout measures information in the sensor traces.
  It does not show that an unsupervised learner has acquired a usable
  parameter ontology.
- Gravity and floor friction co-vary in the three contexts, so a context
  result cannot attribute transfer to either factor alone.
- The action predictor is a linear baseline. It is not the proposed
  foundation model, and no foundation-model capacity claim follows from it.
- Cross-direction and contact-point splits are limited to the square-pusher
  fixture. They do not establish transfer across robots, materials, terrain
  geometries, atmospheres, or planets.
- The parameter sweep is finite. A successful result would motivate a later
  test with independently crossed planetary factors and hardware-relevant
  dynamics; a failed result is evidence against the tested hypothesis.

## M2.5 acceptance

Do not mark M2.5 passed unless:

- randomized sequences remove schedule shortcuts and remain reproducible;
- transfer to held-out action-seed blocks shows that results do not depend on
  memorizing a small set of command trajectories;
- touch reduces held-out sensor-response error beyond command and
  proprioception, with an episode-seed-block interval supporting the gain;
- mass, friction and stiffness show separate held-out-level information,
  rather than only predicting displacement;
- transfer holds on held-out physical combinations, gravity context,
  direction and contact point;
- results replicate across independent randomized seed blocks; and
- tests show that hidden state and parameter labels never enter predictor
  inputs or targets.

A negative or ambiguous result leaves the gate open and narrows the next
experiment; it is not a reason to increase model size.
