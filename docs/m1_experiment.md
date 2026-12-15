# M1 — Free-space self-dynamics baseline

## Objective

Fit and measure the linear predictor for one-step proprioceptive dynamics:
s_t, a_t -> s_(t+1).

M1 does not train an object model or a contact detector. It establishes the
agent's expected body response before M2 uses prediction residuals to study
external interaction.

## Environment and collection

FreeSpaceEnvironment reuses the M0 articulated body and actuators but removes
the floor, boundary walls and movable objects from the compiled collision
world. Gravity remains active. The four tactile sensors are checked at both
ends of every transition; a sample is retained only when both touch vectors
are within the configured tolerance.

Motor commands are piecewise constant for eight simulation steps and sampled
uniformly from [-0.65, 0.65]. Each episode uses its own deterministic seed.

## Reproduce

pip install -e ".[dev]"
python scripts/run_m1.py --output-dir runs/m1

The default experiment uses training seeds 11–16 and held-out validation seeds
101–103. Train and validation seeds are checked for overlap before fitting.

## Dataset schema

| Field | Shape | Meaning |
|---|---:|---|
| state | N × 16 | 8 joint positions, then 8 joint velocities |
| action | N × 8 | normalized motor command |
| next_state | N × 16 | next proprioceptive state |
| seed | N | source episode seed |
| episode_step | N | zero-based transition index |

No object properties, simulator ground truth, or evaluation-only state are
stored in the learning dataset.

## Model and metrics

The baseline is ridge-regularized linear regression over concatenated current
proprioception and motor command. The validation report includes aggregate
RMSE/MAE, per-dimension RMSE/MAE, and persistence (predict current state
unchanged) RMSE. It also reports relative RMSE improvement over persistence;
a negative value means the learned predictor is worse.

Artifacts are written locally to the selected output directory:
train.npz, validation.npz, linear_model.npz, and metrics.json. They are
experiment outputs, not source files.

## Interpretation and limitations

A one-step fit is not evidence of a robust recurrent world model. The linear
model may underfit nonlinear actuator and joint dynamics. Validation is held
out by episode seed, but all episodes share the same body parameters and
simulation implementation. M1 does not establish locomotion, object
manipulation, contact recognition, or transfer to a physical robot.

The next justified step is to inspect measured residuals and decide whether a
small recurrent predictor is warranted. Do not introduce it before the linear
baseline has been run and characterised.
