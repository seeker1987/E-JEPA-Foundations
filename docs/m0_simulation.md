# M0 — Simulation and Sensor Interface

## Source-aligned specification

The RSM developmental design specifies one small articulated, ant-style body with force-sensing pads; a flat floor under gravity; walls; and movable blocks, spheres and cylinders. Object mass, friction, stiffness and damping are randomised per episode. Shape and colour are sampled independently of physical parameters. The initial sensor set is proprioception, balance/IMU, pad contact force and an efference copy of the motor command. Ground-truth object parameters are reserved for evaluation and probing, not learner inputs or losses.

## Implementation in this repository

`RSMEnvironment` implements a headless MuJoCo environment with:

- A free-base torso and four two-joint legs (eight actuated joints).
- Four local touch sensors, one at each foot pad.
- IMU accelerometer and gyroscope sensors mounted on the torso.
- A flat floor, four boundary walls, and randomized movable objects.
- Per-episode object mass (0.15–8 kg), friction (0.15–2.0) and contact stiffness/damping solver parameters (300–5,000 and 5–80); shape and colour are independently sampled.
- Reset metadata records the MuJoCo version and active randomisation ranges.
- A fixed action vector in `[-1, 1]`, an efference-copy observation, and actuator output in step diagnostics.
- Seeded resets and an explicit evaluation-only method for hidden object parameters and object poses.

The policy-facing observation fields are:

| Field | Contents |
|---|---|
| `proprioception` | Eight joint angles followed by eight joint velocities |
| `imu_acceleration` | Three-axis torso accelerometer |
| `imu_angular_velocity` | Three-axis torso gyroscope |
| `touch_force` | One normal-force value per foot pad |
| `efference_copy` | The latest clipped motor command |

Actuator output is returned in diagnostic `info`, not in the policy observation. Ground-truth object identity and physical parameters are returned only by `get_evaluation_state()` and must not be passed into a learner.

## Run

```bash
pip install -e ".[dev]"
python examples/m0_smoke.py
pytest
```

The smoke script records aligned observations, actions, actuator outputs and timestamps in `runs/m0_smoke.npz`. It does not record simulator ground truth in that policy-stream file.

## M0 acceptance checks

- Seeded reset reproduces episode object parameters.
- All sensor streams have stable documented shapes and finite values.
- Commands, actuator outputs and resulting observations are separately available.
- Hidden object parameters are absent from policy observations.
- The environment runs headlessly and completes a seeded smoke episode.

## Known limitations

- This is an initial ant-style body, not a validated locomotion controller.
- Foot touch sensors provide scalar normal-force measurements, not full 3-D tactile arrays.
- The contact stiffness/damping mapping uses MuJoCo's direct-format contact solver parameters; it is a simulator control parameterisation, not a claim of exact material constitutive modelling.
- No policy, curiosity mechanism, learned body schema or resistance encoder is implemented in M0.
- MuJoCo compilation and runtime tests must pass in CI before this environment is treated as validated.
