# Law-grounded physics stimulator

## Purpose

The M2.5 MuJoCo pilot showed that tactile sensing improves prediction of
future sensor response, while its post-hoc readout did not consistently
recover mass, friction, and stiffness. This component adds controlled physical
probes whose action profiles are chosen to expose those differences.

The simulator knows the candidate worlds. The learner-facing archive contains
only applied-force commands, robot position/velocity, tactile force, and an
idealized IMU stream. Object state and physical parameters go in a separate
evaluation archive. The `rank_stimuli` function uses a private ensemble of
candidate worlds to rank probes by expected sensor-trace disagreement, subject
to force, speed, and travel limits. This is a transparent design heuristic,
not a learned ontology or a Bayesian posterior. The local generation run
produced 324 world settings, five probes per setting, and 1,620 episodes. That
run validates data generation; active probe ranking has not yet been shown to
improve parameter identification over random probe selection.

## Implemented physical model

This first engine covers low-speed, one-dimensional translation on a level
surface. The world is advanced with semi-implicit Euler at a configurable
timestep. Its equations are:

```text
robot:  m_r * a_r = commanded_force - contact_force - b_r * v_r
object: m_o * a_o = contact_force + surface_friction_force
contact_force = max(0, k * overlap + c * relative_velocity)
friction_limit = mu * m_o * g
```

The friction model handles static balance below the Coulomb threshold and
opposes motion once the object slides. Gravity affects both the idealized
IMU's fixed-frame reading and the normal force used for friction. The
independent world sweep varies mass, friction, gravity, contact stiffness, and
contact damping; gravity includes zero-g.

## Stimulus library

- **Gravity reference:** measures the fixed-frame IMU baseline.
- **Impulse and coast:** tests inertial response and dissipation after effort
  stops.
- **Friction threshold sweep:** applies several force levels, then observes
  motion after release.
- **Compliance rate reversal:** changes the push rate and direction to expose
  stiffness and damping.
- **Surface direction reversal:** probes friction and slip under reversal.

`run_physics_stimuli.py` collects the full crossed grid and stores
`sensor_inputs.npz`, `evaluation_only.npz`, and `report.json`. Probe ranking
compares the predicted first-person streams under candidate world hypotheses.
Stimulus IDs and hidden state remain outside the sensor archive.

## Reproduction

```bash
pip install -e ".[dev]"
python scripts/run_physics_stimuli.py \
  --output-dir runs/physics-stimuli \
  --replicates 1
pytest
```

The default grid has 324 combinations (three masses, three friction values,
four gravity values, three contact stiffnesses, and three damping values),
five probe profiles, and one replicate per world/probe pair.

## Coverage boundary

This is a reduced-order classical mechanics stimulus engine. It does not
implement rotational or articulated dynamics, three-dimensional contact,
granular regolith, fluids or atmospheres, thermal or chemical effects,
electromagnetism, radiation, relativity, or quantum physics. Its idealized
force-controlled actuator and IMU omit calibration error, orientation,
latency, and sensor noise. MuJoCo's separate 2D pilot remains the contact
benchmark; neither simulator establishes planetary or hardware transfer.

The next physics modules should add rotation and torque, articulated contact,
then granular terrain and environmental effects as separate controlled
experiments. Each module needs conservation/law checks, sensor-only transfer
tests, and simulator-to-hardware validation before its coverage is claimed.
