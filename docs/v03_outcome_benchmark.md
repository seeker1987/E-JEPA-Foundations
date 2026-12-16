# v0.3 pilot outcome benchmark

## Purpose

Measure whether a short history of observable pusher commands, pusher position/velocity, and touch force predicts subsequent object displacement on physical conditions withheld from training.

This is a predictive-utility check for the controlled fixture. It is not evidence that the model has learned a general resistance representation.

## Reproduction

After extracting the `v03-independent-push-pilot` artifact:

```bash
python scripts/benchmark_v03_outcomes.py \
  --data-dir runs/v0.3-independent \
  --output runs/v0.3-independent/benchmark.json
```

The benchmark uses a 10-step sensor history and predicts 3D object displacement at horizons of 10, 20, and 50 simulation steps. It compares a zero-displacement baseline with ridge regression. Standardisation is fitted on training samples only.

The split holds out every third `condition_id` (six of 18 conditions). All episodes and timesteps from a held-out condition remain in the test set. Hidden object position is used only as the evaluation target, never as an input feature.

## Latest pilot result (CI artifact, 180 episodes)

| Horizon | Zero baseline RMSE | Ridge RMSE | Ridge R² |
|---:|---:|---:|---:|
| 10 steps | 23.59 mm | 10.40 mm | 0.525 |
| 20 steps | 47.47 mm | 20.58 mm | 0.527 |
| 50 steps | 120.23 mm | 49.12 mm | 0.528 |

This result is from the latest Ubuntu CI run with 10 independently reset
episodes in each of 18 conditions. The 6 held-out conditions contain 60
episodes. The ridge model reduced test RMSE at all three horizons on this
split. Metrics are printed in the workflow log and saved in the artifact;
this benchmark does not report uncertainty intervals.

## Interpretation and limitations

- This is one fixed split and one pilot dataset, not a replicated multi-seed
  study across independently randomized schedules.
- The same ten nuisance seeds are matched across physical conditions. These
  blocks should be treated as the independent randomization units for
  uncertainty estimates.
- Timesteps within each episode are strongly temporally dependent; sample counts are not independent statistical replicates.
- The fixture is a 1D position-controlled pusher acting on a box. It does not establish articulated-body or general object interaction.
- The sensor feature set includes the commanded pusher position and measured pusher position/velocity plus touch force. It does not yet include calibrated 3D contact force.
- The benchmark tests outcome prediction, not resistance-property re-identification or cross-probe invariance.
- The held-out condition split is essential; random timestep splitting would leak near-duplicate temporal trajectories.

The fixed approach–push–hold–retract schedule remains a shortcut risk:
increasing episode count alone does not test whether touch contributes
information beyond command and pusher proprioception. M2.5 adds randomized
probes, matched input ablations, and held-out context and probe conditions.
