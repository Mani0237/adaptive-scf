# Frozen production evaluation

## Protocol

- 500 distorted geometries from 100 independent SCFbench parent molecules
- Five bridge-stretch factors per parent
- Parent-disjoint 60/20/20 train/calibration/test split
- Every 8–17 atom size stratum contributes 6/2/2 parents
- Split seed: `20260702`; the split uses only parent identity and atom count
- Controller features are restricted to the first five default-DIIS cycles
- Random-forest model fitted only on training parents
- Probability and heuristic thresholds selected only on calibration parents
- Final metrics evaluated once on 20 untouched test parents (100 geometries)
- Late fresh-start Newton fallback is enabled for reliability
- Uncertainty is estimated by 10,000 paired bootstrap resamples of test parents

Frozen artifacts:

- `data/production_parent_splits_v1.json`
- `models/production_controller_v1.joblib`
- `work/production_policy_evaluation_v1.json`

## Held-out test results

| Policy | Converged | Mean (s) | Median (s) | P95 (s) | Early Newton | Late fallback |
|---|---:|---:|---:|---:|---:|---:|
| Cost-sensitive ML | 100/100 | **23.77** | **12.47** | 91.30 | 36 | 10 |
| Density-change heuristic | 100/100 | 24.57 | 13.53 | 91.30 | 33 | 15 |
| Small-gap heuristic | 100/100 | 24.76 | 13.61 | 91.30 | 51 | 6 |
| Gradient heuristic | 100/100 | 25.01 | 16.78 | 85.83 | 49 | 8 |
| Energy-residual heuristic | 100/100 | 25.45 | 17.22 | 85.83 | 52 | 8 |
| Default then late fallback | 100/100 | 29.05 | 15.31 | 112.06 | 0 | 44 |
| Newton after five-cycle prefix | 100/100 | 28.83 | 22.65 | 85.83 | 100 | 0 |
| Fresh Newton | 100/100 | 26.50 | 19.89 | 82.91 | — | — |

The density-change rule was the best heuristic selected on the calibration
set. On the untouched test set, ML reduced mean cost by 0.80 seconds per
geometry (3.3%). The paired parent-bootstrap 95% confidence interval for
ML minus the heuristic is `[-1.64, -0.09]` seconds, with bootstrap probability
0.989 that ML is faster.

Relative to default followed by late fallback, ML reduced mean cost by 5.29
seconds (18.2%); the paired 95% interval is `[-7.45, -3.51]` seconds. Relative
to fresh Newton, ML reduced mean cost by 2.74 seconds (10.3%).

## Interpretation

This is the first result that supports the central paper claim: on strictly
parent-held-out molecules, a learned early controller preserves 100% eventual
convergence while reducing mean wall-clock cost relative to both fresh Newton
and the strongest calibration-selected scalar heuristic.

The claim must remain narrow. These are replay-based cost estimates assembled
from measured default and fresh-Newton trajectories. A subsequent live frozen
test confirmed 100/100 convergence, identical decisions, and exact reference
energies, but measured mean 29.16 seconds and P95 125.18 seconds. The replay
model therefore underestimates live cost and cannot support the final timing
claim. See `reports/live_frozen_test_v1.md`.

## Publication gates still open

1. Run randomized, interleaved paired timing blocks for adaptive, fresh
   Newton, and the strongest heuristic.
2. Add a tail-risk-aware calibration objective and report the mean/P95
   tradeoff without retuning on test data.
3. Evaluate size transfer on the independent 26–35 atom SCFbench OOD subset.
4. Repeat the frozen protocol across multiple split seeds as a sensitivity
   analysis while retaining this split as the primary test.
5. Add feature and training-size ablations, environment capture, and a
   manuscript-quality figure/table pipeline.

## Current publication assessment

The result is promising but not submission-ready. Live reliability is
confirmed; paired timing and OOD transfer are the two essential remaining
gates.
