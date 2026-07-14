# Frozen production ablations

## Protocol

- Same frozen 60/20/20 parent train/calibration/test split as the primary model
- Probability threshold selected independently on calibration parents for each
  variant
- Final comparison on 100 geometries from 20 held-out test parents
- No new DFT calculations
- Classification and decision metrics are primary; replay-cost estimates are
  secondary because live experiments showed replay timing bias

## Results

| Variant | Balanced accuracy | Newton recall | Late fallbacks | Early Newton | Replay mean (s) |
|---|---:|---:|---:|---:|---:|
| Full random forest | 0.869 | 0.773 | 10 | 36 | 23.77 |
| Trajectory only | **0.924** | **0.955** | **2** | 48 | **23.08** |
| Static only | 0.545 | 0.500 | 22 | 45 | 27.80 |
| Without density features | **0.924** | **0.955** | **2** | 48 | 23.09 |
| Without gap features | 0.871 | 0.795 | 9 | 38 | 23.54 |
| Without energy features | 0.862 | 0.795 | 9 | 39 | 23.82 |
| Without gradient features | 0.891 | 0.818 | 8 | 38 | 23.60 |
| Full logistic regression | 0.899 | 0.886 | 5 | 44 | 23.41 |

## Interpretation

Early SCF trajectory information is the principal source of predictive power.
Static molecular descriptors alone are close to chance and incur many late
fallbacks. Removing any single dynamic feature family does not collapse
performance, indicating substantial redundancy among energy, gradient,
density-change, and gap signals.

The trajectory-only random forest is the strongest post hoc variant on this
test split, and the linear logistic model is competitive. These variants were
examined after the primary frozen test and must not replace the preregistered
full random forest in headline claims without a new independent validation
set. They instead support two conclusions:

1. the controller is learning SCF dynamics rather than molecular identity;
2. the effect is not dependent on one model class or one diagnostic.

## Publication use

Present the full random forest as the frozen primary model. Present these
ablations as secondary evidence and explicitly label the trajectory-only
improvement as a hypothesis for future validation.
