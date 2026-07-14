# Model card: production_controller_v1

## Intended use

The controller predicts after five default-DIIS cycles whether a molecular
Kohn--Sham calculation should switch to a fresh-start Newton solver. It is a
research controller for PySCF, not a general guarantee of SCF convergence.

## Training and validation

- Development population: 500 PBE/def2-SVP bridge-stretched geometries from
  100 SCFbench molecular parents.
- Parent-disjoint split: 60 training, 20 calibration, 20 frozen test parents.
- Estimator: 400-tree balanced random forest.
- Operating threshold: 0.68, selected on calibration parents using estimated
  conditional runtime.
- Inputs: eight static molecular descriptors and eleven cycle-1--5 trajectory
  descriptors.

## Frozen-test performance

- Balanced accuracy: 0.869.
- Newton-needed recall: 0.773.
- Brier score: 0.0643.
- ROC area: 0.974.
- Ten-bin expected calibration error: 0.0783.
- Errors: 10 false negatives and 2 false positives among 100 geometries.

False negatives are protected by a late fresh-Newton fallback. False positives
remain scientifically safe if the final state agrees, but can waste time.

## Prospective evidence

On a five-parent, 15-geometry hard-OOD pilot, the frozen controller detected
all 7 default-DIIS failures and converged 15/15 calculations. This small pilot
does not establish broad open-shell or multi-functional generalization.

## Limitations

The model was trained on neutral, closed-shell PBE/def2-SVP calculations.
Predictions on charged, open-shell, transition-metal, hybrid-functional, or
larger-basis calculations are extrapolations. This frozen model uses the
original 19 features; the new commutator/idempotency and DFT-energy
diagnostics belong to the prospective physics-rule and multi-action
extension. The released 3,300-configuration DFT-SCF difficulty atlas is
designed to measure these limitations prospectively.

## Reproducibility

The serialized model is `models/production_controller_v1.joblib`. Calibration,
incorrect predictions, and permutation importance are recorded in
`work/production_model_diagnostics_v1.json`.
