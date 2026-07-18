# HPC DFT adaptive-controller training v1

Controller-compatible model trained from the completed 3,300-case fixed-strategy DFT benchmark. Labels use the existing early-warning logic: after five default-DIIS cycles, predict whether Newton should be selected because default fails or converges to a higher-energy solution than Newton.

## Leave-one-family-out validation

- samples: 3180
- families: 25
- needs_newton: 734
- accuracy: 0.853
- balanced_accuracy: 0.786
- newton_precision: 0.691
- newton_recall: 0.659

## Confusion matrix

| | Predicted default | Predicted Newton |
|---|---:|---:|
| True default | 2230 | 216 |
| True Newton | 250 | 484 |

## Artifacts

- Model: `models/hpc_dft_newton_rescue_controller_v1.joblib`
- Training report JSON: `work/hpc_analysis_fixed_v1/controller_train_report.json`
- Prefix cycles: 5
