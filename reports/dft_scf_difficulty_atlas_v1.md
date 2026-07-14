# DFT-SCF difficulty atlas v1

This atlas reframes the project around the central research question:

> Can early DFT-SCF trajectories predict solver difficulty across chemically
> diverse density-functional calculations?

## Scale

- Manifest: `data/dft_scf_difficulty_atlas_v1.jsonl`
- Transfer splits: `data/dft_scf_difficulty_transfer_splits_v1.json`
- Validation: `work/dft_scf_difficulty_atlas_validation_v1.json`
- Base geometries: 330
- DFT input configurations: 3,300
- Policies: default, damped DIIS, level shifting, ADIIS, EDIIS, Newton,
  default--EDIIS--ADIIS--Newton cascade, physics-rule controller, learned
  adaptive controller
- Planned SCF evaluations: 29,700

With the separate orbital-Hessian stability audit and DFT-grid audit, the
prospective workload is 31,988 calculations.

## Chemical coverage

The atlas crosses LDA, PBE, B3LYP, PBE0, and r²SCAN with def2-SVP and
def2-TZVP. It contains neutral, cationic, and anionic systems; closed-shell,
doublet, triplet, and quintet states; and the following mechanism classes:

- bond breaking;
- torsional rotations;
- ethylene twisting;
- proton transfer;
- charge-transfer separation;
- open-shell bending/delocalization;
- larger organic molecules; and
- simple transition-metal bond stretches.

## Transfer tests

The split file preregisters:

- family-held-out train/calibration/test evaluation;
- small closed-shell to large/open-shell transfer;
- closed-shell to open-shell transfer;
- bond/torsion to proton-transfer and charge-transfer transfer;
- semilocal to hybrid DFA transfer;
- PBE to r²SCAN transfer; and
- def2-SVP to def2-TZVP basis transfer.

## Interpretation layer

The final analysis should combine:

- calibration curves and Brier score from `adaptive-scf diagnose-model`;
- permutation importance and optional SHAP summaries;
- feature ablation, including a DFT-feature ablation;
- random forest, logistic regression, histogram gradient boosting, and optional
  XGBoost/LightGBM model comparisons; and
- `adaptive-scf analyze-failure-modes`, which classifies default-SCF difficulty
  into small-gap/near-degeneracy, oscillatory fixed-point behavior, spin
  contamination, bond-breaking, proton-transfer, charge-transfer, open-shell,
  and unclassified nonconvergence categories.

## Publication status

The atlas is validated and ready for HPC execution. It is not yet a completed
result. The paper should claim only the local pilots until the full atlas has
finished and passed convergence, state-validation, transfer, calibration, and
resource-accounting analyses.
