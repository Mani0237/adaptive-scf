# Fixed-strategy HPC benchmark analysis v1

- Input: `/Users/Mani/Desktop/VS code/PySCF/adaptive-scf/work/hpc/fixed_complete.jsonl.gz`
- DFT cases: 3,300
- Complete six-strategy cases: 3,300
- Oracle-converged cases: 3,280/3,300 (99.4%)
- Oracle-unsolved cases: 20
- Electronic-solution disagreements (>1e-5 Ha): 472

## Strategy convergence

| Strategy | Converged / runs | Rate | Median wall s | Median cycles |
|---|---:|---:|---:|---:|
| default | 2663/3300 | 80.7% | 3.20 | 9.0 |
| damped | 2610/3300 | 79.1% | 3.66 | 11.0 |
| level_shift | 2091/3300 | 63.4% | 4.74 | 15.0 |
| adiis | 2490/3300 | 75.5% | 4.69 | 16.0 |
| ediis | 345/3300 | 10.5% | 4.62 | 31.0 |
| newton | 3278/3300 | 99.3% | 5.33 | 4.0 |

## Solver regimes

| Regime | Cases | Fraction |
|---|---:|---:|
| solver_selective_newton_converged | 2327 | 70.5% |
| newton_rescue | 616 | 18.7% |
| easy_all_methods | 335 | 10.2% |
| pathological_none_converged | 20 | 0.6% |
| non_newton_only_or_mixed | 1 | 0.0% |
| non_newton_default_only_or_mixed | 1 | 0.0% |

## Hardest families

| Family | Cases | Oracle unsolved | Mean strategy convergence | Newton-rescue cases |
|---|---:|---:|---:|---:|
| feo_quintet | 120 | 11 | 24.9% | 78 |
| cuo_doublet | 120 | 9 | 40.6% | 55 |
| glycine_intramolecular_proton_transfer | 130 | 0 | 36.5% | 78 |
| co | 120 | 0 | 44.2% | 58 |
| lif | 120 | 0 | 50.1% | 51 |
| biphenyl_torsion | 130 | 0 | 54.1% | 37 |
| f2 | 120 | 0 | 55.1% | 56 |
| hf | 120 | 0 | 55.6% | 43 |
| no_doublet | 120 | 0 | 57.5% | 28 |
| n2 | 120 | 0 | 61.5% | 29 |
| o2_triplet | 120 | 0 | 63.1% | 31 |
| cn_doublet | 120 | 0 | 63.6% | 24 |
| allyl_radical | 110 | 0 | 65.5% | 9 |
| oh_doublet | 120 | 0 | 72.8% | 10 |
| nh3_f2_charge_transfer | 130 | 0 | 75.4% | 5 |

## ML baseline: predicting Newton-rescue cases

- Target: label_newton_rescue
- Positive cases: 616/3300 (18.7%)
- Evaluation: 10 random family-grouped train/test splits; test families are held out.

| Model | ROC-AUC | PR-AUC | Brier | Balanced accuracy | F1 |
|---|---:|---:|---:|---:|---:|
| logistic_regression | 0.909 ± 0.038 | 0.647 ± 0.132 | 0.126 | 0.830 | 0.638 |
| random_forest | 0.926 ± 0.026 | 0.754 ± 0.069 | 0.086 | 0.782 | 0.665 |
| gradient_boosting | 0.889 ± 0.037 | 0.595 ± 0.150 | 0.115 | 0.761 | 0.596 |

## Largest electronic-solution disagreements

| Molecule | Spread (Ha) | Family | Functional | Basis | Spin |
|---|---:|---|---|---|---:|
| feo_quintet_stretch_4p00__b3lyp_def2-svp_grid3 | 10.27 | feo_quintet | b3lyp | def2-svp | 4 |
| feo_quintet_stretch_4p00__pbe0_def2-svp_grid3 | 10.2 | feo_quintet | pbe0 | def2-svp | 4 |
| feo_quintet_stretch_3p70__pbe0_def2-svp_grid3 | 10.17 | feo_quintet | pbe0 | def2-svp | 4 |
| feo_quintet_stretch_2p80__pbe0_def2-svp_grid3 | 10.03 | feo_quintet | pbe0 | def2-svp | 4 |
| cuo_doublet_stretch_4p00__b3lyp_def2-svp_grid3 | 2.527 | cuo_doublet | b3lyp | def2-svp | 1 |
| cuo_doublet_stretch_4p00__pbe0_def2-tzvp_grid3 | 2.192 | cuo_doublet | pbe0 | def2-tzvp | 1 |
| cuo_doublet_stretch_2p20__b3lyp_def2-svp_grid3 | 2.173 | cuo_doublet | b3lyp | def2-svp | 1 |
| no_doublet_stretch_4p00__lda_def2-svp_grid3 | 1.726 | no_doublet | lda | def2-svp | 1 |
| no_doublet_stretch_4p00__r2scan_def2-svp_grid3 | 1.699 | no_doublet | r2scan | def2-svp | 1 |
| no_doublet_stretch_4p00__pbe_def2-svp_grid3 | 1.691 | no_doublet | pbe | def2-svp | 1 |
| no_doublet_stretch_3p70__b3lyp_def2-svp_grid3 | 1.653 | no_doublet | b3lyp | def2-svp | 1 |
| no_doublet_stretch_3p70__pbe_def2-svp_grid3 | 1.648 | no_doublet | pbe | def2-svp | 1 |
| no_doublet_stretch_4p00__pbe0_def2-svp_grid3 | 1.646 | no_doublet | pbe0 | def2-svp | 1 |
| cuo_doublet_stretch_2p20__r2scan_def2-svp_grid3 | 1.628 | cuo_doublet | r2scan | def2-svp | 1 |
| no_doublet_stretch_4p00__b3lyp_def2-svp_grid3 | 1.622 | no_doublet | b3lyp | def2-svp | 1 |
