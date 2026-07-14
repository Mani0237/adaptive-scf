# Benchmark card: dft_scf_difficulty_atlas_v1

## Purpose

This benchmark measures whether early DFT-SCF trajectories can predict solver
difficulty, electronic-state reliability, and useful adaptive interventions
outside the controller's training domain.

## Composition

- 330 base geometries and 3,300 DFT configurations.
- 26 chemical or mechanistic families.
- Functionals: LDA, PBE, B3LYP, PBE0, and r²SCAN.
- Basis sets: def2-SVP and def2-TZVP.
- Challenges: bond breaking, torsions, ethylene twisting, proton transfer,
  charge-transfer separation, open-shell bending/delocalization, larger
  organic molecules, and simple transition-metal bond stretches.
- Charges: -1, 0, and +1.
- PySCF spins: 0, 1, 2, and 4, covering closed shells, doublets, triplets, and
  quintets.

The main manifest is `data/dft_scf_difficulty_atlas_v1.jsonl`; the primary
family split and transfer tests are in
`data/dft_scf_difficulty_transfer_splits_v1.json`. The older
`data/publication_benchmark_matrix_v2.jsonl` remains as a smaller legacy
triage workload.

`data/dft_grid_sensitivity_audit_v1.jsonl` is a separate 320-condition
quadrature audit crossing difficult geometries, four functionals, both bases,
and PySCF grid levels 1, 2, 3, and 5.

## Policies

1. Default DIIS.
2. Damped DIIS.
3. Level-shifted DIIS.
4. ADIIS.
5. EDIIS.
6. Fresh Newton.
7. Rule-based default--EDIIS--ADIIS--Newton cascade.
8. Fixed interpretable physics-rule adaptive controller.
9. Frozen learned adaptive controller.

The main atlas contains 29,700 policy evaluations. A four-policy
orbital-Hessian audit adds 1,008 evaluations on the mechanistic subset. Four
policies on the grid audit add 1,280 evaluations, for 31,988 preregistered
calculations in total.

## Transfer tests

The atlas preregisters:

- family-held-out train/calibration/test evaluation;
- small closed-shell to large/open-shell transfer;
- closed-shell to open-shell transfer;
- bond/torsion to proton-transfer and charge-transfer transfer;
- semilocal to hybrid DFA transfer;
- PBE to r²SCAN transfer; and
- def2-SVP to def2-TZVP basis transfer.

## Validation and reporting

`adaptive-scf validate-diverse` checks unique IDs, element symbols,
electron/spin parity, and manifest metadata. `adaptive-scf analyze-diverse`
checks record coverage and reports convergence, wall time, estimated
core-hours, Newton-referenced energy agreement, dipole and population
agreement, spin diagnostics, orbital stability, and results by functional,
basis, distortion, family, charge, spin, and shell class.

`adaptive-scf diagnose-model` reports calibration, Brier score, permutation
importance, optional SHAP summaries, and incorrect predictions.
`adaptive-scf analyze-failure-modes` classifies default-SCF difficulty into
small-gap/near-degenerate, oscillatory, spin-contaminated, bond-breaking,
proton-transfer, charge-transfer, open-shell, and unclassified nonconvergence
categories. `adaptive-scf analyze-grid-audit` additionally reports energy,
dipole, and direct grid-integrated electron-count errors against grid level 5.

Adaptive timing comparisons exclude nonconverged or state-discordant pairs and
use parent-clustered bootstrap intervals. A state disagreement is defined
prospectively by energy, dipole, Mulliken-charge, or spin thresholds. Scheduler
`TotalCPU` must be reported alongside wall-time-derived core-hours.

## Known limitations

This is a curated stress benchmark, not a prevalence-weighted sample of routine
quantum-chemistry workloads. Its transition-metal component is deliberately
small, and final-state agreement requires more than energy alone in systems
with competing states. Spin contamination and anomalous state changes must be
discussed rather than silently averaged.
