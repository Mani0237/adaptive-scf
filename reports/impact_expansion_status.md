# Impact expansion status

## Completed evidence

- Frozen 100-geometry, 300-pair adaptive-versus-Newton timing benchmark.
- Parent-clustered inference and full-population ML-versus-heuristic projection.
- Independent 26–35 atom size-transfer timing benchmark.
- Prospective hard-OOD pilot: 7/7 default failures detected and 15/15 adaptive
  calculations converged across five unseen larger parents.
- Calibration diagnostics, Brier score, reliability curve, permutation
  importance, and explicit false-positive/false-negative records.
- Random-forest, logistic-regression, and histogram-gradient-boosting
  comparisons.
- Stronger fixed baselines plus a default–EDIIS–ADIIS–Newton cascade.
- Workflow, calibration/interpretability, and hard-OOD figures.
- Validated DFT-SCF difficulty-atlas generator and transfer splits.

## Ready, but awaiting cluster execution

- 3,300 DFT configurations from 330 base geometries across LDA, PBE, B3LYP,
  PBE0, r²SCAN, two basis sets, mechanistic and chemical-diversity challenges,
  charged systems, and open shells.
- Six fixed policies, a cascade, a physics-rule controller, and the frozen
  adaptive controller: 29,700 main policy evaluations.
- A 1,008-evaluation orbital-Hessian stability audit on 252 mechanistic
  conditions.
- A 1,280-evaluation DFT quadrature audit with energy, dipole, and directly
  integrated electron-count endpoints.
- Family, chemistry-domain, functional, and basis transfer tests.
- Failure-mode taxonomy for small-gap, oscillatory, spin-contaminated,
  bond-breaking, proton-transfer, charge-transfer, and open-shell cases.
- Resumable Slurm arrays, shard merging, and CPU-hour accounting instructions.

## Required before claiming the broad benchmark

1. Run all Slurm arrays on one documented hardware platform.
2. Re-run failed or preempted shards and validate converged-state energies.
3. Analyze by parent, functional, basis, challenge mode, charge, and spin.
4. Add randomized timing repetitions for a prespecified representative subset.
5. Report total CPU-hours, wall-clock savings, failures rescued, and confidence
   intervals.

Until those steps are complete, the manuscript must describe this matrix as a
prospective protocol rather than completed evidence.
