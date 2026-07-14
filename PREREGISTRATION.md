# Prospective diverse-benchmark analysis plan

This plan is frozen before publication-scale cluster execution.

## Primary questions

1. Does the learned controller preserve state-valid convergence relative to
   the strongest non-ML comparator?
2. Among calculations that converge to electronically consistent solutions, does it
   reduce wall time and allocated core-hours?
3. How do convergence and cost change across functional, basis, failure mode,
   charge, spin, and molecular family?

## Primary endpoints

- Numerical and state-valid convergence over all 3,300 DFT difficulty-atlas
  configurations.
- Adaptive-minus-comparator wall time on jointly converged,
  energy-consistent calculations.
- Total measured wall hours and scheduler-reported CPU hours.
- Number of default failures rescued.

The primary non-ML comparators are the interpretable fixed-point-physics
controller and the default--EDIIS--ADIIS--Newton cascade. Newton and each
fixed strategy are secondary comparators.

## Exclusions

No attempted calculation is removed from convergence denominators. Timing
comparisons exclude only:

- missing paired records;
- a nonconverged member of the pair;
- missing final energy; or
- absolute final-energy disagreement greater than \(10^{-5}\) Hartree;
- dipole-vector disagreement greater than 0.1 D;
- maximum atomwise Mulliken-charge disagreement greater than 0.1 electron; or
- \(\langle S^2\rangle\) disagreement greater than 0.1.

Every exclusion and molecule ID will be reported. Crashes, timeouts, and
resource failures remain explicit outcomes and are rerun only under the same
prespecified resources.

## Statistical analysis

- Resampling unit: molecular parent family.
- Interval: two-sided 95% percentile interval from 10,000 clustered bootstrap
  resamples.
- Prespecified seed: 20260705.
- Sign convention: adaptive minus comparator; negative favors adaptive.
- Stratification: functional, basis, distortion type, family, charge, PySCF
  spin, and open/closed-shell class.

No threshold, feature set, solver stage, or stage length will be altered after
examining production outcomes. Any changed controller is a separately named
post hoc model and requires a new prospective evaluation.

The post-production physics-aware multi-action model uses the frozen
family-disjoint split in `data/publication_family_splits_v2.json`: 13 training,
4 calibration, and 5 test families. The test families isolate H4 degeneracy,
ethylene diradical formation, open-shell NO2 bending, proton transfer, and an
unseen transition-metal doublet.

The primary publication-scale DFT atlas uses the frozen family split in
`data/dft_scf_difficulty_transfer_splits_v1.json`: 9 training, 3 calibration,
and 14 test families. Prespecified transfer tests evaluate small-to-large or
open-shell extrapolation, closed-shell-to-open-shell extrapolation,
bond/torsion-to-proton/charge-transfer extrapolation, semilocal-to-hybrid DFA
transfer, GGA-to-r²SCAN transfer, and def2-SVP-to-def2-TZVP transfer.

## SCF difficulty taxonomy

Default-SCF outcomes are additionally classified into physically interpretable
difficulty categories before model interpretation:

- small HOMO-LUMO gap or near degeneracy;
- oscillatory fixed-point convergence;
- spin contamination;
- bond breaking or multireference-like stretching;
- proton transfer;
- charge transfer;
- open-shell difficulty; and
- unclassified nonconvergence.

This taxonomy is descriptive, not a post hoc exclusion rule. It is used to
explain which physical signatures drive model predictions and which regimes
remain failure modes.

## State validation

Final energies are compared against fresh Newton where available. For
open-shell calculations, \(\langle S^2\rangle\), expected
\(\langle S^2\rangle\), multiplicity, and spin contamination are retained.
Dipoles, Mulliken charge/spin populations, integrated electron counts, and DFT
energy components are also retained. Internal and external orbital-Hessian
stability are evaluated for default, Newton, physics-rule, and learned
policies over all 252 mechanistic conditions. Large state disagreements or
stability failures are analyzed individually.

## DFT quadrature audit

The separate 320-condition grid manifest crosses ten difficult geometries,
PBE/B3LYP/PBE0/r²SCAN, def2-SVP/def2-TZVP, and PySCF grid levels 1/2/3/5.
Grid level 5 is the fixed reference. Default, Newton, the physics-rule policy,
and the learned policy are run without modifying thresholds. A result is
grid-sensitive if either member does not converge, the absolute energy error
exceeds \(10^{-5}\) hartree, the dipole-vector error exceeds 0.05 D, or the
direct grid-integrated electron-count error exceeds \(10^{-4}\) electron.
Results are stratified by DFA, basis, policy, grid, and chemical mechanism.

## Resource accounting

All jobs use the same requested core count and software environment. The final
report includes node/CPU model, PySCF version, thread count, Slurm elapsed time,
`TotalCPU`, `CPUTimeRAW`, peak RSS, failures, and reruns. Both total resource
use and paired per-calculation differences are reported.
