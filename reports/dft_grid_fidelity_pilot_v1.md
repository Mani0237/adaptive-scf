# DFT numerical-fidelity pilot

## Purpose

This local pilot checks whether the expanded benchmark can distinguish three
different outcomes: SCF nonconvergence, convergence to a different electronic
state, and convergence with inadequate density-functional quadrature.

## Design

- Systems: doublet NO2 at 134° and ethylene at 90° torsion.
- DFAs: PBE and r²SCAN for NO2; PBE and PBE0 for ethylene.
- Basis: def2-SVP.
- PySCF grid levels: 1, 2, 3, and 5.
- Solver: default DIIS, 50-cycle limit.
- Reference: grid level 5.
- Thresholds: \(10^{-5}\) hartree in energy, 0.05 D in dipole-vector norm,
  and \(10^{-4}\) electron in direct grid integration.

## Results

| System and DFA | Grid 1 energy error (Ha) | Grid 2 error (Ha) | Grid 3 error (Ha) | SCF outcome |
|---|---:|---:|---:|---|
| NO2 / PBE | 8.31e-6 | 7.79e-7 | 8.19e-7 | converged at all grids |
| NO2 / r²SCAN | 5.08e-5 | 1.08e-4 | 8.42e-7 | converged at all grids |
| 90° ethylene / PBE0 | 2.57e-5 | 5.06e-7 | 1.15e-7 | converged at all grids |
| 90° ethylene / PBE | — | — | — | failed at all grids |

For PBE0 ethylene, the grid-integrated electron-count error decreased from
1.98e-4 electron at level 1 to 1.62e-5 at level 2 and 7.23e-6 at level 3.
The level-1 calculation therefore fails both the energy and density-quadrature
criteria despite numerical SCF convergence.

## Interpretation

The NO2 comparison shows DFA-dependent grid behavior: PBE passes the energy
criterion at every level, while r²SCAN requires level 3 in this example. The
ethylene comparison shows that increasing the grid cannot cure every SCF
failure: PBE reaches the 50-cycle limit at all levels, whereas PBE0 converges
in 9–12 callbacks. These are mechanistic examples, not population estimates.
The preregistered 320-condition grid audit is required before making broad
claims about functional or policy performance.

## Reproducible artifacts

- Input: `data/dft_grid_sensitivity_audit_v1.jsonl`
- Raw pilot: `work/dft_grid_curve_pilot_v1.jsonl`
- Analysis: `work/dft_grid_curve_pilot_analysis_v1.json`
- Figure: `figures/figure7_dft_grid_fidelity.{pdf,svg,png}`

