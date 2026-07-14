# Frozen difficult-OOD rescue pilot

## Protocol

- Five independent SCFbench OOD parents containing 26--30 atoms
- Zero parent overlap with training, calibration, frozen test, or the earlier
  equilibrium-like OOD benchmark
- Three bridge stretches per parent: 1.5, 2.0, and 2.5
- Frozen production model, five-cycle decision, and threshold 0.68
- No OOD training, threshold adjustment, or case removal
- Neutral closed-shell PBE/def2-SVP with density fitting and a 50-cycle limit

## Results

- Default DIIS converged for 8/15 and failed for 7/15 calculations
- The frozen controller converged for 15/15 calculations
- All 7 default failures were identified at cycle five
- One of 8 default-converged cases received an unnecessary Newton intervention
- Failure recall: **1.000**
- Easy-case specificity: **0.875**
- Failure precision: **0.875**
- Balanced accuracy: **0.938**

The seven failed default trajectories received Newton probabilities from
0.782 to 0.934. The only incorrect decision was the 30-atom 1.5x-stretched
geometry, which converged under default DIIS but received probability 0.773.

## Interpretation

This closes the most important limitation of the earlier OOD experiment. The
equilibrium-like 26--35-atom set tested only whether the controller could avoid
unnecessary Newton work. The new pilot contains genuine failures and shows
that the frozen trajectory model can transfer rescue decisions to molecules
well outside the 8--17-atom training range.

The pilot has only five molecular parents and does not yet support a definitive
timing claim. It should be expanded prospectively across more parents,
distortion types, functionals, basis sets, charges, and spins.
