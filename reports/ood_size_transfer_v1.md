# Frozen 26–35 atom OOD size-transfer benchmark

## Protocol

- Ten independent SCFbench OOD molecules
- One molecule at every size from 26 through 35 atoms
- Neutral, closed-shell PBE/def2-SVP calculations
- Density fitting with `def2-universal-jfit`
- Frozen production controller and threshold; no OOD retraining or calibration
- Three randomized adjacent adaptive–Newton pairs per molecule
- Exact order balance: 15 adaptive-first and 15 Newton-first pairs
- Parent-clustered uncertainty from 10,000 bootstrap resamples

The frozen controller assigned all ten OOD molecules to continued default DIIS,
with predicted Newton probabilities from 0.003 to 0.045. The benchmark
therefore tests false-positive control and efficiency under size extrapolation,
not rescue recall on difficult OOD trajectories.

Artifacts:

- `data/scfbench_ood_26_35_df_v1.jsonl`
- `work/paired_ood_26_35_v1.jsonl`
- `work/paired_ood_26_35_analysis_v1.json`

## Results

- 60/60 calculations converged
- 30/30 adaptive–Newton pairs complete
- Adaptive mean wall time: **51.18 seconds**
- Fresh-Newton mean wall time: 124.50 seconds
- Mean paired advantage: **73.32 seconds**
- Aggregate mean-time reduction: **58.9%**
- Median paired advantage: 64.76 seconds
- Parent-clustered 95% interval: **49.23–105.87 seconds faster**
- Bootstrap probability that adaptive is faster: 1.000

Execution-order results agree:

- Adaptive first: 69.24 seconds faster
- Newton first: 77.41 seconds faster

Adaptive was faster on average for every molecular size from 26 through 35
atoms.

## Interpretation

The controller transfers its easy-case routing behavior to molecules far larger
than the 8–17 atom training distribution. It avoids unnecessary Newton work,
preserves 100% convergence, and yields a large wall-time reduction.

This is strong size-transfer evidence, but it is not evidence that the model
can identify failed default SCF trajectories outside the training size range:
all ten equilibrium-like OOD default calculations converge. Claims must
distinguish efficiency transfer from rescue generalization.

## Publication consequence

The primary parent-held-out result, live heuristic comparison, and independent
OOD size-transfer result now form a coherent methods-paper story. Remaining
work is feature/model ablation, reproducibility packaging, figures, and
manuscript preparation.
