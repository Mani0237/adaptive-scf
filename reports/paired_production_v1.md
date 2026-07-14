# Randomized paired production benchmark

## Protocol

- 100 frozen test geometries from 20 parent molecules
- Three repetitions per geometry
- Adaptive and fresh-Newton runs executed as adjacent within-molecule pairs
- Molecule order shuffled independently in every repetition
- Exactly 150 adaptive-first and 150 Newton-first pairs
- Frozen controller, five-cycle decision point, and threshold `0.68`
- Four CPU threads, PBE/def2-SVP, density fitting, and a 50-cycle limit
- Parent-clustered uncertainty from 10,000 bootstrap resamples

Artifacts:

- `work/paired_production_v1.jsonl`
- `work/paired_production_analysis_v1.json`

## Final results

- 600/600 calculations converged
- 300/300 adaptive–Newton pairs complete
- Adaptive mean wall time: 26.79 seconds
- Fresh-Newton mean wall time: 30.76 seconds
- Mean paired difference (adaptive minus Newton): **−3.97 seconds**
- Median paired difference: −3.13 seconds
- Aggregate mean-time reduction: **12.9%**
- Parent-clustered 95% confidence interval: **[−6.11, −2.08] seconds**
- Bootstrap probability that adaptive is faster: 1.000
- Adaptive was faster on average for 17 of 20 held-out parents

The order-stratified differences have the same sign:

- Adaptive executed first: −4.27 seconds
- Newton executed first: −3.67 seconds

This indicates that the result is not explained by which method ran first
within a pair.

## Interpretation

The randomized paired experiment supports the primary claim: on unseen parent
molecules, the learned controller preserves fresh Newton's convergence
reliability while reducing mean wall-clock time. The confidence interval
excludes zero after clustering uncertainty at the parent level.

The claim is currently limited to neutral, closed-shell, synthetically
bridge-stretched SCFbench molecules with 8–17 atoms under PBE/def2-SVP and
density fitting. Independent size-transfer evaluation and model ablations
remain necessary before submission.

## Publication status

The project now has a defensible primary result. A subsequent live comparison
with the strongest calibration-selected heuristic found an all-test mean ML
advantage of 0.86 seconds, with a 20-parent clustered 95% interval of
`[0.09, 1.83]` seconds. See
`reports/ml_vs_heuristic_targeted_v1.md`.

Independent 26–35 atom OOD evaluation subsequently found 60/60 convergence and
a 73.32-second mean paired advantage over fresh Newton (58.9% lower mean wall
time), with a parent-clustered 95% interval of `[49.23, 105.87]` seconds. See
`reports/ood_size_transfer_v1.md`.

Frozen-split ablations subsequently showed that trajectory-only models retain
or improve decision quality, while static molecular descriptors alone are near
chance. See `reports/production_ablations_v1.md`.

The remaining gates are reproducibility packaging, figures, and manuscript
preparation.
