# Live frozen-test validation

## Frozen protocol

- 100 geometries from the 20 untouched test parents
- Exactly ten geometries at each size from 8 through 17 atoms
- Model and probability threshold (`0.68`) frozen before this run
- Decision after five default-DIIS cycles
- Fresh-start Newton for early intervention and late fallback
- Four CPU threads and a 50-cycle limit
- Output: `work/production_adaptive_live_test_v1.jsonl`

## Observed results

- 100/100 calculations converged
- 36 early Newton interventions
- 54 default-DIIS continuations
- 10 late Newton fallbacks
- Median wall time: 12.85 seconds
- Mean wall time: 29.16 seconds
- P95 wall time: 125.18 seconds
- Median total iteration count: 14.5
- Zero duplicate records or runtime errors
- Zero energy disagreements above `1e-5` hartree against the corresponding
  default or fresh-Newton reference

The live decisions exactly reproduce the frozen replay decisions. Reliability
and electronic-solution agreement are therefore confirmed.

## Replay discrepancy

The replay estimate predicted mean 23.77 seconds and P95 91.30 seconds. The
live run measured mean 29.16 seconds and P95 125.18 seconds. Replay therefore
underestimated mean cost by 22.7% and P95 by 37.1%.

The live result could not be compared causally with baseline wall times
collected in earlier sequential runs. A matched smoke control illustrated the
problem:
for `scfbench_main_09506_r2p50`, contemporaneous standalone Newton took 26.95
seconds, historical standalone Newton took 26.29 seconds, and live adaptive
took 20.42 seconds. Timing behavior varies across execution order and system
state, especially for difficult cases.

An attempted in-place PySCF Newton handoff was rejected after one smoke case:
it took 50.13 seconds, required more Newton cycles, and reached a materially
different electronic solution. It is not part of the frozen result.

## Publication consequence

The live experiment validates convergence, decisions, and energies, but it
invalidates the replay-derived wall-time claim as a final publication result.
A subsequent randomized paired benchmark completed 300 adaptive–Newton pairs.
Adaptive reduced mean wall time by 3.97 seconds (12.9%), with a
parent-clustered 95% confidence interval of `[-6.11, -2.08]` seconds and
600/600 convergence. See `reports/paired_production_v1.md`.

The project now has a defensible primary timing result. Independent OOD
size-transfer evaluation and model ablations remain required before
submission.
