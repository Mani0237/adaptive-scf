# Production benchmark status

## Frozen dataset

- 100 independent SCFbench parents
- Ten parents at every size from 8 through 17 atoms
- Five bridge-stretch factors: 1.0, 1.5, 2.0, 2.5, and 3.0
- 500 total geometries
- Neutral, closed-shell PBE/def2-SVP calculations
- Density fitting with `def2-universal-jfit`
- Four fixed CPU threads and a 50-cycle limit
- Parent-family identifiers frozen before model training

The dataset is stored as
`data/scfbench_main_bridge_stretch_production_v1.jsonl`.

## Default-DIIS baseline

The complete default-DIIS baseline contains 500 unique result records:

- 288 converged calculations
- 212 non-converged calculations
- 57.6% convergence
- Median converged iteration count: 14
- Median converged wall time: 6.78 seconds

The strictly audited output is stored at
`work/production_default_v1.jsonl`.

## Fresh-start Newton baseline

The complete fresh-start Newton baseline covers all 500 unique geometries
(100 independent parents):

- 500 converged calculations
- 0 non-converged calculations
- 100.0% convergence
- Median converged iteration count: 6
- Median converged wall time: 17.29 seconds
- No duplicate result keys
- No missing or extra molecule identifiers

On the same 100 geometries, default DIIS converged for 59/100 cases, with
median converged iteration count 12 and median converged wall time 3.04
seconds. This confirms the intended tradeoff: Newton is substantially more
robust, but paying its cost for every calculation is unnecessary.

The append-only, locked, resumable Newton output is stored at
`work/production_newton_v1.jsonl`.

## Remaining production work

1. Freeze train/calibration/test parent splits.
2. Fit nested cost-sensitive ML and frozen heuristic baselines.
3. Evaluate size transfer on the previously generated 26–35 atom SCFbench OOD
   subset.
