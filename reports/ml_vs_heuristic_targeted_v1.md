# Live ML versus heuristic comparison

## Protocol

- The density-change heuristic was selected and thresholded only on the frozen
  calibration set.
- ML and the heuristic make identical cycle-five decisions on 91/100 frozen
  test geometries.
- The nine decision-discordant geometries span six held-out parents.
- Each discordant geometry was run ten times under both policies.
- The 90 pairs had exact execution-order balance: 45 ML-first and 45
  heuristic-first.
- Full-population inference assigns zero policy difference to the 91
  decision-concordant geometries and clusters uncertainty across all 20 test
  parents.

Artifacts:

- `data/production_ml_heuristic_discordant_v1.jsonl`
- `models/density_change_heuristic_v1.joblib`
- `work/paired_ml_heuristic_discordant_v1.jsonl`
- `work/paired_ml_heuristic_discordant_analysis_v1.json`
- `work/paired_ml_heuristic_population_projection_v1.json`

## Targeted discordant-case results

- 180/180 calculations converged
- 90/90 ML–heuristic pairs complete
- ML mean paired advantage: **9.58 seconds**
- Median paired advantage: 8.74 seconds
- Discordant-parent clustered 95% interval: **1.42–15.96 seconds faster**
- ML-first advantage: 9.64 seconds
- Heuristic-first advantage: 9.52 seconds

The order-stratified estimates are nearly identical, indicating that pair
execution order does not explain the effect.

## Full frozen-test projection

- Population: 100 geometries from 20 parents
- Decision-discordant geometries: 9
- Mean ML advantage: **0.86 seconds per calculation**
- Parent-clustered 95% interval: **0.09–1.83 seconds faster**
- Bootstrap probability that ML is faster: 0.988

## Interpretation

ML provides a statistically supported but modest improvement over the strongest
calibration-selected scalar heuristic. Most of the population-level benefit is
concentrated in a small set of difficult cases; on 91% of test geometries, the
two policies choose the same execution path.

This result supports the need for the learned controller, but the headline
result remains the 12.9% reduction relative to always using fresh Newton. The
heuristic comparison should be presented as evidence that multivariate
trajectory information improves difficult-case routing, not as a large
universal speedup.
