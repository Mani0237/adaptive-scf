# HPC policy comparison v1

## Main result

The learned adaptive controller achieves near-cascade robustness at substantially lower cost. Across 3,300 DFT calculations, adaptive ML converged 3288/3300 cases (99.64%) with median wall time 3.92 s.

## Policy table

| Policy | Converged | Rate | Failures | Median wall s | Median cycles | Newton calls |
|---|---:|---:|---:|---:|---:|---:|
| Default | 2663/3300 | 80.70% | 637 | 3.20 | 9.0 | 0 |
| Always Newton | 3278/3300 | 99.33% | 22 | 5.33 | 4.0 | 3300 |
| Adaptive ML | 3288/3300 | 99.64% | 12 | 3.92 | 10.0 | 770 |
| Physics rule | 3288/3300 | 99.64% | 12 | 4.26 | 10.0 | 879 |
| Cascade | 3291/3300 | 99.73% | 9 | 5.57 | 10.0 | 1070 |

## Key comparisons

- Adaptive ML improves convergence over default by 18.9 percentage points.
- Adaptive ML is 26.5% faster than always-Newton by median wall time, while converging 10 more cases.
- Adaptive ML is 8.1% faster than the physics rule at the same convergence rate.
- Adaptive ML is 29.7% faster than the cascade, with only three additional failures.

## Controller action counts

| Policy | Action | Count | Fraction |
|---|---|---:|---:|
| Adaptive ML | default | 2474 | 75.0% |
| Adaptive ML | newton | 742 | 22.5% |
| Adaptive ML | default_finished_before_decision | 56 | 1.7% |
| Adaptive ML | late_newton | 28 | 0.8% |
| Physics rule | default | 2356 | 71.4% |
| Physics rule | newton | 533 | 16.2% |
| Physics rule | default_then_newton | 222 | 6.7% |
| Physics rule | level_shift_then_newton | 74 | 2.2% |
| Physics rule | default_finished_before_decision | 56 | 1.7% |
| Physics rule | ediis_then_newton | 50 | 1.5% |
| Physics rule | level_shift | 9 | 0.3% |
| Cascade | default | 2052 | 62.2% |
| Cascade | newton | 1070 | 32.4% |
| Cascade | adiis | 178 | 5.4% |

## Cascade stage accounting

The cascade is slower because many difficult cases exhaust default, EDIIS, and ADIIS before reaching Newton.

| Cascade accounting | Stage | Count |
|---|---|---:|
| final_stage | default | 2052 |
| final_stage | newton | 1070 |
| final_stage | adiis | 178 |
| reached_stage | default | 3300 |
| reached_stage | ediis | 1248 |
| reached_stage | adiis | 1248 |
| reached_stage | newton | 1070 |
| stage_success | default | 2052 |
| stage_success | newton | 1061 |
| stage_success | adiis | 178 |
| stage_fail | default | 1248 |
| stage_fail | ediis | 1248 |
| stage_fail | adiis | 1070 |
| stage_fail | newton | 9 |
| n_stages_used | 1 | 2052 |
| n_stages_used | 4 | 1070 |
| n_stages_used | 3 | 178 |

## Suggested manuscript sentence

Across 3,300 chemically diverse DFT calculations, the learned early-trajectory controller matched the 99.64% convergence rate of an interpretable physics rule while reducing Newton invocations from 879 to 770 and lowering median wall time from 4.26 s to 3.92 s. Relative to a robust default→EDIIS→ADIIS→Newton cascade, the controller lowered median wall time from 5.57 s to 3.92 s with only three additional failures.
