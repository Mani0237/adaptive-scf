# Frozen-test controller failure analysis

This is a post hoc descriptive analysis of the 100-geometry frozen test set.
It did not alter the model, features, or threshold.

At the frozen threshold of 0.68, the controller made 12 classification errors:
10 false negatives across nine parents and two false positives across two
parents.

## False negatives

All ten false negatives occurred at severe bridge stretches: four at 2.0,
two at 2.5, and four at 3.0. Their predicted Newton probabilities ranged from
0.393 to 0.676 (mean 0.512). One case lay very close to the threshold
(`scfbench_main_19424_r2p00`, probability 0.676), while the others represent
genuinely confident misses rather than rounding artifacts.

Operationally, these errors delay rather than prevent rescue because the
policy launches fresh Newton after default DIIS exhausts its cycle limit.
Their cost is therefore the wasted default trajectory plus the eventual
Newton calculation. The concentration at large distortions suggests that some
failed trajectories still appear locally regular during cycles 1--5; a fixed
early decision cannot see their later instability.

## False positives

The two false positives occurred at 2.0 and 2.5 stretch, with probabilities
0.769 and 0.870. They trigger unnecessary fresh Newton calculations. The
converged energy must still be checked against the default solution; a faster
calculation is not counted as a success if it reaches a discordant state.

## Interpretation

Permutation importance ranks the minimum and final HOMO--LUMO gaps, early
gradient reduction, and final energy change highest, but the individual
effects are small because the trajectory features are correlated. The error
pattern supports two future extensions:

1. a second decision point later in the trajectory for cases near or below the
   first threshold; and
2. training on the prospective multi-functional and open-shell benchmark.

Neither extension is introduced into the frozen production controller used
for the current paper. Doing so after inspecting test errors would invalidate
the prospective evaluation.

The machine-readable error list is
`work/production_model_diagnostics_v1.json`.
