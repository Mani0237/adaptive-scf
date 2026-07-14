# Figure captions

## Figure 1 — Primary randomized paired benchmark

**Adaptive SCF control reduces fresh-Newton wall time on held-out molecular
families.** (a) Distribution of wall-time differences from 300 randomized
adaptive–Newton pairs on 100 geometries from 20 held-out parents. Negative
values favor adaptive control; the orange line is the mean paired difference
and the dashed line marks equality. (b) Mean paired difference for each parent.
Blue indicates an adaptive advantage and orange a Newton advantage. The green
diamond and interval show the parent-clustered mean and 95% bootstrap confidence
interval (−3.97 s, [−6.11, −2.08] s). All 600 calculations converged.

## Figure 2 — Generalization and heuristic comparison

**The frozen controller transfers to larger molecules and modestly outperforms
a calibrated scalar heuristic.** (a) Mean adaptive–Newton wall-time difference
for independent SCFbench OOD molecules containing 26–35 atoms. The frozen
controller continued default DIIS for all molecules; negative values indicate
the avoided fresh-Newton cost. All 60 calculations converged, and the overall
mean advantage was 73.32 s. (b) Parent-level ML–density-heuristic differences
over the complete 100-geometry frozen test population. Concordant policy
decisions are assigned zero difference. The purple diamond and interval show
the 20-parent clustered estimate (−0.86 s, [−1.83, −0.09] s).

## Figure 3 — Feature and model ablations

**Early SCF dynamics, rather than static molecular descriptors, drive controller
performance.** (a) Balanced accuracy and Newton-needed recall on the frozen
100-geometry test set for the full random forest, feature-family ablations, and
a logistic-regression baseline. Thresholds were independently selected on the
calibration parents. (b) Number of late Newton fallbacks under each variant.
Static descriptors alone approach chance performance and cause 22 late
fallbacks, whereas trajectory-only variants retain high accuracy and recall.
Replay-derived cost was not used as the primary ablation endpoint.

## Figure 0 — Adaptive controller workflow

**The frozen controller makes a single early solver-routing decision while
retaining a late reliability safeguard.** Five default-DIIS cycles generate
energy, orbital-gradient, density-change, and frontier-gap trajectories. The
frozen model routes high-probability cases to a fresh Newton solve and allows
the remainder to continue DIIS. Any continued calculation that reaches the
iteration limit receives a late fresh-Newton fallback.

## Figure 4 — Calibration and interpretability

**The controller is well ranked and approximately calibrated on held-out
molecular parents.** (a) Reliability diagram for Newton-needed probabilities;
labels show the number of test geometries per occupied probability bin.
Summary values report the Brier score, ROC area, and expected calibration
error. (b) Held-out permutation importance measured by the decrease in
balanced accuracy. Correlated trajectory diagnostics distribute importance
across feature families, so near-zero individual values do not imply that the
corresponding physical observable is collectively uninformative.

## Figure 5 — Difficult out-of-distribution rescue

**The frozen controller recognizes genuine DIIS failures under simultaneous
size and geometry extrapolation.** Newton probabilities are shown for 15
bridge-stretched geometries from five independent 26--30-atom SCFbench OOD
parents. Orange points are default-DIIS failures and blue points are converged
default calculations; the dashed line is the frozen 0.68 intervention
threshold. Without OOD retraining or recalibration, the controller identified
all seven failures by cycle five, made one unnecessary intervention among
eight easy cases, and achieved 15/15 eventual convergence.

## Figure 6 — Fixed-point physics and electronic-state stability

**Numerical convergence does not guarantee a valid or common electronic
state.** (a) Default DIIS on square H4 retains a large AO commutator residual
and does not converge within 50 cycles. Newton converges in four callbacks,
but internal and external orbital-Hessian tests both classify its determinant
as unstable. (b) At 90-degree ethylene, converged DIIS and Newton solutions
differ by 28.6 kcal mol-1 and approximately 2.0 D. Black points show dipole
magnitudes. DIIS is internally stable but externally unstable; Newton is
unstable to both tests.

## Figure 7 — DFT numerical fidelity

**DFT numerical fidelity is distinct from SCF convergence.** (a) Relative to
the level-5 reference, r²SCAN requires grid level 3 for the NO2 energy to pass
the \(10^{-5}\)-hartree threshold, whereas PBE passes at every tested level.
(b) For PBE0 90-degree ethylene, both energy and directly integrated
electron-count errors fail their thresholds at level 1 and pass at level 2.
(c) PBE fails at the 50-cycle limit at every grid, whereas PBE0 converges in
9–12 callbacks, separating solver pathology from quadrature sensitivity.

## Figure 8 — DFT-SCF difficulty atlas

**The prospective atlas crosses chemical mechanisms with DFT transfer axes.**
Representative geometries show bond breaking, torsional state competition,
proton transfer, donor-acceptor charge transfer, and open-shell bending. The
same base geometries are crossed with DFA, basis, spin, charge, and
solver-policy choices so that model transfer can be analyzed separately from
chemical mechanism.
