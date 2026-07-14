# Mechanistic SCF stability pilot

This pilot validates the physics-aware trajectory and electronic-state
diagnostics before the preregistered 252-condition stability audit.

## Square H4: numerical rescue, unstable stationary point

For square H4 at PBE/def2-SVP, default DIIS failed to converge within 50
cycles. Its normalized AO commutator residual remained large and
noncontractive, while the initial frontier gap was effectively zero. Fresh
Newton converged in four callbacks, but both internal and external
orbital-Hessian tests classified the determinant as unstable.

The finalized physics-rule policy recognized the severe gap-scaled residual at
cycle five and selected Newton directly. This is a numerical rescue, not proof
that the resulting restricted determinant is the chemically appropriate
state.

## 90-degree ethylene: two converged solvers, two states

At PBE0/def2-SVP, default DIIS and fresh Newton both converged:

| Quantity | DIIS | Newton |
|---|---:|---:|
| Total energy (hartree) | -78.2669358343 | -78.2214244329 |
| Relative energy (kcal mol-1) | 0.0 | 28.6 |
| Dipole magnitude (D) | 0.00004 | 2.0036 |
| Internal stability | stable | unstable |
| External stability | unstable | unstable |

An energy-only tolerance already detects this disagreement, but the dipole and
stability results show that the mismatch is electronic, not timing noise.

## Open-shell NO2: agreement with a shared instability

For doublet NO2 at a 134-degree bond angle with PBE/def2-SVP, DIIS and Newton
energies agreed within approximately \(2\times10^{-11}\) hartree. Both gave
\(\langle S^2\rangle=0.7513\), close to the ideal doublet value 0.75, and
nearly identical Mulliken spin populations. Both were internally stable and
externally unstable under the PySCF orbital-Hessian test.

## Consequence for the paper

The scientifically relevant endpoint is now **state-valid convergence**, not
raw convergence. New production comparisons retain:

- AO commutator and idempotency trajectories;
- density-update alignment and residual contraction;
- energy, dipole, atomic charge, and spin agreement;
- integrated electron count and DFT energy components; and
- internal/external orbital-Hessian stability on the mechanistic atlas.

A faster result is excluded from timing claims when it represents a
state-discordant solution. The complete mechanistic audit remains prospective.
