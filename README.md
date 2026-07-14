# Physics-informed adaptive SCF

Research code for an uncertainty-aware controller that makes molecular
Kohn–Sham DFT calculations more robust in PySCF while distinguishing
numerical convergence from electronic-state reliability.

## Main production result

On 100 parent-held-out distorted geometries, the frozen adaptive controller
preserved 100% convergence and reduced mean wall time by 12.9% relative to
fresh Newton in 300 randomized pairs. The parent-clustered 95% confidence
interval for the paired reduction was 2.08–6.11 seconds.

On an independent 26–35 atom OOD set, the frozen controller reduced mean wall
time by 58.9% while preserving 60/60 convergence. A live comparison with the
strongest calibration-selected heuristic found a smaller but statistically
supported 0.86-second mean benefit across the full frozen test population.

In a prospective hard-OOD pilot on five unseen 26–30 atom parents, default
DIIS failed on 7/15 distorted geometries. The frozen controller detected all
seven failures at cycle five and converged 15/15 calculations, with one false
positive. This is encouraging rescue evidence, not yet a definitive timing
claim.

See:

- `reports/paired_production_v1.md`
- `reports/ml_vs_heuristic_targeted_v1.md`
- `reports/ood_size_transfer_v1.md`
- `reports/production_ablations_v1.md`
- `reports/hard_ood_pilot_v1.md`
- `reports/mechanistic_stability_pilot_v1.md`
- `reports/model_failure_analysis_v1.md`
- `MODEL_CARD.md`
- `BENCHMARK_CARD.md`
- `PREREGISTRATION.md`
- `REPRODUCIBILITY.md`
- `figures/FIGURE_CAPTIONS.md`

## Publication-scale extension

`data/dft_scf_difficulty_atlas_v1.jsonl` is now the main prospective
benchmark. It defines 3,300 DFT configurations from 330 base geometries,
crossing LDA, PBE, B3LYP, PBE0, and r²SCAN with def2-SVP and def2-TZVP. The
atlas covers bond breaking, torsions, proton transfer, charge transfer,
open-shell doublets/triplets/quintets, larger organic molecules, and simple
transition-metal diatomics. Six fixed policies, a cascade, a physics-rule
controller, and the learned controller require 29,700 SCF evaluations.

`data/dft_scf_difficulty_transfer_splits_v1.json` preregisters the primary
family split plus transfer tests for small-to-large/open-shell,
closed-shell-to-open-shell, bond/torsion-to-proton/charge-transfer,
semilocal-to-hybrid DFA transfer, GGA-to-r²SCAN transfer, and
def2-SVP-to-def2-TZVP transfer.

A separate 1,008-evaluation orbital-Hessian stability audit covers the
252-condition mechanistic atlas. An independent 320-condition grid audit
crosses four DFAs, two bases, and four quadrature levels under four policies
(1,280 evaluations). The complete preregistered workload is therefore 31,988
calculations. The older `data/publication_benchmark_matrix_v2.jsonl` remains
as a smaller legacy/triage matrix.

The controller now records XC- and Coulomb-energy trajectories, hybrid
exchange-matrix norms, Jacob's-ladder metadata, and direct numerical-grid
electron counts. The local DFT pilot is summarized in
`reports/dft_grid_fidelity_pilot_v1.md` and Figure 7.

For scientific interpretation, `adaptive-scf diagnose-model` reports
calibration, Brier score, permutation importance, optional SHAP summaries, and
incorrect predictions. `adaptive-scf analyze-failure-modes` classifies default
SCF difficulty into small-gap/near-degenerate, oscillatory fixed-point,
spin-contaminated, bond-breaking, proton-transfer, charge-transfer, open-shell,
and unclassified nonconvergence categories.

The resumable Slurm workflow is under `hpc/`. The full array has not been
claimed as completed in the manuscript; it requires access to a named cluster
and should be followed by parent-clustered analysis and CPU-hour accounting.
`release_manifest.json` provides SHA-256 checksums for the frozen model,
benchmark splits, diagnostics, and principal evidence files.

## Scientific question

Can an adaptive controller reduce SCF failures and computational cost on
chemically difficult systems while preserving the same stable electronic
state?

The project is intentionally staged:

1. Record complete SCF trajectories with a stable, versioned schema.
2. Benchmark fixed solver strategies under identical conditions.
3. Train an offline model to predict failure and the best intervention.
4. Deploy a conservative online controller with an uncertainty-based fallback.
5. Evaluate by chemical-family splits, not random calculation splits.

The primary outcomes are state-valid convergence, wall time, cycle count,
commutator contraction, orbital-Hessian stability, and agreement of energies,
dipoles, atomic populations, and spin diagnostics. A controller receives no
credit for reaching a faster but chemically different or unstable state.

## Quick start

Create an environment with Python 3.10 or newer if possible, then install:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[all]"
pytest
adaptive-scf run \
  --input examples/molecules.jsonl \
  --output work/baseline_traces.jsonl \
  --strategies default,damped,level_shift,adiis
```

Long runs can be resumed without duplicating completed molecule/strategy pairs
by adding `--resume`. Use `--limit N` for a deterministic first-`N` smoke test.
Result writers also hold an exclusive lock. If an older unlocked run produced
duplicates, repair them atomically with
`adaptive-scf repair-results --input work/results.jsonl`.

Generate the 60-geometry pilot and summarize a completed run:

```bash
adaptive-scf generate-pilot --output data/diatomic_pilot_v1.jsonl
adaptive-scf run \
  --input data/diatomic_pilot_v1.jsonl \
  --output work/diatomic_baselines.jsonl
adaptive-scf summarize --input work/diatomic_baselines.jsonl
```

Train the pilot early-warning model after collecting Newton results:

```bash
adaptive-scf train-pilot \
  --baselines work/diatomic_baselines_v2_diagnostics.jsonl \
  --newton work/diatomic_newton_v1.jsonl \
  --output-model work/models/early_warning_pilot.joblib
```

The reported score uses leave-one-chemical-family-out validation. It is a
pipeline diagnostic, not a claim of general chemical transferability.

Run the learned controller live inside PySCF:

```bash
adaptive-scf run-adaptive \
  --input data/scfbench_main_bridge_stretch_pilot_v2.jsonl \
  --output work/polyatomic_adaptive_live_v1.jsonl \
  --model work/models/polyatomic_bridge_pilot_v1.joblib \
  --decision-cycle 5 --threshold 0.5 --newton-start fresh --resume
```

At the decision cycle, a Newton prediction interrupts DIIS. By default Newton
starts from PySCF's fresh atomic guess: the pilot showed that passing a stalled
DIIS density can substantially slow the second-order solver. Use
`--newton-start density` for the warm-start ablation. A default prediction
leaves the original PySCF calculation running without a restart. If that
optimistic DIIS branch still fails, the controller applies a late fresh-Newton
safety fallback by default; disable it only for ablation with
`--no-late-fallback`.

For honest live evaluation, train and use fold-specific models:

```bash
adaptive-scf train-folds \
  --baselines work/scfbench_main_bridge_stretch_default_v1.jsonl \
  --newton work/scfbench_main_bridge_stretch_newton_v1.jsonl \
  --output-dir work/models/polyatomic_parent_folds_v1
adaptive-scf run-adaptive \
  --input data/scfbench_main_bridge_stretch_pilot_v2.jsonl \
  --output work/polyatomic_adaptive_oof_live_v1.jsonl \
  --model-manifest work/models/polyatomic_parent_folds_v1/manifest.json \
  --newton-start fresh --resume
```

Run nested cost calibration and compare one-feature heuristics:

```bash
adaptive-scf calibrate \
  --baselines work/scfbench_main_bridge_stretch_default_v1.jsonl \
  --newton work/scfbench_main_bridge_stretch_newton_v1.jsonl \
  --output work/calibration/polyatomic_nested_v1.json
```

Create a deterministic geometry-only subset of the external SCFbench OOD set:

```bash
adaptive-scf import-scfbench \
  --input-lmdb data/external/scfbench/ood-test/base/data.lmdb \
  --output data/scfbench_ood_26_35_v1.jsonl \
  --min-atoms 26 --max-atoms 35 --per-size 1 --seed 2026 \
  --density-fit
```

SCFbench attribution and licensing are documented in `THIRD_PARTY_DATA.md`.

Generate parent-safe off-equilibrium polyatomics from the SCFbench main set:

```bash
adaptive-scf generate-distorted-scfbench \
  --input-lmdb data/external/scfbench/main/base/data.lmdb \
  --output data/scfbench_main_bridge_stretch_v1.jsonl \
  --min-atoms 6 --max-atoms 12 --parents-per-size 1 \
  --stretch-factors 1.0,1.3,1.6,2.0 --seed 2026
```

Only bridge bonds are stretched. One connected fragment is translated rigidly,
and all geometries derived from one parent share a family identifier for
leakage-safe splitting.

The pilot is organized into ten parent chemical series. Later model evaluation
must keep entire series together; geometries from one bond scan must never be
split randomly between training and testing.

Each line of the input is one molecule. The example dataset is a smoke test,
not a scientific benchmark. Production data and generated results belong under
`data/` and `work/`, which are excluded from version control.

## Initial strategy definitions

| Name | PySCF settings |
|---|---|
| `default` | PySCF defaults |
| `damped` | DIIS with early damping |
| `level_shift` | DIIS with a virtual-space level shift |
| `adiis` | ADIIS extrapolation |
| `ediis` | energy-DIIS extrapolation |
| `newton` | second-order solver |

`adaptive-scf run-cascade` additionally provides a stronger rule-based
portfolio baseline: short default DIIS, then EDIIS, ADIIS, and fresh Newton.

Settings are stored with every result. This is essential because PySCF defaults
can change between releases. Newton callback counts are labeled
`newton_callback`; they are not treated as cost-equivalent to ordinary SCF
cycles. Wall time remains the cross-solver cost metric.

## Research safeguards

- Split by parent molecule or chemical family before geometry generation.
- Keep failed calculations; they are labels, not missing data.
- Compare final energies and spin diagnostics across strategies.
- Report bootstrap confidence intervals and per-domain results.
- Freeze a hidden challenge set before training the controller.
- Record PySCF, Python, platform, basis, grid, functional, and thread settings.
