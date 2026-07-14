# Reproducibility

## Reference environment

- Apple M2 Pro
- 10 physical CPU cores
- 16 GiB RAM
- macOS 26.5.1 (build 25F80)
- Python 3.9.6
- PySCF 2.13.1
- NumPy 2.0.2
- scikit-learn 1.6.1
- Four calculation threads:
  `OMP_NUM_THREADS=4 MKL_NUM_THREADS=4`

Install the pinned environment and project:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements-lock.txt
.venv/bin/pip install -e .
.venv/bin/pytest -q
```

The reference suite contains 55 tests.

## Frozen production evaluation

```bash
.venv/bin/adaptive-scf evaluate-production \
  --baselines work/production_default_v1.jsonl \
  --newton work/production_newton_v1.jsonl \
  --splits data/production_parent_splits_v1.json \
  --output work/production_policy_evaluation_v1.json \
  --output-model models/production_controller_v1.joblib \
  --prefix-cycles 5 --seed 20260702 --bootstrap-samples 10000
```

## Randomized adaptive–Newton timing

```bash
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
.venv/bin/adaptive-scf run-paired \
  --input data/production_frozen_test_v1.jsonl \
  --output work/paired_production_v1.jsonl \
  --model models/production_controller_v1.joblib \
  --repeats 3 --seed 20260702 --decision-cycle 5 \
  --threshold 0.68 --max-cycle 50 --resume

.venv/bin/adaptive-scf analyze-paired \
  --input work/paired_production_v1.jsonl \
  --output work/paired_production_analysis_v1.json \
  --right-method newton --bootstrap-samples 10000 --seed 20260702
```

## Live heuristic comparison

```bash
.venv/bin/adaptive-scf freeze-heuristic \
  --output models/density_change_heuristic_v1.joblib \
  --feature last_density_change_log10 \
  --threshold 0.31936240662799564 --direction 1

OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
.venv/bin/adaptive-scf run-paired \
  --input data/production_ml_heuristic_discordant_v1.jsonl \
  --output work/paired_ml_heuristic_discordant_v1.jsonl \
  --model models/production_controller_v1.joblib \
  --comparator heuristic \
  --comparator-model models/density_change_heuristic_v1.joblib \
  --repeats 10 --seed 20260703 --decision-cycle 5 \
  --threshold 0.68 --max-cycle 50 --resume

.venv/bin/adaptive-scf analyze-paired \
  --input work/paired_ml_heuristic_discordant_v1.jsonl \
  --output work/paired_ml_heuristic_discordant_analysis_v1.json \
  --right-method heuristic --bootstrap-samples 10000 --seed 20260703

.venv/bin/adaptive-scf project-discordant \
  --input work/paired_ml_heuristic_discordant_v1.jsonl \
  --population data/production_frozen_test_v1.jsonl \
  --output work/paired_ml_heuristic_population_projection_v1.json \
  --right-method heuristic --bootstrap-samples 10000 --seed 20260703
```

## OOD size transfer

```bash
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
.venv/bin/adaptive-scf run-paired \
  --input data/scfbench_ood_26_35_df_v1.jsonl \
  --output work/paired_ood_26_35_v1.jsonl \
  --model models/production_controller_v1.joblib \
  --comparator newton --repeats 3 --seed 20260704 \
  --decision-cycle 5 --threshold 0.68 --max-cycle 50 --resume

.venv/bin/adaptive-scf analyze-paired \
  --input work/paired_ood_26_35_v1.jsonl \
  --output work/paired_ood_26_35_analysis_v1.json \
  --right-method newton --bootstrap-samples 10000 --seed 20260704
```

## Feature and model ablations

```bash
.venv/bin/adaptive-scf ablate-production \
  --baselines work/production_default_v1.jsonl \
  --newton work/production_newton_v1.jsonl \
  --splits data/production_parent_splits_v1.json \
  --output work/production_ablations_v2.json \
  --prefix-cycles 5 --seed 20260702
```

This evaluates the frozen random forest, feature-group ablations, logistic
regression, and histogram gradient boosting.

## Calibration, interpretability, and errors

```bash
.venv/bin/adaptive-scf diagnose-model \
  --baselines work/production_default_v1.jsonl \
  --newton work/production_newton_v1.jsonl \
  --splits data/production_parent_splits_v1.json \
  --model models/production_controller_v1.joblib \
  --output work/production_model_diagnostics_v1.json \
  --prefix-cycles 5 --threshold 0.68 --seed 20260702
```

The output contains reliability-bin data, Brier score, log loss, ROC area,
expected calibration error, held-out permutation importance, and every false
positive and false negative.

## Hard-OOD rescue pilot

Run default DIIS and the frozen adaptive controller on
`data/scfbench_ood_hard_pilot_v1.jsonl`, then analyze the paired records:

```bash
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
.venv/bin/adaptive-scf run \
  --input data/scfbench_ood_hard_pilot_v1.jsonl \
  --output work/scfbench_ood_hard_default_pilot_v1.jsonl \
  --strategies default --resume

OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
.venv/bin/adaptive-scf run-adaptive \
  --input data/scfbench_ood_hard_pilot_v1.jsonl \
  --output work/scfbench_ood_hard_adaptive_pilot_v1.jsonl \
  --model models/production_controller_v1.joblib \
  --decision-cycle 5 --threshold 0.68 --max-cycle 50 --resume

.venv/bin/adaptive-scf analyze-transfer \
  --default work/scfbench_ood_hard_default_pilot_v1.jsonl \
  --adaptive work/scfbench_ood_hard_adaptive_pilot_v1.jsonl \
  --output work/scfbench_ood_hard_analysis_pilot_v1.json
```

## DFT difficulty atlas and Slurm arrays

Regenerate and validate the primary DFT-SCF difficulty atlas:

```bash
.venv/bin/adaptive-scf generate-mechanistic-atlas \
  --output data/mechanistic_scf_stability_atlas_v1.jsonl

.venv/bin/adaptive-scf generate-dft-difficulty-atlas \
  --output data/dft_scf_difficulty_atlas_v1.jsonl \
  --report work/dft_scf_difficulty_atlas_v1_report.json \
  --splits data/dft_scf_difficulty_transfer_splits_v1.json

.venv/bin/adaptive-scf validate-diverse \
  --input data/dft_scf_difficulty_atlas_v1.jsonl \
  --splits data/dft_scf_difficulty_transfer_splits_v1.json \
  --output work/dft_scf_difficulty_atlas_validation_v1.json

.venv/bin/adaptive-scf generate-grid-audit \
  --output data/dft_grid_sensitivity_audit_v1.jsonl
```

Submit six fixed baselines, the rule-based cascade, and the adaptive controller:

```bash
MAX_CONCURRENT=20 hpc/submit_diverse_benchmark.sh
JOB_IDS=FIXED_JOB,CASCADE_JOB,ADAPTIVE_JOB \
  hpc/finalize_diverse_benchmark.sh
```

The main arrays comprise 29,700 policy evaluations; the mechanistic
orbital-Hessian audit adds 1,008 and the quadrature audit adds 1,280, for
31,988 calculations. The finalizer validates coverage, electronic
states, stability, stratified outcomes, clustered timing intervals, and
scheduler accounting. It also writes a default-SCF failure-mode taxonomy.
Cluster settings must be adapted locally. See `hpc/README.md`.

Regenerate frozen-artifact checksums after an intentional release update:

```bash
.venv/bin/python scripts/make_release_manifest.py \
  --output release_manifest.json
```

## Data provenance

SCFbench source URLs, source indices, licenses, and transformation details are
stored in each molecule record and summarized in `THIRD_PARTY_DATA.md`.
Generated geometries from the same parent always share a family identifier.

## Manuscript figures

```bash
MPLBACKEND=Agg .venv/bin/python scripts/make_figures.py
MPLBACKEND=Agg .venv/bin/python scripts/make_extended_figures.py
```

This regenerates PDF, SVG, and 300-dpi PNG figures plus their CSV source data
under `figures/`.
