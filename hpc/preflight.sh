#!/usr/bin/env bash
set -euo pipefail

: "${VENV:=.venv}"
: "${INPUT:=data/dft_scf_difficulty_atlas_v1.jsonl}"
: "${SPLITS:=data/dft_scf_difficulty_transfer_splits_v1.json}"
: "${GRID_INPUT:=data/dft_grid_sensitivity_audit_v1.jsonl}"
: "${PREFLIGHT_DIR:=work/hpc/preflight_v2}"

mkdir -p "${PREFLIGHT_DIR}"
shard="${PREFLIGHT_DIR}/input.jsonl"
sed -n '1p' "${INPUT}" > "${shard}"
test -s "${shard}"
grid_shard="${PREFLIGHT_DIR}/grid_input.jsonl"
sed -n '1p;4p' "${GRID_INPUT}" > "${grid_shard}"
test "$(wc -l < "${grid_shard}" | tr -d ' ')" -eq 2

"${VENV}/bin/python" -c \
  "import pyscf, sklearn; print('PySCF', pyscf.__version__, 'sklearn', sklearn.__version__)"
"${VENV}/bin/pytest" -q
"${VENV}/bin/adaptive-scf" validate-diverse --input "${INPUT}" \
  --splits "${SPLITS}" \
  --output "${PREFLIGHT_DIR}/manifest_validation.json"
"${VENV}/bin/adaptive-scf" validate-diverse --input "${GRID_INPUT}" \
  --output "${PREFLIGHT_DIR}/grid_manifest_validation.json"

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

"${VENV}/bin/adaptive-scf" run \
  --input "${shard}" \
  --output "${PREFLIGHT_DIR}/fixed.jsonl" \
  --strategies default,damped,level_shift,adiis,ediis,newton \
  --max-cycle 50 --resume
"${VENV}/bin/adaptive-scf" run-cascade \
  --input "${shard}" \
  --output "${PREFLIGHT_DIR}/cascade.jsonl" \
  --stages default,ediis,adiis,newton \
  --stage-cycles 12,20,20,50 --resume
"${VENV}/bin/adaptive-scf" run-adaptive \
  --input "${shard}" \
  --output "${PREFLIGHT_DIR}/adaptive.jsonl" \
  --model models/production_controller_v1.joblib \
  --decision-cycle 5 --threshold 0.68 --max-cycle 50 \
  --newton-start fresh --resume
"${VENV}/bin/adaptive-scf" run-physics-policy \
  --input "${shard}" \
  --output "${PREFLIGHT_DIR}/physics.jsonl" \
  --decision-cycle 5 --max-cycle 50 --resume

"${VENV}/bin/adaptive-scf" analyze-diverse \
  --manifest "${shard}" \
  --results \
    "${PREFLIGHT_DIR}/fixed.jsonl" \
    "${PREFLIGHT_DIR}/cascade.jsonl" \
    "${PREFLIGHT_DIR}/physics.jsonl" \
    "${PREFLIGHT_DIR}/adaptive.jsonl" \
  --output "${PREFLIGHT_DIR}/analysis.json" \
  --threads "${SLURM_CPUS_PER_TASK:-4}" --bootstrap-samples 100

"${VENV}/bin/adaptive-scf" run \
  --input "${grid_shard}" \
  --output "${PREFLIGHT_DIR}/grid_fixed.jsonl" \
  --strategies default,newton --max-cycle 50 --resume
"${VENV}/bin/adaptive-scf" run-physics-policy \
  --input "${grid_shard}" \
  --output "${PREFLIGHT_DIR}/grid_physics.jsonl" \
  --decision-cycle 5 --max-cycle 50 --resume
"${VENV}/bin/adaptive-scf" run-adaptive \
  --input "${grid_shard}" \
  --output "${PREFLIGHT_DIR}/grid_adaptive.jsonl" \
  --model models/production_controller_v1.joblib \
  --decision-cycle 5 --threshold 0.68 --max-cycle 50 \
  --newton-start fresh --resume
"${VENV}/bin/adaptive-scf" analyze-grid-audit \
  --results \
    "${PREFLIGHT_DIR}/grid_fixed.jsonl" \
    "${PREFLIGHT_DIR}/grid_physics.jsonl" \
    "${PREFLIGHT_DIR}/grid_adaptive.jsonl" \
  --output "${PREFLIGHT_DIR}/grid_analysis.json" \
  --reference-grid 5 --energy-tolerance 1e-5 --dipole-tolerance 0.05 \
  --grid-electron-tolerance 1e-4

echo "Preflight passed; inspect ${PREFLIGHT_DIR}/analysis.json."
