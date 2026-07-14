#!/usr/bin/env bash
#SBATCH --job-name=scf-stability-audit
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=24:00:00
#SBATCH --output=work/hpc/logs/stability_%A_%a.out
#SBATCH --error=work/hpc/logs/stability_%A_%a.err

set -euo pipefail

: "${INPUT:=data/mechanistic_scf_stability_atlas_v1.jsonl}"
: "${OUTPUT_DIR:=work/hpc/stability_shards}"
: "${MODEL:=models/production_controller_v1.joblib}"
: "${VENV:=.venv}"

task_id="${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID is required}"
mkdir -p "${OUTPUT_DIR}" work/hpc/logs work/hpc/inputs
input_shard="work/hpc/inputs/stability_${task_id}.jsonl"
output_shard="${OUTPUT_DIR}/stability_${task_id}.jsonl"
sed -n "${task_id}p" "${INPUT}" > "${input_shard}"
test -s "${input_shard}"

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

"${VENV}/bin/adaptive-scf" run \
  --input "${input_shard}" --output "${output_shard}" \
  --strategies default,newton --max-cycle 50 \
  --stability-analysis --resume
"${VENV}/bin/adaptive-scf" run-physics-policy \
  --input "${input_shard}" --output "${output_shard}" \
  --decision-cycle 5 --max-cycle 50 --stability-analysis --resume
"${VENV}/bin/adaptive-scf" run-adaptive \
  --input "${input_shard}" --output "${output_shard}" \
  --model "${MODEL}" --decision-cycle 5 --threshold 0.68 \
  --max-cycle 50 --newton-start fresh --stability-analysis --resume
