#!/usr/bin/env bash
#SBATCH --job-name=adaptive-scf-cascade
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=24:00:00
#SBATCH --output=work/hpc/logs/cascade_%A_%a.out
#SBATCH --error=work/hpc/logs/cascade_%A_%a.err

set -euo pipefail

: "${INPUT:=data/dft_scf_difficulty_atlas_v1.jsonl}"
: "${OUTPUT_DIR:=work/hpc/cascade_shards}"
: "${VENV:=.venv}"

task_id="${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID is required}"
mkdir -p "${OUTPUT_DIR}" work/hpc/logs work/hpc/inputs
input_shard="work/hpc/inputs/cascade_${task_id}.jsonl"
output_shard="${OUTPUT_DIR}/cascade_${task_id}.jsonl"
sed -n "${task_id}p" "${INPUT}" > "${input_shard}"
test -s "${input_shard}"

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
"${VENV}/bin/adaptive-scf" run-cascade \
  --input "${input_shard}" \
  --output "${output_shard}" \
  --stages default,ediis,adiis,newton \
  --stage-cycles 12,20,20,50 --resume
