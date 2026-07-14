#!/usr/bin/env bash
set -euo pipefail

: "${INPUT:=data/dft_scf_difficulty_atlas_v1.jsonl}"
: "${STABILITY_INPUT:=data/mechanistic_scf_stability_atlas_v1.jsonl}"
: "${GRID_INPUT:=data/dft_grid_sensitivity_audit_v1.jsonl}"
: "${MAX_CONCURRENT:=20}"

records="$(wc -l < "${INPUT}" | tr -d ' ')"
stability_records="$(wc -l < "${STABILITY_INPUT}" | tr -d ' ')"
grid_records="$(wc -l < "${GRID_INPUT}" | tr -d ' ')"
test "${records}" -gt 0
test "${stability_records}" -gt 0
test "${grid_records}" -gt 0
mkdir -p work/hpc/logs work/hpc/fixed_shards work/hpc/cascade_shards \
  work/hpc/physics_shards work/hpc/adaptive_shards work/hpc/stability_shards
mkdir -p work/hpc/grid_shards

fixed_job="$(
  sbatch --parsable --array="1-${records}%${MAX_CONCURRENT}" \
    --export=ALL,INPUT="${INPUT}" hpc/slurm_fixed_array.sh
)"
adaptive_job="$(
  sbatch --parsable --array="1-${records}%${MAX_CONCURRENT}" \
    --export=ALL,INPUT="${INPUT}" hpc/slurm_adaptive_array.sh
)"
cascade_job="$(
  sbatch --parsable --array="1-${records}%${MAX_CONCURRENT}" \
    --export=ALL,INPUT="${INPUT}" hpc/slurm_cascade_array.sh
)"
physics_job="$(
  sbatch --parsable --array="1-${records}%${MAX_CONCURRENT}" \
    --export=ALL,INPUT="${INPUT}" hpc/slurm_physics_array.sh
)"
stability_job="$(
  sbatch --parsable --array="1-${stability_records}%${MAX_CONCURRENT}" \
    --export=ALL,INPUT="${STABILITY_INPUT}" hpc/slurm_stability_audit_array.sh
)"
grid_job="$(
  sbatch --parsable --array="1-${grid_records}%${MAX_CONCURRENT}" \
    --export=ALL,INPUT="${GRID_INPUT}" hpc/slurm_grid_audit_array.sh
)"

echo "Submitted fixed-strategy array: ${fixed_job}"
echo "Submitted rule-based cascade array: ${cascade_job}"
echo "Submitted physics-rule array: ${physics_job}"
echo "Submitted adaptive array: ${adaptive_job}"
echo "Submitted orbital-stability audit: ${stability_job}"
echo "Submitted DFT quadrature-grid audit: ${grid_job}"
echo "Expected policy evaluations: $((records * 9))"
echo "Expected stability-audit evaluations: $((stability_records * 4))"
echo "Expected grid-audit evaluations: $((grid_records * 4))"
echo "Finalize with:"
echo "JOB_IDS=${fixed_job},${cascade_job},${physics_job},${adaptive_job},${stability_job},${grid_job} hpc/finalize_diverse_benchmark.sh"
