#!/usr/bin/env bash
set -euo pipefail

: "${VENV:=.venv}"
: "${MANIFEST:=data/dft_scf_difficulty_atlas_v1.jsonl}"
: "${OUTPUT:=work/hpc/dft_scf_difficulty_atlas_analysis_v1.json}"

hpc/merge_shards.sh

"${VENV}/bin/adaptive-scf" analyze-diverse \
  --manifest "${MANIFEST}" \
  --results \
    work/hpc/diverse_fixed_results_v1.jsonl \
    work/hpc/diverse_cascade_results_v1.jsonl \
    work/hpc/diverse_physics_results_v1.jsonl \
    work/hpc/diverse_adaptive_results_v1.jsonl \
  --output "${OUTPUT}" \
  --threads "${SLURM_CPUS_PER_TASK:-4}" \
  --bootstrap-samples 10000 --seed 20260705

"${VENV}/bin/adaptive-scf" analyze-stability \
  --manifest data/mechanistic_scf_stability_atlas_v1.jsonl \
  --results work/hpc/mechanistic_stability_results_v1.jsonl \
  --output work/hpc/mechanistic_stability_analysis_v1.json \
  --threads "${SLURM_CPUS_PER_TASK:-4}"

"${VENV}/bin/adaptive-scf" analyze-grid-audit \
  --results work/hpc/dft_grid_sensitivity_results_v1.jsonl \
  --output work/hpc/dft_grid_sensitivity_analysis_v1.json \
  --reference-grid 5 --energy-tolerance 1e-5 --dipole-tolerance 0.05 \
  --grid-electron-tolerance 1e-4

"${VENV}/bin/adaptive-scf" analyze-failure-modes \
  --results work/hpc/diverse_fixed_results_v1.jsonl \
  --output work/hpc/dft_scf_failure_modes_v1.json \
  --strategy default

if test -n "${JOB_IDS:-}"; then
  sacct -P -j "${JOB_IDS}" \
    --format=JobID,JobName,State,ElapsedRaw,TotalCPU,CPUTimeRAW,MaxRSS,ExitCode \
    > work/hpc/sacct_diverse_benchmark_v1.psv
  echo "Wrote scheduler accounting to work/hpc/sacct_diverse_benchmark_v1.psv"
else
  echo "JOB_IDS was not set; scheduler accounting was not collected."
  echo "Example: JOB_IDS=123,124,125 hpc/finalize_diverse_benchmark.sh"
fi

echo "Wrote benchmark analysis to ${OUTPUT}"
echo "Wrote mechanistic stability analysis to work/hpc/mechanistic_stability_analysis_v1.json"
echo "Wrote DFT grid analysis to work/hpc/dft_grid_sensitivity_analysis_v1.json"
echo "Wrote SCF failure-mode taxonomy to work/hpc/dft_scf_failure_modes_v1.json"
