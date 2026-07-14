#!/usr/bin/env bash
set -euo pipefail

mkdir -p work/hpc
find work/hpc/fixed_shards -name 'fixed_*.jsonl' -type f -print0 \
  | sort -zV | xargs -0 cat > work/hpc/diverse_fixed_results_v1.jsonl
find work/hpc/adaptive_shards -name 'adaptive_*.jsonl' -type f -print0 \
  | sort -zV | xargs -0 cat > work/hpc/diverse_adaptive_results_v1.jsonl
find work/hpc/cascade_shards -name 'cascade_*.jsonl' -type f -print0 \
  | sort -zV | xargs -0 cat > work/hpc/diverse_cascade_results_v1.jsonl
find work/hpc/physics_shards -name 'physics_*.jsonl' -type f -print0 \
  | sort -zV | xargs -0 cat > work/hpc/diverse_physics_results_v1.jsonl
find work/hpc/stability_shards -name 'stability_*.jsonl' -type f -print0 \
  | sort -zV | xargs -0 cat > work/hpc/mechanistic_stability_results_v1.jsonl
find work/hpc/grid_shards -name 'grid_*.jsonl' -type f -print0 \
  | sort -zV | xargs -0 cat > work/hpc/dft_grid_sensitivity_results_v1.jsonl

echo "Fixed records: $(wc -l < work/hpc/diverse_fixed_results_v1.jsonl)"
echo "Cascade records: $(wc -l < work/hpc/diverse_cascade_results_v1.jsonl)"
echo "Physics-rule records: $(wc -l < work/hpc/diverse_physics_results_v1.jsonl)"
echo "Adaptive records: $(wc -l < work/hpc/diverse_adaptive_results_v1.jsonl)"
echo "Stability-audit records: $(wc -l < work/hpc/mechanistic_stability_results_v1.jsonl)"
echo "Grid-audit records: $(wc -l < work/hpc/dft_grid_sensitivity_results_v1.jsonl)"
