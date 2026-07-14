# Publication-scale HPC benchmark

`data/dft_scf_difficulty_atlas_v1.jsonl` contains the primary 3,300-condition
DFT-SCF difficulty atlas. It combines 330 base geometries with LDA, PBE,
B3LYP, PBE0, r²SCAN, def2-SVP, and def2-TZVP, covering bond breaking,
torsions, proton transfer, charge transfer, open-shell systems, larger
organic molecules, and simple transition-metal diatomics.

The fixed array runs default DIIS, damping, level shifting, ADIIS, EDIIS, and
Newton. A second array runs a strong rule-based
default--EDIIS--ADIIS--Newton cascade, a third runs an interpretable
fixed-point-physics controller, and a fourth runs the frozen learned
controller. Together they produce 29,700 policy evaluations. A fifth array
adds 1,008 internal/external orbital-Hessian stability audits. A sixth array
runs four policies on 320 multi-DFA, multi-basis grid conditions, adding 1,280
evaluations (31,988 total). The older
`data/publication_benchmark_matrix_v2.jsonl` may still be used as a smaller
triage workload by overriding `INPUT=...`.

Install the pinned environment as `.venv`, then submit:

```bash
hpc/preflight.sh
MAX_CONCURRENT=20 hpc/submit_diverse_benchmark.sh
```

Do not submit the arrays unless the preflight reports complete nine-policy
coverage and no unexpected energy disagreement for its one-record smoke test.

After all six arrays finish:

```bash
JOB_IDS=FIXED_JOB,CASCADE_JOB,PHYSICS_JOB,ADAPTIVE_JOB,STABILITY_JOB,GRID_JOB \
  hpc/finalize_diverse_benchmark.sh
```

Every array task writes an independent resumable JSONL shard, avoiding
concurrent writes to a shared result file. Adjust memory, wall time, account,
partition, and concurrency for the local cluster.

The finalizer checks all expected molecule/policy records, convergence,
Newton-referenced energy, dipole, population and spin agreement; orbital
stability; and open/closed-shell, functional, basis, charge, spin, mechanism
and family strata. Timing comparisons use parent-clustered intervals and
exclude nonconverged or state-discordant pairs. Scheduler `TotalCPU` is
retained separately from wall-time-derived core-hours.
