# Clean final release

This directory is the publication-focused version of the adaptive SCF project.
It retains:

- implementation and tests;
- frozen models and parent splits;
- final production, paired, heuristic, OOD, and ablation results;
- reports, figures, figure source data, and plotting code;
- the LaTeX manuscript, supplement, and compiled PDFs;
- pinned dependencies and exact reproduction commands.
- model and benchmark cards, a prospective analysis plan, citation metadata,
  software license, and SHA-256 release checksums;
- EDIIS and rule-based cascade comparators plus Slurm finalization and
  stratified analysis commands.

The following working artifacts are excluded from the version-controlled
release and remain available in the archived full working copy where needed:

- the local virtual environment and tool caches;
- downloaded raw SCFbench LMDB files;
- lock files and superseded intermediate runs.

The raw SCFbench data can be downloaded again using the provenance information
in `THIRD_PARTY_DATA.md`. Install the pinned environment using the commands in
`REPRODUCIBILITY.md`.
