# Publication-impact suggestion audit

| Suggestion | Status before HPC | Evidence or implementation |
|---|---|---|
| Thousands of SCF calculations | Ready to run | 29,700 main + 1,008 stability + 1,280 DFT-grid evaluations = 31,988 |
| Multiple functionals | Implemented | LDA, PBE, B3LYP, PBE0, r²SCAN |
| Multiple basis sets | Implemented | def2-SVP, def2-TZVP |
| Diverse failure modes | Implemented | Bond breaking, torsion, proton transfer, charge-transfer separation, open-shell bending/delocalization, larger molecules, transition-metal scans |
| Open-shell systems | Implemented | Doublets, triplets, quintets; UKS and spin diagnostics |
| Strong adaptive baselines | Implemented | EDIIS plus default–EDIIS–ADIIS–Newton cascade |
| Feature interpretation | Completed | Held-out permutation importance and physical feature discussion |
| Calibration | Completed | Reliability bins, Brier score, log loss, ROC area, ECE |
| Other ML models | Completed | Logistic regression, histogram gradient boosting, plus optional XGBoost/LightGBM |
| Failure analysis | Completed | SCF difficulty taxonomy by gap, oscillation, spin contamination, and chemical mechanism |
| SCF-theory interpretation | Completed | Orbital gap, gradient, density, and energy-oscillation discussion |
| Larger-system transfer | Completed pilot | 26–35 atom timing set and hard-OOD rescue pilot |
| HPC savings | Protocol complete | Wall/core-hour aggregation plus Slurm `TotalCPU` capture |
| Workflow figure | Completed | `figures/figure0_controller_workflow.*` |
| Related work | Expanded | DIIS, EDIIS, convergence theory, line search, initial guesses, SCFbench |
| Reproducible release | Prepared locally | License, citation, model/benchmark cards, checksums, frozen model and splits |
| Writing and figure polish | Completed pre-HPC | Compiled and visually checked manuscript and supplement |

The only uncompleted item is execution and analysis of the 31,988-evaluation
cluster benchmark. Repository publication and DOI deposition also require the
author's external GitHub/Zenodo accounts and should occur after the HPC outputs
are frozen.
