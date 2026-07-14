from __future__ import annotations

import argparse
import json
from itertools import islice
from pathlib import Path
from typing import Sequence

from .analysis import format_markdown, read_result_dicts, summarize_results
from .ablations import run_production_ablations, write_ablation_report
from .benchmark import (
    DEFAULT_POLICIES,
    analyze_diverse_benchmark,
    validate_family_splits,
    validate_diverse_manifest,
    write_benchmark_analysis,
)
from .calibration import nested_policy_comparison, write_comparison
from .controller import (
    load_controller,
    run_adaptive_calculation,
    save_heuristic_controller,
)
from .datasets import generate_diatomic_pilot, write_molecules
from .diverse import (
    DEFAULT_BASES,
    DEFAULT_FUNCTIONALS,
    expand_electronic_conditions,
    generate_diverse_challenge,
)
from .diagnostics import evaluate_model_diagnostics, write_model_diagnostics
from .distortions import generate_bridge_stretches, select_distortable_parents
from .dft_atlas import (
    ATLAS_BASES,
    ATLAS_FUNCTIONALS,
    atlas_scale_report,
    generate_dft_difficulty_atlas,
    make_transfer_split_manifest,
)
from .io import (
    acquire_output_lock,
    append_results,
    deduplicate_results,
    read_completed_runs,
    read_molecules,
)
from .grid_audit import (
    analyze_grid_files,
    generate_grid_sensitivity_audit,
    write_grid_analysis,
)
from .failure_modes import analyze_failure_modes, write_failure_mode_analysis
from .mechanistic import (
    MECHANISTIC_BASES,
    MECHANISTIC_FUNCTIONALS,
    expand_mechanistic_conditions,
    generate_mechanistic_atlas,
)
from .modeling import (
    build_early_warning_dataset,
    load_jsonl,
    save_model,
    train_and_evaluate,
    train_group_models,
)
from .production import evaluate_production_policy
from .paired import (
    analyze_paired_benchmark,
    project_discordant_pairs_to_population,
    run_paired_benchmark,
    write_paired_analysis,
)
from .physics_policy import run_physics_policy_calculation
from .portfolio import run_cascade_calculation
from .runner import run_calculation
from .scfbench import (
    convert_scfbench_records,
    read_scfbench_lmdb,
    select_size_stratified,
)
from .strategies import get_strategy
from .stability import analyze_stability_audit, write_stability_analysis
from .transfer import analyze_frozen_transfer, write_transfer_analysis


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="adaptive-scf")
    subparsers = parser.add_subparsers(dest="command", required=True)
    run = subparsers.add_parser("run", help="run fixed-strategy benchmarks")
    run.add_argument("--input", required=True, type=Path)
    run.add_argument("--output", required=True, type=Path)
    run.add_argument("--strategies", default="default,damped,level_shift,adiis")
    run.add_argument("--max-cycle", type=int, default=80)
    run.add_argument(
        "--stability-analysis",
        action="store_true",
        help="run internal and external orbital-Hessian stability analysis",
    )
    run.add_argument("--limit", type=int)
    run.add_argument("--molecule-id")
    run.add_argument("--resume", action="store_true")
    adaptive = subparsers.add_parser(
        "run-adaptive", help="run the learned live DIIS-to-Newton controller"
    )
    adaptive.add_argument("--input", required=True, type=Path)
    adaptive.add_argument("--output", required=True, type=Path)
    controller_source = adaptive.add_mutually_exclusive_group(required=True)
    controller_source.add_argument("--model", type=Path)
    controller_source.add_argument("--model-manifest", type=Path)
    adaptive.add_argument("--decision-cycle", type=int, default=5)
    adaptive.add_argument("--threshold", type=float, default=0.5)
    adaptive.add_argument("--max-cycle", type=int, default=50)
    adaptive.add_argument("--stability-analysis", action="store_true")
    adaptive.add_argument(
        "--newton-start", choices=("fresh", "density"), default="fresh"
    )
    adaptive.add_argument(
        "--no-late-fallback", action="store_false", dest="late_fallback"
    )
    adaptive.add_argument("--limit", type=int)
    adaptive.add_argument("--molecule-id")
    adaptive.add_argument("--resume", action="store_true")
    cascade = subparsers.add_parser(
        "run-cascade",
        help="run a rule-based default/EDIIS/ADIIS/Newton robustness cascade",
    )
    cascade.add_argument("--input", required=True, type=Path)
    cascade.add_argument("--output", required=True, type=Path)
    cascade.add_argument("--stages", default="default,ediis,adiis,newton")
    cascade.add_argument("--stage-cycles", default="12,20,20,50")
    cascade.add_argument("--limit", type=int)
    cascade.add_argument("--molecule-id")
    cascade.add_argument("--resume", action="store_true")
    physics = subparsers.add_parser(
        "run-physics-policy",
        help="run the interpretable fixed-point-physics adaptive controller",
    )
    physics.add_argument("--input", required=True, type=Path)
    physics.add_argument("--output", required=True, type=Path)
    physics.add_argument("--decision-cycle", type=int, default=5)
    physics.add_argument("--max-cycle", type=int, default=50)
    physics.add_argument("--stability-analysis", action="store_true")
    physics.add_argument("--no-late-fallback", action="store_true")
    physics.add_argument("--limit", type=int)
    physics.add_argument("--molecule-id")
    physics.add_argument("--resume", action="store_true")
    generate = subparsers.add_parser(
        "generate-pilot", help="generate the versioned diatomic pilot dataset"
    )
    generate.add_argument("--output", required=True, type=Path)
    generate.add_argument("--basis", default="def2-svp")
    generate.add_argument("--xc", default="pbe")
    generate.add_argument("--grid-level", type=int, default=3)
    summarize = subparsers.add_parser(
        "summarize", help="summarize a benchmark JSONL file"
    )
    summarize.add_argument("--input", required=True, type=Path)
    summarize.add_argument("--energy-tolerance", type=float, default=1e-5)
    summarize.add_argument("--json", action="store_true")
    train = subparsers.add_parser(
        "train-pilot", help="train the family-held-out early-warning pilot model"
    )
    train.add_argument("--baselines", required=True, type=Path)
    train.add_argument("--newton", required=True, type=Path)
    train.add_argument("--output-model", required=True, type=Path)
    train.add_argument("--prefix-cycles", type=int, default=5)
    train.add_argument("--energy-tolerance", type=float, default=1e-5)
    train_folds = subparsers.add_parser(
        "train-folds", help="train one live controller per held-out family"
    )
    train_folds.add_argument("--baselines", required=True, type=Path)
    train_folds.add_argument("--newton", required=True, type=Path)
    train_folds.add_argument("--output-dir", required=True, type=Path)
    train_folds.add_argument("--prefix-cycles", type=int, default=5)
    train_folds.add_argument("--energy-tolerance", type=float, default=1e-5)
    calibrate = subparsers.add_parser(
        "calibrate", help="nested cost calibration and heuristic comparison"
    )
    calibrate.add_argument("--baselines", required=True, type=Path)
    calibrate.add_argument("--newton", required=True, type=Path)
    calibrate.add_argument("--output", required=True, type=Path)
    calibrate.add_argument("--prefix-cycles", type=int, default=5)
    calibrate.add_argument("--energy-tolerance", type=float, default=1e-5)
    production = subparsers.add_parser(
        "evaluate-production",
        help="frozen parent-split cost-sensitive production evaluation",
    )
    production.add_argument("--baselines", required=True, type=Path)
    production.add_argument("--newton", required=True, type=Path)
    production.add_argument("--splits", required=True, type=Path)
    production.add_argument("--output", required=True, type=Path)
    production.add_argument("--output-model", type=Path)
    production.add_argument("--prefix-cycles", type=int, default=5)
    production.add_argument("--energy-tolerance", type=float, default=1e-5)
    production.add_argument("--seed", type=int, default=20260702)
    production.add_argument("--bootstrap-samples", type=int, default=10000)
    paired = subparsers.add_parser(
        "run-paired",
        help="run randomized adjacent adaptive/comparator timing pairs",
    )
    paired.add_argument("--input", required=True, type=Path)
    paired.add_argument("--output", required=True, type=Path)
    paired.add_argument("--model", required=True, type=Path)
    paired.add_argument(
        "--comparator",
        choices=("newton", "heuristic", "density_reuse"),
        default="newton",
    )
    paired.add_argument("--comparator-model", type=Path)
    paired.add_argument("--repeats", type=int, default=3)
    paired.add_argument("--seed", type=int, default=20260702)
    paired.add_argument("--decision-cycle", type=int, default=5)
    paired.add_argument("--threshold", type=float, default=0.68)
    paired.add_argument("--max-cycle", type=int, default=50)
    paired.add_argument("--limit", type=int)
    paired.add_argument("--resume", action="store_true")
    paired_analysis = subparsers.add_parser(
        "analyze-paired",
        help="analyze completed randomized timing pairs",
    )
    paired_analysis.add_argument("--input", required=True, type=Path)
    paired_analysis.add_argument("--output", required=True, type=Path)
    paired_analysis.add_argument("--bootstrap-samples", type=int, default=10000)
    paired_analysis.add_argument("--seed", type=int, default=20260702)
    paired_analysis.add_argument("--right-method", default="newton")
    projection = subparsers.add_parser(
        "project-discordant",
        help="project discordant-case paired effects over a full population",
    )
    projection.add_argument("--input", required=True, type=Path)
    projection.add_argument("--population", required=True, type=Path)
    projection.add_argument("--output", required=True, type=Path)
    projection.add_argument("--right-method", required=True)
    projection.add_argument("--bootstrap-samples", type=int, default=10000)
    projection.add_argument("--seed", type=int, default=20260703)
    heuristic = subparsers.add_parser(
        "freeze-heuristic",
        help="save a frozen single-feature threshold controller",
    )
    heuristic.add_argument("--output", required=True, type=Path)
    heuristic.add_argument("--feature", required=True)
    heuristic.add_argument("--threshold", required=True, type=float)
    heuristic.add_argument("--direction", type=float, default=1.0)
    ablate = subparsers.add_parser(
        "ablate-production",
        help="run frozen-split feature and model ablations",
    )
    ablate.add_argument("--baselines", required=True, type=Path)
    ablate.add_argument("--newton", required=True, type=Path)
    ablate.add_argument("--splits", required=True, type=Path)
    ablate.add_argument("--output", required=True, type=Path)
    ablate.add_argument("--prefix-cycles", type=int, default=5)
    ablate.add_argument("--energy-tolerance", type=float, default=1e-5)
    ablate.add_argument("--seed", type=int, default=20260702)
    repair = subparsers.add_parser(
        "repair-results", help="atomically remove duplicate result keys"
    )
    repair.add_argument("--input", required=True, type=Path)
    import_scfbench = subparsers.add_parser(
        "import-scfbench", help="create a size-stratified SCFbench OOD subset"
    )
    import_scfbench.add_argument("--input-lmdb", required=True, type=Path)
    import_scfbench.add_argument("--output", required=True, type=Path)
    import_scfbench.add_argument("--min-atoms", type=int, default=26)
    import_scfbench.add_argument("--max-atoms", type=int, default=35)
    import_scfbench.add_argument("--per-size", type=int, default=1)
    import_scfbench.add_argument("--seed", type=int, default=2026)
    import_scfbench.add_argument("--basis", default="def2-svp")
    import_scfbench.add_argument("--xc", default="pbe")
    import_scfbench.add_argument("--grid-level", type=int, default=3)
    import_scfbench.add_argument("--density-fit", action="store_true")
    import_scfbench.add_argument(
        "--density-fit-auxbasis", default="def2-universal-jfit"
    )
    distort = subparsers.add_parser(
        "generate-distorted-scfbench",
        help="generate parent-safe bridge-bond stretches from SCFbench",
    )
    distort.add_argument("--input-lmdb", required=True, type=Path)
    distort.add_argument("--output", required=True, type=Path)
    distort.add_argument("--min-atoms", type=int, default=6)
    distort.add_argument("--max-atoms", type=int, default=12)
    distort.add_argument("--parents-per-size", type=int, default=1)
    distort.add_argument("--stretch-factors", default="1.0,1.3,1.6,2.0")
    distort.add_argument("--seed", type=int, default=2026)
    distort.add_argument("--basis", default="def2-svp")
    distort.add_argument("--xc", default="pbe")
    distort.add_argument("--grid-level", type=int, default=3)
    distort.add_argument("--id-prefix", default="scfbench_main")
    distort.add_argument("--dataset-name", default="scfbench_main_bridge_stretch_v1")
    distort.add_argument("--density-fit-auxbasis", default="def2-universal-jfit")
    diverse = subparsers.add_parser(
        "generate-diverse-challenge",
        help="generate curated multi-distortion and open-shell benchmark inputs",
    )
    diverse.add_argument("--output", required=True, type=Path)
    diverse.add_argument("--functionals", default=",".join(DEFAULT_FUNCTIONALS))
    diverse.add_argument("--bases", default=",".join(DEFAULT_BASES))
    mechanistic = subparsers.add_parser(
        "generate-mechanistic-atlas",
        help="generate bond-breaking, degeneracy, diradical, and open-shell scans",
    )
    mechanistic.add_argument("--output", required=True, type=Path)
    mechanistic.add_argument("--functionals", default=",".join(MECHANISTIC_FUNCTIONALS))
    mechanistic.add_argument("--bases", default=",".join(MECHANISTIC_BASES))
    publication = subparsers.add_parser(
        "generate-publication-benchmark",
        help="combine the diverse challenge and mechanistic stability atlas",
    )
    publication.add_argument("--output", required=True, type=Path)
    atlas = subparsers.add_parser(
        "generate-dft-difficulty-atlas",
        help="generate the large DFT-SCF difficulty atlas and transfer splits",
    )
    atlas.add_argument("--output", required=True, type=Path)
    atlas.add_argument("--report", type=Path)
    atlas.add_argument("--splits", type=Path)
    atlas.add_argument("--functionals", default=",".join(ATLAS_FUNCTIONALS))
    atlas.add_argument("--bases", default=",".join(ATLAS_BASES))
    atlas.add_argument("--grid-level", type=int, default=3)
    grid_audit = subparsers.add_parser(
        "generate-grid-audit",
        help="generate the DFT quadrature-grid sensitivity benchmark",
    )
    grid_audit.add_argument("--output", required=True, type=Path)
    diagnostics = subparsers.add_parser(
        "diagnose-model",
        help="compute calibration, permutation importance, and failure analysis",
    )
    diagnostics.add_argument("--baselines", required=True, type=Path)
    diagnostics.add_argument("--newton", required=True, type=Path)
    diagnostics.add_argument("--splits", required=True, type=Path)
    diagnostics.add_argument("--model", required=True, type=Path)
    diagnostics.add_argument("--output", required=True, type=Path)
    diagnostics.add_argument("--prefix-cycles", type=int, default=5)
    diagnostics.add_argument("--threshold", type=float, default=0.68)
    diagnostics.add_argument("--bins", type=int, default=10)
    diagnostics.add_argument("--permutation-repeats", type=int, default=50)
    diagnostics.add_argument("--seed", type=int, default=20260702)
    failure_modes = subparsers.add_parser(
        "analyze-failure-modes",
        help="classify SCF difficulty causes by gap, oscillation, spin, and chemistry",
    )
    failure_modes.add_argument("--results", required=True, nargs="+", type=Path)
    failure_modes.add_argument("--output", required=True, type=Path)
    failure_modes.add_argument("--strategy", default="default")
    transfer = subparsers.add_parser(
        "analyze-transfer",
        help="analyze frozen adaptive routing against default SCF outcomes",
    )
    transfer.add_argument("--default", required=True, type=Path)
    transfer.add_argument("--adaptive", required=True, type=Path)
    transfer.add_argument("--output", required=True, type=Path)
    transfer.add_argument("--threads", type=int, default=4)
    validate = subparsers.add_parser(
        "validate-diverse",
        help="validate identities, electronic-state parity, and coverage metadata",
    )
    validate.add_argument("--input", required=True, type=Path)
    validate.add_argument("--output", type=Path)
    validate.add_argument("--splits", type=Path)
    diverse_analysis = subparsers.add_parser(
        "analyze-diverse",
        help="analyze coverage, strata, energies, timing, and resource use",
    )
    diverse_analysis.add_argument("--manifest", required=True, type=Path)
    diverse_analysis.add_argument("--results", required=True, nargs="+", type=Path)
    diverse_analysis.add_argument("--output", required=True, type=Path)
    diverse_analysis.add_argument(
        "--expected-policies", default=",".join(DEFAULT_POLICIES)
    )
    diverse_analysis.add_argument("--threads", type=int, default=4)
    diverse_analysis.add_argument("--energy-tolerance", type=float, default=1e-5)
    diverse_analysis.add_argument("--bootstrap-samples", type=int, default=10000)
    diverse_analysis.add_argument("--seed", type=int, default=20260705)
    stability_analysis = subparsers.add_parser(
        "analyze-stability",
        help="summarize orbital-Hessian stability and state-valid convergence",
    )
    stability_analysis.add_argument("--manifest", required=True, type=Path)
    stability_analysis.add_argument("--results", required=True, nargs="+", type=Path)
    stability_analysis.add_argument("--output", required=True, type=Path)
    stability_analysis.add_argument("--threads", type=int, default=4)
    grid_analysis = subparsers.add_parser(
        "analyze-grid-audit",
        help="compare DFA results against the level-5 quadrature reference",
    )
    grid_analysis.add_argument("--results", required=True, nargs="+", type=Path)
    grid_analysis.add_argument("--output", required=True, type=Path)
    grid_analysis.add_argument("--reference-grid", type=int, default=5)
    grid_analysis.add_argument("--energy-tolerance", type=float, default=1e-5)
    grid_analysis.add_argument("--dipole-tolerance", type=float, default=0.05)
    grid_analysis.add_argument("--grid-electron-tolerance", type=float, default=1e-4)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "run":
        output_lock = acquire_output_lock(args.output)
        strategy_names = [item.strip() for item in args.strategies.split(",")]
        strategies = [get_strategy(name) for name in strategy_names]
        completed = read_completed_runs(args.output) if args.resume else set()
        molecules = read_molecules(args.input)
        if args.molecule_id:
            molecules = (
                molecule
                for molecule in molecules
                if molecule.molecule_id == args.molecule_id
            )
        if args.limit is not None:
            molecules = islice(molecules, args.limit)
        found = False
        for molecule in molecules:
            found = True
            for strategy in strategies:
                key = (molecule.molecule_id, strategy.name)
                if key in completed:
                    print(f"{molecule.molecule_id:20s} {strategy.name:12s} skipped")
                    continue
                result = run_calculation(
                    molecule,
                    strategy,
                    args.max_cycle,
                    stability_analysis=args.stability_analysis,
                )
                append_results(args.output, [result])
                state = "converged" if result.converged else "failed"
                print(
                    f"{molecule.molecule_id:20s} {strategy.name:12s} "
                    f"{state:9s} cycles={result.cycles}"
                )
        if args.molecule_id and not found:
            raise ValueError(f"Molecule {args.molecule_id!r} was not found")
        output_lock.close()
        return 0
    if args.command == "run-adaptive":
        output_lock = acquire_output_lock(args.output)
        bundle = load_controller(args.model) if args.model else None
        manifest = None
        bundle_cache = {}
        if args.model_manifest:
            manifest = json.loads(args.model_manifest.read_text(encoding="utf-8"))
        completed = read_completed_runs(args.output) if args.resume else set()
        molecules = read_molecules(args.input)
        if args.molecule_id:
            molecules = (
                molecule
                for molecule in molecules
                if molecule.molecule_id == args.molecule_id
            )
        if args.limit is not None:
            molecules = islice(molecules, args.limit)
        count = 0
        found = False
        for molecule in molecules:
            found = True
            key = (molecule.molecule_id, "adaptive")
            if key in completed:
                print(f"{molecule.molecule_id:30s} adaptive skipped")
                continue
            model_path = args.model
            if manifest is not None:
                try:
                    filename = manifest["models"][molecule.family]
                except KeyError as exc:
                    raise ValueError(
                        f"No held-out model for family {molecule.family!r}"
                    ) from exc
                model_path = args.model_manifest.parent / filename
                if model_path not in bundle_cache:
                    bundle_cache[model_path] = load_controller(model_path)
                bundle = bundle_cache[model_path]
            result = run_adaptive_calculation(
                molecule,
                bundle,
                model_path=model_path,
                decision_cycle=args.decision_cycle,
                threshold=args.threshold,
                max_cycle=args.max_cycle,
                newton_start=args.newton_start,
                late_fallback=args.late_fallback,
                stability_analysis=args.stability_analysis,
            )
            append_results(args.output, [result])
            decision = result.metadata.get("controller_decision")
            probability = result.metadata.get("newton_probability")
            probability_text = "n/a" if probability is None else f"{probability:.3f}"
            state = "converged" if result.converged else "failed"
            print(
                f"{molecule.molecule_id:30s} adaptive {state:9s} "
                f"decision={decision} p={probability_text} cycles={result.cycles}"
            )
            count += 1
        if args.molecule_id and not found:
            raise ValueError(f"Molecule {args.molecule_id!r} was not found")
        output_lock.close()
        return 0
    if args.command == "run-cascade":
        stages = [value.strip() for value in args.stages.split(",")]
        stage_cycles = [int(value.strip()) for value in args.stage_cycles.split(",")]
        strategy_name = "cascade_" + "_".join(stages)
        output_lock = acquire_output_lock(args.output)
        completed = read_completed_runs(args.output) if args.resume else set()
        molecules = read_molecules(args.input)
        if args.molecule_id:
            molecules = (
                molecule
                for molecule in molecules
                if molecule.molecule_id == args.molecule_id
            )
        if args.limit is not None:
            molecules = islice(molecules, args.limit)
        found = False
        for molecule in molecules:
            found = True
            key = (molecule.molecule_id, strategy_name)
            if key in completed:
                print(f"{molecule.molecule_id:30s} {strategy_name} skipped")
                continue
            result = run_cascade_calculation(
                molecule, stages=stages, stage_cycles=stage_cycles
            )
            append_results(args.output, [result])
            completed.add(key)
            state = "converged" if result.converged else "failed"
            print(
                f"{molecule.molecule_id:30s} {strategy_name} {state} "
                f"seconds={result.wall_seconds:.3f}"
            )
        if args.molecule_id and not found:
            raise ValueError(f"Molecule {args.molecule_id!r} was not found")
        output_lock.close()
        return 0
    if args.command == "run-physics-policy":
        output_lock = acquire_output_lock(args.output)
        completed = read_completed_runs(args.output) if args.resume else set()
        molecules = read_molecules(args.input)
        if args.molecule_id:
            molecules = (
                molecule
                for molecule in molecules
                if molecule.molecule_id == args.molecule_id
            )
        if args.limit is not None:
            molecules = islice(molecules, args.limit)
        found = False
        for molecule in molecules:
            found = True
            key = (molecule.molecule_id, "physics_rule")
            if key in completed:
                print(f"{molecule.molecule_id:30s} physics_rule skipped")
                continue
            result = run_physics_policy_calculation(
                molecule,
                decision_cycle=args.decision_cycle,
                max_cycle=args.max_cycle,
                late_newton_fallback=not args.no_late_fallback,
                stability_analysis=args.stability_analysis,
            )
            append_results(args.output, [result])
            completed.add(key)
            state = "converged" if result.converged else "failed"
            action = result.metadata.get("physics_action")
            print(
                f"{molecule.molecule_id:30s} physics_rule {state} "
                f"action={action} seconds={result.wall_seconds:.3f}"
            )
        if args.molecule_id and not found:
            raise ValueError(f"Molecule {args.molecule_id!r} was not found")
        output_lock.close()
        return 0
    if args.command == "generate-pilot":
        molecules = generate_diatomic_pilot(
            basis=args.basis, xc=args.xc, grid_level=args.grid_level
        )
        count = write_molecules(args.output, molecules)
        print(f"Wrote {count} calculations to {args.output}")
        return 0
    if args.command == "summarize":
        summary = summarize_results(
            read_result_dicts(args.input), args.energy_tolerance
        )
        if args.json:
            print(json.dumps(summary, indent=2))
        else:
            print(format_markdown(summary))
        return 0
    if args.command == "train-pilot":
        features, labels, groups, molecule_ids = build_early_warning_dataset(
            load_jsonl(args.baselines),
            load_jsonl(args.newton),
            prefix_cycles=args.prefix_cycles,
            energy_tolerance=args.energy_tolerance,
        )
        model, report = train_and_evaluate(
            features, labels, groups, sample_ids=molecule_ids
        )
        report.update(
            {
                "prefix_cycles": args.prefix_cycles,
                "energy_tolerance_hartree": args.energy_tolerance,
            }
        )
        save_model(args.output_model, model, report)
        print(json.dumps(report, indent=2))
        return 0
    if args.command == "train-folds":
        features, labels, groups, _ = build_early_warning_dataset(
            load_jsonl(args.baselines),
            load_jsonl(args.newton),
            prefix_cycles=args.prefix_cycles,
            energy_tolerance=args.energy_tolerance,
        )
        manifest = train_group_models(features, labels, groups, args.output_dir)
        print(json.dumps(manifest, indent=2))
        return 0
    if args.command == "calibrate":
        comparison = nested_policy_comparison(
            args.baselines,
            args.newton,
            prefix_cycles=args.prefix_cycles,
            energy_tolerance=args.energy_tolerance,
        )
        write_comparison(args.output, comparison)
        print(json.dumps(comparison, indent=2))
        return 0
    if args.command == "evaluate-production":
        comparison = evaluate_production_policy(
            args.baselines,
            args.newton,
            args.splits,
            output_model=args.output_model,
            prefix_cycles=args.prefix_cycles,
            energy_tolerance=args.energy_tolerance,
            seed=args.seed,
            bootstrap_samples=args.bootstrap_samples,
        )
        write_comparison(args.output, comparison)
        print(json.dumps(comparison, indent=2))
        return 0
    if args.command == "run-paired":
        written = run_paired_benchmark(
            args.input,
            args.output,
            args.model,
            repeats=args.repeats,
            seed=args.seed,
            decision_cycle=args.decision_cycle,
            threshold=args.threshold,
            max_cycle=args.max_cycle,
            comparator=args.comparator,
            comparator_model_path=args.comparator_model,
            limit=args.limit,
            resume=args.resume,
        )
        print(f"Wrote {written} paired benchmark records")
        return 0
    if args.command == "analyze-paired":
        report = analyze_paired_benchmark(
            args.input,
            right_method=args.right_method,
            bootstrap_samples=args.bootstrap_samples,
            seed=args.seed,
        )
        write_paired_analysis(args.output, report)
        print(json.dumps(report, indent=2))
        return 0
    if args.command == "freeze-heuristic":
        save_heuristic_controller(
            args.output,
            feature_name=args.feature,
            score_threshold=args.threshold,
            direction=args.direction,
        )
        print(f"Wrote frozen heuristic controller to {args.output}")
        return 0
    if args.command == "project-discordant":
        report = project_discordant_pairs_to_population(
            args.input,
            args.population,
            right_method=args.right_method,
            bootstrap_samples=args.bootstrap_samples,
            seed=args.seed,
        )
        write_paired_analysis(args.output, report)
        print(json.dumps(report, indent=2))
        return 0
    if args.command == "ablate-production":
        report = run_production_ablations(
            args.baselines,
            args.newton,
            args.splits,
            prefix_cycles=args.prefix_cycles,
            energy_tolerance=args.energy_tolerance,
            seed=args.seed,
        )
        write_ablation_report(args.output, report)
        print(json.dumps(report, indent=2))
        return 0
    if args.command == "repair-results":
        output_lock = acquire_output_lock(args.input)
        report = deduplicate_results(args.input)
        output_lock.close()
        print(json.dumps(report, indent=2))
        return 0
    if args.command == "import-scfbench":
        selected = select_size_stratified(
            read_scfbench_lmdb(args.input_lmdb),
            min_atoms=args.min_atoms,
            max_atoms=args.max_atoms,
            per_size=args.per_size,
            seed=args.seed,
        )
        molecules = convert_scfbench_records(
            selected,
            basis=args.basis,
            xc=args.xc,
            grid_level=args.grid_level,
            density_fit=args.density_fit,
            density_fit_auxbasis=args.density_fit_auxbasis,
        )
        count = write_molecules(args.output, molecules)
        print(f"Wrote {count} SCFbench OOD molecules to {args.output}")
        return 0
    if args.command == "generate-distorted-scfbench":
        parents = select_distortable_parents(
            read_scfbench_lmdb(args.input_lmdb),
            min_atoms=args.min_atoms,
            max_atoms=args.max_atoms,
            parents_per_size=args.parents_per_size,
            seed=args.seed,
        )
        factors = [float(value) for value in args.stretch_factors.split(",")]
        molecules = generate_bridge_stretches(
            parents,
            stretch_factors=factors,
            seed=args.seed,
            basis=args.basis,
            xc=args.xc,
            grid_level=args.grid_level,
            density_fit=True,
            density_fit_auxbasis=args.density_fit_auxbasis,
            id_prefix=args.id_prefix,
            dataset_name=args.dataset_name,
        )
        count = write_molecules(args.output, molecules)
        print(f"Wrote {count} distorted geometries from {len(parents)} parents")
        return 0
    if args.command == "generate-diverse-challenge":
        functionals = [value.strip() for value in args.functionals.split(",")]
        bases = [value.strip() for value in args.bases.split(",")]
        molecules = expand_electronic_conditions(
            generate_diverse_challenge(),
            functionals=functionals,
            bases=bases,
        )
        count = write_molecules(args.output, molecules)
        print(
            f"Wrote {count} diverse benchmark calculations "
            f"({len(functionals)} functionals x {len(bases)} bases)"
        )
        return 0
    if args.command == "generate-mechanistic-atlas":
        functionals = [value.strip() for value in args.functionals.split(",")]
        bases = [value.strip() for value in args.bases.split(",")]
        molecules = expand_mechanistic_conditions(
            generate_mechanistic_atlas(),
            functionals=functionals,
            bases=bases,
        )
        count = write_molecules(args.output, molecules)
        print(
            f"Wrote {count} mechanistic SCF-stability calculations "
            f"({len(functionals)} functionals x {len(bases)} bases)"
        )
        return 0
    if args.command == "generate-publication-benchmark":
        molecules = [
            *expand_electronic_conditions(generate_diverse_challenge()),
            *expand_mechanistic_conditions(generate_mechanistic_atlas()),
        ]
        count = write_molecules(args.output, molecules)
        print(
            f"Wrote {count} publication benchmark configurations "
            "from the diverse challenge and mechanistic stability atlas"
        )
        return 0
    if args.command == "generate-dft-difficulty-atlas":
        functionals = [value.strip() for value in args.functionals.split(",")]
        bases = [value.strip() for value in args.bases.split(",")]
        molecules = list(
            generate_dft_difficulty_atlas(
                functionals=functionals,
                bases=bases,
                grid_level=args.grid_level,
            )
        )
        count = write_molecules(args.output, molecules)
        report = atlas_scale_report(molecules)
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
        if args.splits:
            split_manifest = make_transfer_split_manifest(molecules)
            args.splits.parent.mkdir(parents=True, exist_ok=True)
            args.splits.write_text(
                json.dumps(split_manifest, indent=2), encoding="utf-8"
            )
        print(
            f"Wrote {count} atlas configurations; "
            f"planned SCF calculations with default policy set: "
            f"{report['planned_scf_calculations']}"
        )
        return 0
    if args.command == "generate-grid-audit":
        count = write_molecules(args.output, generate_grid_sensitivity_audit())
        print(f"Wrote {count} DFT quadrature-grid audit configurations")
        return 0
    if args.command == "diagnose-model":
        report = evaluate_model_diagnostics(
            args.baselines,
            args.newton,
            args.splits,
            args.model,
            prefix_cycles=args.prefix_cycles,
            threshold=args.threshold,
            bins=args.bins,
            permutation_repeats=args.permutation_repeats,
            seed=args.seed,
        )
        write_model_diagnostics(args.output, report)
        print(json.dumps(report, indent=2))
        return 0
    if args.command == "analyze-failure-modes":
        report = analyze_failure_modes(args.results, primary_strategy=args.strategy)
        write_failure_mode_analysis(args.output, report)
        print(json.dumps(report, indent=2))
        return 0
    if args.command == "analyze-transfer":
        report = analyze_frozen_transfer(
            args.default, args.adaptive, threads=args.threads
        )
        write_transfer_analysis(args.output, report)
        print(json.dumps(report, indent=2))
        return 0
    if args.command == "validate-diverse":
        molecules = list(read_molecules(args.input))
        report = validate_diverse_manifest(molecules)
        if args.splits:
            split_manifest = json.loads(args.splits.read_text(encoding="utf-8"))
            report["family_split_validation"] = validate_family_splits(
                molecules, split_manifest
            )
            report["valid"] = (
                report["valid"] and report["family_split_validation"]["valid"]
            )
        if args.output:
            write_benchmark_analysis(args.output, report)
        print(json.dumps(report, indent=2))
        return 0 if report["valid"] else 1
    if args.command == "analyze-diverse":
        report = analyze_diverse_benchmark(
            args.manifest,
            args.results,
            expected_policies=[
                value.strip() for value in args.expected_policies.split(",")
            ],
            threads=args.threads,
            energy_tolerance=args.energy_tolerance,
            bootstrap_samples=args.bootstrap_samples,
            seed=args.seed,
        )
        write_benchmark_analysis(args.output, report)
        print(json.dumps(report, indent=2))
        return 0
    if args.command == "analyze-stability":
        report = analyze_stability_audit(
            args.manifest, args.results, threads=args.threads
        )
        write_stability_analysis(args.output, report)
        print(json.dumps(report, indent=2))
        return 0
    if args.command == "analyze-grid-audit":
        report = analyze_grid_files(
            args.results,
            reference_grid=args.reference_grid,
            energy_tolerance=args.energy_tolerance,
            dipole_tolerance=args.dipole_tolerance,
            grid_electron_tolerance=args.grid_electron_tolerance,
        )
        write_grid_analysis(args.output, report)
        print(json.dumps(report, indent=2))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
