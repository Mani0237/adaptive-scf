from __future__ import annotations

import uuid
from dataclasses import replace
from typing import Sequence

from .runner import run_calculation
from .schema import MoleculeSpec, RunResult
from .strategies import get_strategy


def run_cascade_calculation(
    molecule: MoleculeSpec,
    *,
    stages: Sequence[str] = ("default", "ediis", "adiis", "newton"),
    stage_cycles: Sequence[int] = (12, 20, 20, 50),
) -> RunResult:
    """Run a strong rule-based fresh-start solver cascade."""
    if not stages or len(stages) != len(stage_cycles):
        raise ValueError("stages and stage_cycles must have equal nonzero length")
    if any(cycles <= 0 for cycles in stage_cycles):
        raise ValueError("stage cycle limits must be positive")

    total_seconds = 0.0
    combined_steps = []
    stage_reports = []
    final = None
    for stage, max_cycle in zip(stages, stage_cycles):
        result = run_calculation(
            molecule, get_strategy(stage), max_cycle=int(max_cycle)
        )
        offset = len(combined_steps)
        combined_steps.extend(
            replace(step, cycle=offset + index)
            for index, step in enumerate(result.steps, start=1)
        )
        total_seconds += result.wall_seconds
        stage_reports.append(
            {
                "strategy": stage,
                "max_cycle": int(max_cycle),
                "converged": result.converged,
                "cycles": result.cycles,
                "wall_seconds": result.wall_seconds,
                "error_type": result.error_type,
            }
        )
        final = result
        if result.converged:
            break

    assert final is not None
    return RunResult(
        run_id=str(uuid.uuid4()),
        molecule=molecule,
        strategy="cascade_" + "_".join(stages),
        settings={
            "stages": list(stages),
            "stage_cycles": [int(value) for value in stage_cycles],
            "fresh_start_each_stage": True,
        },
        converged=final.converged,
        final_energy=final.final_energy,
        cycles=len(combined_steps),
        wall_seconds=total_seconds,
        steps=combined_steps,
        diagnostics=final.diagnostics,
        error_type=final.error_type,
        error_message=final.error_message,
        metadata={"cascade_stages": stage_reports},
    )
