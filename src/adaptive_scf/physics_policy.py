from __future__ import annotations

import math
import platform
import time
import uuid
from dataclasses import asdict, replace
from typing import Any, Mapping

from .modeling import trajectory_features
from .runner import _configure_solver, _final_diagnostics
from .schema import MoleculeSpec, RunResult, SCFStep
from .strategies import get_strategy
from .trace import TraceCollector


class PhysicsIntervention(Exception):
    def __init__(self, action: str, reasons: list[str]) -> None:
        super().__init__(f"Physics-rule intervention: {action}")
        self.action = action
        self.reasons = reasons


def choose_physics_action(features: Mapping[str, float]) -> tuple[str, list[str]]:
    """Choose a solver using fixed-point and orbital-response diagnostics.

    The thresholds are theory-motivated and fixed before the diverse
    production benchmark; they are not fitted on its outcomes.
    """
    contraction = _finite(features.get("commutator_contraction_factor"))
    antialignment = _finite(features.get("density_step_antialignment_fraction"))
    energy_increase = _finite(features.get("energy_increase_fraction"))
    gap = _finite(features.get("minimum_gap"))
    scaled_residual = _finite(features.get("gap_scaled_commutator_log10"))
    last_residual = _finite(features.get("last_commutator_log10"))

    if contraction is not None and contraction <= 0.7:
        return "default", ["commutator residual shows strong local contraction"]
    if (
        contraction is not None
        and contraction >= 1.25
        and last_residual is not None
        and last_residual >= -2.0
        and (gap is None or gap >= 0.05)
    ):
        return "newton", [
            "commutator residual is rapidly expanding",
            "orbital gap is not near-degenerate",
        ]
    if (
        gap is not None
        and gap <= 0.05
        and scaled_residual is not None
        and scaled_residual >= 0.3
    ):
        return "newton", [
            "near-degeneracy is accompanied by a severe scaled residual",
            "first-order orbital response is ineffective",
        ]
    if (
        gap is not None
        and gap <= 0.05
        and scaled_residual is not None
        and scaled_residual >= -1.0
    ):
        return "level_shift", [
            "small orbital gap implies large independent-particle response",
            "commutator remains large relative to the gap",
        ]
    if (
        antialignment is not None
        and antialignment >= 0.34
        and contraction is not None
        and contraction >= 1.0
    ):
        return "ediis", [
            "successive density updates oppose one another",
            "commutator residual is noncontractive",
        ]
    if energy_increase is not None and energy_increase >= 0.4:
        return "ediis", ["SCF energy is repeatedly nonmonotone"]
    if contraction is not None and contraction >= 0.9:
        return "damped", ["commutator contraction is too slow"]
    return "default", ["fixed-point residual contracts acceptably"]


class PhysicsDecisionCallback:
    def __init__(
        self,
        collector: TraceCollector,
        molecule: MoleculeSpec,
        *,
        decision_cycle: int,
    ) -> None:
        self.collector = collector
        self.molecule = molecule
        self.decision_cycle = decision_cycle
        self.action: str | None = None
        self.reasons: list[str] = []

    def __call__(self, envs: Mapping[str, Any]) -> None:
        self.collector(envs)
        if self.action is not None or len(self.collector.steps) != self.decision_cycle:
            return
        features = trajectory_features(
            asdict(self.molecule),
            [asdict(step) for step in self.collector.steps],
            prefix_cycles=self.decision_cycle,
        )
        self.action, self.reasons = choose_physics_action(features)
        if self.action != "default":
            raise PhysicsIntervention(self.action, self.reasons)


def run_physics_policy_calculation(
    spec: MoleculeSpec,
    *,
    decision_cycle: int = 5,
    max_cycle: int = 50,
    late_newton_fallback: bool = True,
    stability_analysis: bool = False,
) -> RunResult:
    if decision_cycle <= 0:
        raise ValueError("decision_cycle must be positive")

    run_id = str(uuid.uuid4())
    started = time.perf_counter()
    prefix = TraceCollector()
    intervention_trace = TraceCollector()
    fallback_trace = TraceCollector()
    phase_seconds: dict[str, float] = {}
    action = "default_finished_before_decision"
    reasons: list[str] = []
    final_field = None
    energy = None
    pyscf = None
    steps: list[SCFStep] = []
    settings = {
        "decision_cycle": decision_cycle,
        "max_cycle": max_cycle,
        "late_newton_fallback": late_newton_fallback,
        "policy": "fixed_physics_rules_v1",
        "fresh_start_interventions": True,
        "stability_analysis": stability_analysis,
    }

    try:
        default_field, pyscf = _configure_solver(spec, get_strategy("default"))
        default_field.max_cycle = max_cycle
        callback = PhysicsDecisionCallback(prefix, spec, decision_cycle=decision_cycle)
        default_field.callback = callback
        phase_started = time.perf_counter()
        try:
            energy = float(default_field.kernel())
            phase_seconds["default"] = time.perf_counter() - phase_started
            action = callback.action or action
            reasons = callback.reasons
            final_field = default_field
            steps = list(prefix.steps)
        except PhysicsIntervention as intervention:
            phase_seconds["default_prefix"] = time.perf_counter() - phase_started
            action = intervention.action
            reasons = intervention.reasons
            intervention_field, _ = _configure_solver(
                spec, get_strategy(intervention.action)
            )
            intervention_field.max_cycle = max_cycle
            intervention_field.callback = intervention_trace
            phase_started = time.perf_counter()
            energy = float(intervention_field.kernel())
            phase_seconds[intervention.action] = time.perf_counter() - phase_started
            final_field = intervention_field
            steps = _combine(prefix.steps, intervention_trace.steps)

        if (
            final_field is not None
            and not final_field.converged
            and late_newton_fallback
            and action != "newton"
        ):
            newton_field, _ = _configure_solver(spec, get_strategy("newton"))
            newton_field.max_cycle = max_cycle
            newton_field.callback = fallback_trace
            phase_started = time.perf_counter()
            energy = float(newton_field.kernel())
            phase_seconds["late_newton"] = time.perf_counter() - phase_started
            final_field = newton_field
            steps = _combine(steps, fallback_trace.steps)
            action = f"{action}_then_newton"

        assert final_field is not None
        diagnostics = _final_diagnostics(
            final_field,
            spec,
            _collector_from_steps(steps),
            stability_analysis=stability_analysis,
        )
        return RunResult(
            run_id=run_id,
            molecule=spec,
            strategy="physics_rule",
            settings=settings,
            converged=bool(final_field.converged),
            final_energy=energy,
            cycles=len(steps),
            wall_seconds=time.perf_counter() - started,
            steps=steps,
            diagnostics=diagnostics,
            metadata={
                "pyscf_version": pyscf.__version__,
                "python_version": platform.python_version(),
                "platform": platform.platform(),
                "physics_action": action,
                "physics_reasons": reasons,
                "phase_seconds": phase_seconds,
            },
        )
    except Exception as exc:
        return RunResult(
            run_id=run_id,
            molecule=spec,
            strategy="physics_rule",
            settings=settings,
            converged=False,
            final_energy=None,
            cycles=len(prefix.steps)
            + len(intervention_trace.steps)
            + len(fallback_trace.steps),
            wall_seconds=time.perf_counter() - started,
            steps=_combine(
                _combine(prefix.steps, intervention_trace.steps),
                fallback_trace.steps,
            ),
            error_type=type(exc).__name__,
            error_message=str(exc),
            metadata={
                "physics_action": action,
                "physics_reasons": reasons,
                "phase_seconds": phase_seconds,
            },
        )


def _finite(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _combine(left, right) -> list[SCFStep]:
    output = list(left)
    offset = len(output)
    output.extend(
        replace(step, cycle=offset + index) for index, step in enumerate(right, start=1)
    )
    return output


def _collector_from_steps(steps) -> TraceCollector:
    collector = TraceCollector()
    collector.extend(steps)
    return collector
