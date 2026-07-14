from __future__ import annotations

import platform
import time
import uuid
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Dict, Mapping

import joblib
import numpy as np

from .modeling import trajectory_features
from .runner import _configure_solver, _final_diagnostics
from .schema import MoleculeSpec, RunResult, SCFStep
from .strategies import get_strategy
from .trace import TraceCollector


class NewtonIntervention(Exception):
    def __init__(self, density_matrix: np.ndarray, probability: float) -> None:
        super().__init__(f"Newton intervention at probability {probability:.3f}")
        self.density_matrix = np.array(density_matrix, copy=True)
        self.probability = probability


class _BinaryClassifier:
    classes_ = np.asarray([0, 1])


class ThresholdHeuristicModel:
    """Model-compatible adapter for a frozen single-feature threshold rule."""

    named_steps = {"classifier": _BinaryClassifier()}

    def __init__(
        self, feature_name: str, score_threshold: float, direction: float = 1.0
    ) -> None:
        self.feature_names_ = [feature_name]
        self.score_threshold = float(score_threshold)
        self.direction = float(direction)

    def predict_proba(self, matrix: np.ndarray) -> np.ndarray:
        scores = np.asarray(matrix, dtype=float)[:, 0] * self.direction
        decisions = scores >= self.score_threshold
        probabilities = decisions.astype(float)
        return np.column_stack((1.0 - probabilities, probabilities))


def save_heuristic_controller(
    path: Path,
    *,
    feature_name: str,
    score_threshold: float,
    direction: float = 1.0,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model": ThresholdHeuristicModel(
            feature_name, score_threshold, direction=direction
        ),
        "report": {
            "validation": "frozen-calibration-selected-heuristic",
            "controller_type": "threshold_heuristic",
            "feature_name": feature_name,
            "score_threshold": float(score_threshold),
            "direction": float(direction),
        },
    }
    joblib.dump(bundle, path)


class AdaptiveDecisionCallback:
    def __init__(
        self,
        collector: TraceCollector,
        molecule: MoleculeSpec,
        model,
        *,
        decision_cycle: int,
        threshold: float,
    ) -> None:
        self.collector = collector
        self.molecule = molecule
        self.model = model
        self.decision_cycle = decision_cycle
        self.threshold = threshold
        self.decision: str | None = None
        self.probability: float | None = None

    def __call__(self, envs: Mapping[str, Any]) -> None:
        self.collector(envs)
        if (
            self.decision is not None
            or len(self.collector.steps) != self.decision_cycle
        ):
            return
        features = trajectory_features(
            asdict(self.molecule),
            [asdict(step) for step in self.collector.steps],
            prefix_cycles=self.decision_cycle,
        )
        feature_names = self.model.feature_names_
        matrix = np.asarray(
            [[features.get(name, np.nan) for name in feature_names]], dtype=float
        )
        classes = list(self.model.named_steps["classifier"].classes_)
        newton_column = classes.index(1)
        probability = float(self.model.predict_proba(matrix)[0, newton_column])
        self.probability = probability
        if probability >= self.threshold:
            self.decision = "newton"
            raise NewtonIntervention(envs["dm"], probability)
        self.decision = "default"


def load_controller(path: Path):
    bundle = joblib.load(path)
    if "model" not in bundle:
        raise ValueError(f"Controller bundle at {path} has no model")
    return bundle


def run_adaptive_calculation(
    spec: MoleculeSpec,
    bundle: Mapping[str, Any],
    *,
    model_path: Path,
    decision_cycle: int = 5,
    threshold: float = 0.5,
    max_cycle: int = 50,
    newton_start: str = "fresh",
    late_fallback: bool = True,
    stability_analysis: bool = False,
) -> RunResult:
    if decision_cycle <= 0:
        raise ValueError("decision_cycle must be positive")
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be between zero and one")
    if newton_start not in {"fresh", "density"}:
        raise ValueError("newton_start must be 'fresh' or 'density'")

    run_id = str(uuid.uuid4())
    started = time.perf_counter()
    default_collector = TraceCollector()
    newton_collector = TraceCollector()
    settings: Dict[str, Any] = {
        "decision_cycle": decision_cycle,
        "threshold": threshold,
        "max_cycle": max_cycle,
        "model_path": str(model_path),
        "newton_start": newton_start,
        "late_fallback": late_fallback,
        "stability_analysis": stability_analysis,
        "density_fit": spec.density_fit,
        "density_fit_auxbasis": spec.density_fit_auxbasis,
    }
    phase_seconds: Dict[str, float] = {}
    decision = "default_finished_before_decision"
    probability = None

    try:
        mean_field, pyscf = _configure_solver(spec, get_strategy("default"))
        mean_field.max_cycle = max_cycle
        decision_callback = AdaptiveDecisionCallback(
            default_collector,
            spec,
            bundle["model"],
            decision_cycle=decision_cycle,
            threshold=threshold,
        )
        mean_field.callback = decision_callback
        phase_started = time.perf_counter()
        try:
            energy = float(mean_field.kernel())
            phase_seconds["default"] = time.perf_counter() - phase_started
            final_mean_field = mean_field
            decision = decision_callback.decision or decision
            probability = decision_callback.probability
            steps = default_collector.steps
            if not mean_field.converged and late_fallback:
                decision = "late_newton"
                newton_field, _ = _configure_solver(spec, get_strategy("newton"))
                newton_field.max_cycle = max_cycle
                newton_field.callback = newton_collector
                phase_started = time.perf_counter()
                if newton_start == "density":
                    energy = float(newton_field.kernel(dm0=mean_field.make_rdm1()))
                else:
                    energy = float(newton_field.kernel())
                phase_seconds["late_newton"] = time.perf_counter() - phase_started
                final_mean_field = newton_field
                offset = len(default_collector.steps)
                steps = [
                    *default_collector.steps,
                    *[
                        replace(step, cycle=offset + index)
                        for index, step in enumerate(newton_collector.steps)
                    ],
                ]
        except NewtonIntervention as intervention:
            phase_seconds["default_prefix"] = time.perf_counter() - phase_started
            decision = "newton"
            probability = intervention.probability
            newton_field, _ = _configure_solver(spec, get_strategy("newton"))
            newton_field.max_cycle = max_cycle
            newton_field.callback = newton_collector
            phase_started = time.perf_counter()
            if newton_start == "density":
                energy = float(newton_field.kernel(dm0=intervention.density_matrix))
            else:
                energy = float(newton_field.kernel())
            phase_seconds["newton"] = time.perf_counter() - phase_started
            final_mean_field = newton_field
            offset = len(default_collector.steps)
            renumbered = [
                replace(step, cycle=offset + index)
                for index, step in enumerate(newton_collector.steps)
            ]
            steps = [*default_collector.steps, *renumbered]

        elapsed = time.perf_counter() - started
        diagnostics = _final_diagnostics(
            final_mean_field,
            spec,
            _steps_collector(steps),
            stability_analysis=stability_analysis,
        )
        metadata = {
            "pyscf_version": pyscf.__version__,
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "controller_decision": decision,
            "newton_probability": probability,
            "phase_seconds": phase_seconds,
            "default_prefix_cycles": len(default_collector.steps),
            "newton_cycles": len(newton_collector.steps),
            "model_validation": bundle.get("report", {}).get("validation"),
        }
        return RunResult(
            run_id=run_id,
            molecule=spec,
            strategy="adaptive",
            settings=settings,
            converged=bool(final_mean_field.converged),
            final_energy=energy,
            cycles=len(steps),
            wall_seconds=elapsed,
            steps=steps,
            diagnostics=diagnostics,
            metadata=metadata,
        )
    except Exception as exc:
        return RunResult(
            run_id=run_id,
            molecule=spec,
            strategy="adaptive",
            settings=settings,
            converged=False,
            final_energy=None,
            cycles=len(default_collector.steps) + len(newton_collector.steps),
            wall_seconds=time.perf_counter() - started,
            steps=[*default_collector.steps, *newton_collector.steps],
            error_type=type(exc).__name__,
            error_message=str(exc),
            metadata={
                "controller_decision": decision,
                "newton_probability": probability,
                "phase_seconds": phase_seconds,
            },
        )


def _steps_collector(steps: list[SCFStep]) -> TraceCollector:
    collector = TraceCollector()
    collector.extend(steps)
    return collector
