"""Analysis-plan loading and enforcement for primary outputs."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import yaml

DEFAULT_PLAN_PATH = Path("plans/analysis_plan.yaml")


class PlanEnforcementError(ValueError):
    """Raised when a requested primary output violates analysis_plan.yaml."""


@dataclass(frozen=True)
class AnalysisPlan:
    """Normalized primary/secondary/exploratory selections."""

    primary_models: frozenset[str]
    primary_tasks: frozenset[str]
    primary_operators_core: frozenset[str]
    primary_metrics: frozenset[str]
    secondary_metrics: frozenset[str]
    exploratory_fdr_method: str | None
    exploratory_fdr_q: float | None


def load_analysis_plan(path: str | Path = DEFAULT_PLAN_PATH) -> AnalysisPlan:
    """Load and normalize plans/analysis_plan.yaml."""
    payload = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise PlanEnforcementError(f"Expected mapping at {path}")

    primary = payload.get("primary")
    if not isinstance(primary, dict):
        raise PlanEnforcementError("analysis plan is missing `primary` mapping")

    secondary = payload.get("secondary") or {}
    exploratory = payload.get("exploratory") or {}
    fdr_cfg = exploratory.get("fdr_cell_flags") or {}

    return AnalysisPlan(
        primary_models=frozenset(_str_list(primary.get("models", []))),
        primary_tasks=frozenset(_str_list(primary.get("tasks", []))),
        primary_operators_core=frozenset(_str_list(primary.get("operators_core", []))),
        primary_metrics=frozenset(_str_list(primary.get("metrics", []))),
        secondary_metrics=frozenset(_str_list(secondary.get("metrics", []))),
        exploratory_fdr_method=str(fdr_cfg.get("method")) if fdr_cfg else None,
        exploratory_fdr_q=float(fdr_cfg.get("q")) if fdr_cfg and fdr_cfg.get("q") is not None else None,
    )


def enforce_primary_output(
    plan: AnalysisPlan,
    *,
    models: Iterable[str],
    tasks: Iterable[str],
    operators: Iterable[str],
    metrics: Iterable[str],
    output_name: str,
) -> None:
    """Enforce primary output constraints from analysis_plan.yaml."""
    _enforce_subset(
        observed={str(v) for v in models},
        allowed=set(plan.primary_models),
        label="models",
        output_name=output_name,
    )
    _enforce_subset(
        observed={str(v) for v in tasks},
        allowed=set(plan.primary_tasks),
        label="tasks",
        output_name=output_name,
    )
    _enforce_subset(
        observed={str(v) for v in operators},
        allowed=set(plan.primary_operators_core),
        label="operators_core",
        output_name=output_name,
    )
    _enforce_subset(
        observed={str(v) for v in metrics},
        allowed=set(plan.primary_metrics),
        label="metrics",
        output_name=output_name,
    )


def is_primary_metric(plan: AnalysisPlan, metric: str) -> bool:
    """Return True iff metric is precommitted in the primary section."""
    return metric in plan.primary_metrics


def classify_metric(plan: AnalysisPlan, metric: str) -> str:
    """Classify metric name as primary/secondary/exploratory."""
    if metric in plan.primary_metrics:
        return "primary"
    if metric in plan.secondary_metrics:
        return "secondary"
    return "exploratory"


def _enforce_subset(
    observed: set[str],
    allowed: set[str],
    label: str,
    output_name: str,
) -> None:
    illegal = sorted(observed - allowed)
    if illegal:
        raise PlanEnforcementError(
            f"{output_name} violates primary analysis plan: "
            f"{label} not allowed -> {', '.join(illegal)}"
        )


def _str_list(values: object) -> list[str]:
    if not isinstance(values, list):
        return []
    return [str(v) for v in values]
