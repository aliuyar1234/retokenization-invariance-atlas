"""Phase 05 tests for analysis-plan enforcement."""

from __future__ import annotations

import pytest

from ria.analysis.plan_enforce import (
    PlanEnforcementError,
    enforce_primary_output,
    load_analysis_plan,
)


def test_primary_export_rejects_metric_not_in_analysis_plan() -> None:
    plan = load_analysis_plan("plans/analysis_plan.yaml")
    with pytest.raises(PlanEnforcementError):
        enforce_primary_output(
            plan,
            models=["google/gemma-2-2b-it"],
            tasks=["boolq"],
            operators=["O1"],
            metrics=["definitely_not_in_plan"],
            output_name="outputs/tables/main_results.csv",
        )


def test_primary_export_accepts_in_plan_metric_set() -> None:
    plan = load_analysis_plan("plans/analysis_plan.yaml")
    enforce_primary_output(
        plan,
        models=["google/gemma-2-2b-it"],
        tasks=["boolq"],
        operators=["O1", "O2"],
        metrics=["acc_clean", "acc_pert", "delta_acc_pp", "ris", "flip_rate", "td_lcs_scope"],
        output_name="outputs/tables/main_results.csv",
    )
