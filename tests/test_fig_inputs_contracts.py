"""Phase 06 tests for figure input contracts."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from ria.viz.fig1_signature import render as render_fig1
from scripts.make_figures import validate_gated_rows


def test_validate_gated_rows_rejects_truncation() -> None:
    frame = pd.DataFrame(
        [
            {"was_truncated": False, "semantics_violation": False},
            {"was_truncated": True, "semantics_violation": False},
        ]
    )
    with pytest.raises(ValueError, match="was_truncated=True"):
        validate_gated_rows(frame)


def test_validate_gated_rows_rejects_semantics_violations() -> None:
    frame = pd.DataFrame(
        [
            {"was_truncated": False, "semantics_violation": False},
            {"was_truncated": False, "semantics_violation": True},
        ]
    )
    with pytest.raises(ValueError, match="semantics_violation=True"):
        validate_gated_rows(frame)


def test_fig1_fails_fast_when_required_columns_missing(tmp_path: Path) -> None:
    bad = pd.DataFrame([{"model_id": "m", "task_id": "t"}])
    with pytest.raises(ValueError, match="missing required columns"):
        render_fig1(
            bad,
            output_pdf=tmp_path / "fig1.pdf",
            output_png=tmp_path / "fig1.png",
            footer_text="run_id(s): smoke | plan_hash: deadbeef",
            model_order=["m"],
            task_order=["t"],
            family_order=["quotes"],
        )
