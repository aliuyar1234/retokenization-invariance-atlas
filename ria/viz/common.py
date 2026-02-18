"""Shared utilities for figure rendering."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import pandas as pd


def require_columns(frame: pd.DataFrame, required: Iterable[str], *, label: str) -> None:
    """Raise if required columns are missing."""
    missing = [col for col in required if col not in frame.columns]
    if missing:
        listed = ", ".join(sorted(missing))
        raise ValueError(f"{label} is missing required columns: {listed}")


def save_figure(
    fig: plt.Figure,
    *,
    pdf_path: str | Path,
    png_path: str | Path,
    dpi: int = 220,
) -> None:
    """Save both PDF and PNG outputs with stable paths."""
    pdf = Path(pdf_path)
    png = Path(png_path)
    pdf.parent.mkdir(parents=True, exist_ok=True)
    png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(pdf, format="pdf", bbox_inches="tight")
    fig.savefig(png, format="png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def add_footer(fig: plt.Figure, footer_text: str) -> None:
    """Add common footer with run_id(s) and plan hash."""
    fig.text(
        0.01,
        0.004,
        footer_text,
        ha="left",
        va="bottom",
        fontsize=6,
        color="#444444",
    )


def analysis_plan_hash(path: str | Path) -> str:
    """Return short SHA-256 hash for analysis-plan provenance."""
    text = Path(path).read_bytes()
    return sha256(text).hexdigest()[:12]


def format_run_ids(run_ids: Iterable[str], *, max_items: int = 2) -> str:
    """Format a compact run_id summary for figure footers."""
    ordered = sorted({str(v) for v in run_ids if str(v).strip()})
    if not ordered:
        return "none"
    if len(ordered) <= max_items:
        return ", ".join(ordered)
    head = ", ".join(ordered[:max_items])
    return f"{head}, +{len(ordered) - max_items} more"


def ordered_with_preference(values: Iterable[str], preferred: list[str]) -> list[str]:
    """Apply preferred ordering while retaining unknown values."""
    seen = {str(v) for v in values}
    ordered = [item for item in preferred if item in seen]
    extras = sorted(seen.difference(set(ordered)))
    return ordered + extras
