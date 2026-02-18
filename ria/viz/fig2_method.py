"""Fig2: Method diagram for audit, gates, and mitigation."""

from __future__ import annotations

from pathlib import Path

from matplotlib.patches import FancyBboxPatch
import matplotlib.pyplot as plt

from ria.viz.common import add_footer, save_figure


def render(
    *,
    output_pdf: str | Path,
    output_png: str | Path,
    footer_text: str,
) -> None:
    """Render Figure 2 to PDF and PNG."""
    fig, ax = plt.subplots(figsize=(14.5, 8.6))
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    boxes = {
        "slice": _draw_box(ax, 0.03, 0.78, 0.22, 0.14, "1) Dataset slice selection\n(Deterministic seeds)"),
        "variants": _draw_box(ax, 0.30, 0.78, 0.22, 0.14, "2) Variant generation\nCLEAN, O1..O6, canon(*)"),
        "sem": _draw_box(ax, 0.57, 0.78, 0.22, 0.14, "3) Semantics gate\nsemcanon(clean)==semcanon(variant)"),
        "trunc": _draw_box(
            ax,
            0.30,
            0.56,
            0.22,
            0.14,
            "4) No-truncation gate\nDrop example if ANY variant\nwould truncate (paired design)",
        ),
        "score": _draw_box(
            ax,
            0.57,
            0.56,
            0.22,
            0.14,
            "5) Deterministic scoring\nlogprob / teacher-forced fallback",
        ),
        "metrics": _draw_box(ax, 0.03, 0.34, 0.22, 0.14, "6) Metrics\nRIS, Flip, TD, Margin"),
        "canon": _draw_box(
            ax,
            0.30,
            0.34,
            0.22,
            0.14,
            "7) Canonicalization\ncanon_min / canon_full\n+ no-harm on CLEAN",
        ),
        "outputs": _draw_box(
            ax,
            0.57,
            0.34,
            0.34,
            0.14,
            "8) Outputs\nmain_results / per_example / ablations /\nfigures / drops / gate report",
        ),
    }

    _connect(ax, boxes["slice"], boxes["variants"])
    _connect(ax, boxes["variants"], boxes["sem"])
    _connect(ax, boxes["sem"], boxes["trunc"])
    _connect(ax, boxes["trunc"], boxes["score"])
    _connect(ax, boxes["score"], boxes["outputs"])
    _connect(ax, boxes["trunc"], boxes["metrics"], via="down_left")
    _connect(ax, boxes["metrics"], boxes["canon"])
    _connect(ax, boxes["canon"], boxes["outputs"])

    ax.text(
        0.03,
        0.16,
        "Scope-only perturbations: BoolQ(PASSAGE+QUESTION), ARC/MMLU(QUESTION).\n"
        "Scaffold bytes (Options/labels/Answer marker) remain invariant and hash-checked.",
        fontsize=10,
        va="top",
        color="#222222",
    )
    fig.subplots_adjust(top=0.95, bottom=0.09)
    add_footer(fig, footer_text)
    save_figure(fig, pdf_path=output_pdf, png_path=output_png)


def _draw_box(ax: plt.Axes, x: float, y: float, w: float, h: float, text: str) -> FancyBboxPatch:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.012",
        linewidth=1.2,
        edgecolor="#2c3e50",
        facecolor="#f7fbff",
    )
    ax.add_patch(patch)
    ax.text(x + w / 2.0, y + h / 2.0, text, ha="center", va="center", fontsize=9.5)
    return patch


def _connect(ax: plt.Axes, src: FancyBboxPatch, dst: FancyBboxPatch, via: str = "right") -> None:
    sx, sy = src.get_x(), src.get_y()
    sw, sh = src.get_width(), src.get_height()
    dx, dy = dst.get_x(), dst.get_y()
    dw, dh = dst.get_width(), dst.get_height()

    if via == "down_left":
        start = (sx + sw * 0.50, sy)
        end = (dx + dw * 0.40, dy + dh)
    else:
        start = (sx + sw, sy + sh * 0.5)
        end = (dx, dy + dh * 0.5)
    ax.annotate(
        "",
        xy=end,
        xytext=start,
        arrowprops={"arrowstyle": "->", "lw": 1.3, "color": "#34495e"},
    )
