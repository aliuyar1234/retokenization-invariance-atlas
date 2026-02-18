"""Operator registry metadata."""

from __future__ import annotations

CORE_OPS = ["O1", "O2", "O3", "O4", "O5", "O6"]

OPERATOR_FAMILIES = {
    "quotes": ["O1", "O2"],
    "dashes": ["O3"],
    "whitespace_inject": ["O4", "O5"],
    "wrap": ["O6"],
}

OPERATOR_IMPLEMENTATION_NAMES = {
    "O1": "_o1_curly_apostrophe",
    "O2": "_o2_curly_double_quote",
    "O3": "_o3_hyphen_to_endash",
    "O4": "_o4_nbsp_inject",
    "O5": "_o5_tab_inject",
    "O6": "_o6_soft_wrap_80",
}
