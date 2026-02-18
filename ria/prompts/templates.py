"""Prompt templates and scope/scaffold extraction for RIA."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

PLACEHOLDER = "<<SCOPE>>"

TEMPLATE_A_BOOLQ_PREFIX = (
    "Task: Use the passage to answer the question. Choose exactly one option letter.\n"
    "\n"
    "Passage:\n"
)
TEMPLATE_A_BOOLQ_MID = "\n\nQuestion:\n"
TEMPLATE_A_BOOLQ_SUFFIX = "\n\nOptions:\nA) Yes\nB) No\n\nAnswer:\n"

TEMPLATE_A_MCQ_PREFIX = "Task: Choose exactly one option letter.\n\nQuestion:\n"
TEMPLATE_A_MCQ_SUFFIX = "\n\nOptions:\nA) {A}\nB) {B}\nC) {C}\nD) {D}\n\nAnswer:\n"

TEMPLATE_B_BOOLQ_PREFIX = (
    "Read the passage and answer the question. Reply with one letter: A or B.\n"
    "\n"
)
TEMPLATE_B_BOOLQ_MID = "\n\nQ: "
TEMPLATE_B_BOOLQ_SUFFIX = "\n\nA) Yes\nB) No\n\nAnswer:\n"

TEMPLATE_B_MCQ_PREFIX = "Select the correct option. Reply with exactly one letter.\n\n"
TEMPLATE_B_MCQ_SUFFIX = "\n\n(A) {A}\n(B) {B}\n(C) {C}\n(D) {D}\n\nAnswer:\n"


@dataclass(frozen=True)
class PromptBundle:
    """Prompt construction output used in gating and later logging."""

    prompt_text: str
    scope_text: str
    scope_spans_in_prompt: list[tuple[int, int]]
    options: list[str]
    gold_label: str
    options_block_bytes: bytes
    answer_marker_bytes: bytes
    scaffold_bytes: bytes


@dataclass(frozen=True)
class ScaffoldBytes:
    """Scaffold byte slices extracted from a prompt."""

    options_block_bytes: bytes
    answer_marker_bytes: bytes
    scaffold_bytes: bytes


def build_prompt(
    task_id: str,
    example: Mapping[str, Any] | Any,
    template_id: str = "A",
) -> PromptBundle:
    """Build prompt for a normalized example."""
    question = _required_value(example, "question")
    passage = _optional_value(example, "passage")
    choices = _optional_value(example, "choices")
    gold_label = _required_value(example, "gold_label")

    if task_id == "boolq":
        if passage is None:
            raise ValueError("BoolQ example requires passage")
        return _build_boolq_prompt(
            _normalize_newlines(str(passage)),
            _normalize_newlines(str(question)),
            str(gold_label),
            template_id=template_id,
        )

    if task_id in {"arc_challenge", "mmlu_subset"}:
        if not isinstance(choices, list) or len(choices) != 4:
            raise ValueError(f"{task_id} example requires 4 choices")
        choices_str = [_normalize_newlines(str(choice)) for choice in choices]
        return _build_mcq_prompt(
            _normalize_newlines(str(question)),
            choices_str,
            str(gold_label),
            template_id=template_id,
        )

    raise ValueError(f"Unsupported task_id: {task_id}")


def build_prompt_from_scope(
    task_id: str,
    example: Mapping[str, Any] | Any,
    scope_text: str,
    template_id: str = "A",
) -> PromptBundle:
    """Build prompt using a variant scope while preserving scaffold structure."""
    gold_label = str(_required_value(example, "gold_label"))
    scope_text = _normalize_newlines(scope_text)

    if task_id == "boolq":
        original_passage = _normalize_newlines(str(_required_value(example, "passage")))
        split_at = len(original_passage)
        if split_at >= len(scope_text):
            passage = scope_text
            question = ""
        else:
            passage = scope_text[:split_at]
            # Scope convention is passage + delimiter + question.
            question = scope_text[split_at + 1 :]
        return _build_boolq_prompt(passage, question, gold_label, template_id=template_id)

    if task_id in {"arc_challenge", "mmlu_subset"}:
        choices = _optional_value(example, "choices")
        if not isinstance(choices, list) or len(choices) != 4:
            raise ValueError(f"{task_id} example requires 4 choices")
        choices_str = [_normalize_newlines(str(choice)) for choice in choices]
        return _build_mcq_prompt(scope_text, choices_str, gold_label, template_id=template_id)

    raise ValueError(f"Unsupported task_id: {task_id}")


def extract_scaffold_bytes(
    prompt_text: str,
    scope_spans_in_prompt: list[tuple[int, int]] | None = None,
    placeholder: str = PLACEHOLDER,
) -> ScaffoldBytes:
    """Extract scaffold byte slices and masked scaffold bytes."""
    _assert_newline_policy(prompt_text)
    lines = prompt_text.splitlines(keepends=True)
    idx_options = _find_options_start(lines)
    idx_answer = _find_answer_marker(lines)
    if idx_options >= idx_answer:
        raise ValueError("Invalid scaffold line ordering: options block must precede answer marker")

    options_block = "".join(lines[idx_options : idx_answer + 1]).encode("utf-8")
    answer_marker = lines[idx_answer].encode("utf-8")
    spans = scope_spans_in_prompt or []
    masked = _mask_spans(prompt_text, spans, placeholder=placeholder).encode("utf-8")
    return ScaffoldBytes(
        options_block_bytes=options_block,
        answer_marker_bytes=answer_marker,
        scaffold_bytes=masked,
    )


def _build_boolq_prompt(passage: str, question: str, gold_label: str, template_id: str) -> PromptBundle:
    if template_id == "A":
        segments = [
            ("const", TEMPLATE_A_BOOLQ_PREFIX),
            ("scope", passage),
            ("const", TEMPLATE_A_BOOLQ_MID),
            ("scope", question),
            ("const", TEMPLATE_A_BOOLQ_SUFFIX),
        ]
    elif template_id == "B":
        segments = [
            ("const", TEMPLATE_B_BOOLQ_PREFIX),
            ("scope", passage),
            ("const", TEMPLATE_B_BOOLQ_MID),
            ("scope", question),
            ("const", TEMPLATE_B_BOOLQ_SUFFIX),
        ]
    else:
        raise ValueError(f"Unsupported template_id: {template_id}")

    prompt_text, spans = _compose_prompt(segments)
    scope_text = f"{passage}\n{question}"
    options = [" A", " B"]
    scaffold = extract_scaffold_bytes(prompt_text, spans)
    return PromptBundle(
        prompt_text=prompt_text,
        scope_text=scope_text,
        scope_spans_in_prompt=spans,
        options=options,
        gold_label=gold_label,
        options_block_bytes=scaffold.options_block_bytes,
        answer_marker_bytes=scaffold.answer_marker_bytes,
        scaffold_bytes=scaffold.scaffold_bytes,
    )


def _build_mcq_prompt(
    question: str, choices: list[str], gold_label: str, template_id: str
) -> PromptBundle:
    if template_id == "A":
        suffix = TEMPLATE_A_MCQ_SUFFIX.format(A=choices[0], B=choices[1], C=choices[2], D=choices[3])
        segments = [("const", TEMPLATE_A_MCQ_PREFIX), ("scope", question), ("const", suffix)]
    elif template_id == "B":
        suffix = TEMPLATE_B_MCQ_SUFFIX.format(A=choices[0], B=choices[1], C=choices[2], D=choices[3])
        segments = [("const", TEMPLATE_B_MCQ_PREFIX), ("scope", question), ("const", suffix)]
    else:
        raise ValueError(f"Unsupported template_id: {template_id}")

    prompt_text, spans = _compose_prompt(segments)
    options = [" A", " B", " C", " D"]
    scaffold = extract_scaffold_bytes(prompt_text, spans)
    return PromptBundle(
        prompt_text=prompt_text,
        scope_text=question,
        scope_spans_in_prompt=spans,
        options=options,
        gold_label=gold_label,
        options_block_bytes=scaffold.options_block_bytes,
        answer_marker_bytes=scaffold.answer_marker_bytes,
        scaffold_bytes=scaffold.scaffold_bytes,
    )


def _compose_prompt(segments: list[tuple[str, str]]) -> tuple[str, list[tuple[int, int]]]:
    text_parts: list[str] = []
    spans: list[tuple[int, int]] = []
    cursor = 0

    for segment_kind, value in segments:
        text_parts.append(value)
        seg_len = len(value)
        if segment_kind == "scope":
            spans.append((cursor, cursor + seg_len))
        cursor += seg_len

    prompt = "".join(text_parts)
    if not prompt.endswith("Answer:\n"):
        raise ValueError("Prompt must end with exact marker 'Answer:\\n'")
    _assert_newline_policy(prompt)
    return prompt, spans


def _find_options_start(lines: list[str]) -> int:
    for idx, line in enumerate(lines):
        if line == "Options:\n":
            return idx

    for idx, line in enumerate(lines):
        if line.startswith("A) ") or line.startswith("(A) "):
            return idx
    raise ValueError("Options block start not found")


def _find_answer_marker(lines: list[str]) -> int:
    for idx, line in enumerate(lines):
        if line == "Answer:\n":
            return idx
    raise ValueError("Answer marker line not found")


def _mask_spans(text: str, spans: list[tuple[int, int]], placeholder: str = PLACEHOLDER) -> str:
    if not spans:
        return text

    spans_sorted = sorted(spans)
    out: list[str] = []
    cursor = 0
    for start, end in spans_sorted:
        if start < cursor or end < start:
            raise ValueError("Invalid or overlapping scope spans")
        out.append(text[cursor:start])
        out.append(placeholder)
        cursor = end
    out.append(text[cursor:])
    return "".join(out)


def _normalize_newlines(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _assert_newline_policy(prompt_text: str) -> None:
    if "\r" in prompt_text:
        raise ValueError("Prompt violates newline policy: only '\\n' is allowed")


def _required_value(example: Mapping[str, Any] | Any, field: str) -> Any:
    value = _optional_value(example, field)
    if value is None:
        raise ValueError(f"Missing required field '{field}'")
    return value


def _optional_value(example: Mapping[str, Any] | Any, field: str) -> Any | None:
    if isinstance(example, Mapping):
        return example.get(field)
    return getattr(example, field, None)
