"""Dataset loaders and normalizers for Phase 01 slicing."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import random
from typing import Any, Mapping

import yaml

from ria.integrity.hashes import GLOBAL_SEED, seed_for_subject


@dataclass(frozen=True)
class NormalizedExample:
    """Normalized task example used by prompt builders and slicing."""

    task_id: str
    dataset_index: int
    example_id: str
    passage: str | None
    question: str
    choices: list[str] | None
    gold_label: str
    subject: str | None


@dataclass(frozen=True)
class PreselectDrop:
    """Reasoned row for outputs/drops/preselect.jsonl."""

    task_id: str
    dataset_index: int
    example_id: str
    subject: str | None
    reason: str


def load_tasks_config(path: str | Path = "configs/tasks.yaml") -> dict[str, Any]:
    """Load task/model config used by make_slices."""
    config_path = Path(path)
    data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected dict in {config_path}, got {type(data).__name__}")
    return data


def load_task_candidates(
    task_id: str,
    task_cfg: Mapping[str, Any],
    global_seed: int = GLOBAL_SEED,
) -> tuple[list[NormalizedExample], list[PreselectDrop]]:
    """Load and normalize candidates for one task."""
    if task_id == "boolq":
        return _load_boolq(task_cfg)
    if task_id == "arc_challenge":
        return _load_arc(task_cfg)
    if task_id == "mmlu_subset":
        return _load_mmlu_subset(task_cfg, global_seed=global_seed)
    raise ValueError(f"Unsupported task_id: {task_id}")


def deterministic_shuffle_indices(total_count: int, seed: int) -> list[int]:
    """Return deterministic shuffled indices [0..total_count-1]."""
    idxs = list(range(total_count))
    rng = random.Random(seed)
    rng.shuffle(idxs)
    return idxs


def to_slice_row(example: NormalizedExample) -> dict[str, Any]:
    """Convert normalized example into the normative slice row format."""
    return {
        "dataset_index": example.dataset_index,
        "example_id": example.example_id,
        "subject": example.subject,
        "gold_label": example.gold_label,
    }


def drop_to_row(drop: PreselectDrop) -> dict[str, Any]:
    """Serialize preselect drop row."""
    return {
        "task_id": drop.task_id,
        "dataset_index": drop.dataset_index,
        "example_id": drop.example_id,
        "subject": drop.subject,
        "reason": drop.reason,
    }


def _load_dataset_rows(task_cfg: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """Load an HF dataset split into a materialized list of row mappings."""
    # On some Windows setups, importing pyarrow/datasets before torch can trigger
    # a c10.dll init failure. Preloading torch keeps replay/data loading stable.
    try:
        import torch  # noqa: F401
    except ImportError as exc:  # pragma: no cover - dependency/runtime setup issue
        raise RuntimeError("torch package is required to load task data") from exc

    try:
        from datasets import load_dataset
    except ImportError as exc:  # pragma: no cover - dependency/runtime setup issue
        raise RuntimeError("datasets package is required to load task data") from exc

    dataset_name = str(task_cfg["dataset"])
    split = str(task_cfg["split"])
    config_name = task_cfg.get("config")
    if config_name is None:
        dataset = load_dataset(dataset_name, split=split)
    else:
        dataset = load_dataset(dataset_name, str(config_name), split=split)
    return [row for row in dataset]


def _load_boolq(task_cfg: Mapping[str, Any]) -> tuple[list[NormalizedExample], list[PreselectDrop]]:
    rows = _load_dataset_rows(task_cfg)
    examples: list[NormalizedExample] = []
    drops: list[PreselectDrop] = []

    for idx, row in enumerate(rows):
        passage = _coerce_text(row.get("passage"))
        question = _coerce_text(row.get("question"))
        label = row.get("label")
        example_id = f"boolq:{idx}"

        if passage is None or question is None:
            drops.append(
                PreselectDrop(
                    task_id="boolq",
                    dataset_index=idx,
                    example_id=example_id,
                    subject=None,
                    reason="missing_passage_or_question",
                )
            )
            continue

        if label not in (0, 1):
            drops.append(
                PreselectDrop(
                    task_id="boolq",
                    dataset_index=idx,
                    example_id=example_id,
                    subject=None,
                    reason="invalid_label",
                )
            )
            continue

        gold_label = "A" if int(label) == 1 else "B"
        examples.append(
            NormalizedExample(
                task_id="boolq",
                dataset_index=idx,
                example_id=example_id,
                passage=passage,
                question=question,
                choices=None,
                gold_label=gold_label,
                subject=None,
            )
        )
    return examples, drops


def _load_arc(task_cfg: Mapping[str, Any]) -> tuple[list[NormalizedExample], list[PreselectDrop]]:
    rows = _load_dataset_rows(task_cfg)
    examples: list[NormalizedExample] = []
    drops: list[PreselectDrop] = []

    for idx, row in enumerate(rows):
        example_id = f"arc_challenge:{idx}"
        question = _extract_arc_question(row.get("question"))
        choices = _extract_arc_choices(row.get("choices"))
        answer_key = row.get("answerKey")
        answer_label = str(answer_key).strip().upper() if answer_key is not None else ""

        if question is None:
            drops.append(
                PreselectDrop(
                    task_id="arc_challenge",
                    dataset_index=idx,
                    example_id=example_id,
                    subject=None,
                    reason="missing_question",
                )
            )
            continue

        if choices is None:
            drops.append(
                PreselectDrop(
                    task_id="arc_challenge",
                    dataset_index=idx,
                    example_id=example_id,
                    subject=None,
                    reason="choices_not_exact_4_abcd",
                )
            )
            continue

        if answer_label not in {"A", "B", "C", "D"}:
            drops.append(
                PreselectDrop(
                    task_id="arc_challenge",
                    dataset_index=idx,
                    example_id=example_id,
                    subject=None,
                    reason="answerkey_not_abcd",
                )
            )
            continue

        examples.append(
            NormalizedExample(
                task_id="arc_challenge",
                dataset_index=idx,
                example_id=example_id,
                passage=None,
                question=question,
                choices=choices,
                gold_label=answer_label,
                subject=None,
            )
        )
    return examples, drops


def _load_mmlu_subset(
    task_cfg: Mapping[str, Any], global_seed: int
) -> tuple[list[NormalizedExample], list[PreselectDrop]]:
    rows = _load_dataset_rows(task_cfg)
    subjects = list(task_cfg["subjects"])
    per_subject_target = int(task_cfg.get("per_subject_target", 64))

    subject_set = set(subjects)
    grouped: dict[str, list[NormalizedExample]] = defaultdict(list)
    drops: list[PreselectDrop] = []

    for idx, row in enumerate(rows):
        subject = _coerce_text(row.get("subject"))
        question = _coerce_text(row.get("question"))
        choices_raw = row.get("choices")
        answer = row.get("answer")

        if subject is None or subject not in subject_set:
            continue

        example_id = f"mmlu_subset:{subject}:{idx}"

        if question is None:
            drops.append(
                PreselectDrop(
                    task_id="mmlu_subset",
                    dataset_index=idx,
                    example_id=example_id,
                    subject=subject,
                    reason="missing_question",
                )
            )
            continue

        choices = _extract_mmlu_choices(choices_raw)
        if choices is None:
            drops.append(
                PreselectDrop(
                    task_id="mmlu_subset",
                    dataset_index=idx,
                    example_id=example_id,
                    subject=subject,
                    reason="choices_not_len4",
                )
            )
            continue

        gold_label = _extract_mmlu_gold(answer)
        if gold_label is None:
            drops.append(
                PreselectDrop(
                    task_id="mmlu_subset",
                    dataset_index=idx,
                    example_id=example_id,
                    subject=subject,
                    reason="invalid_answer",
                )
            )
            continue

        grouped[subject].append(
            NormalizedExample(
                task_id="mmlu_subset",
                dataset_index=idx,
                example_id=example_id,
                passage=None,
                question=question,
                choices=choices,
                gold_label=gold_label,
                subject=subject,
            )
        )

    selected: list[NormalizedExample] = []
    for subject in subjects:
        examples = grouped.get(subject, [])
        shuffled_indices = list(range(len(examples)))
        rng = random.Random(seed_for_subject(subject, global_seed=global_seed))
        rng.shuffle(shuffled_indices)

        keep = set(shuffled_indices[:per_subject_target])
        for local_idx, item in enumerate(examples):
            if local_idx in keep:
                selected.append(item)
            else:
                drops.append(
                    PreselectDrop(
                        task_id="mmlu_subset",
                        dataset_index=item.dataset_index,
                        example_id=item.example_id,
                        subject=subject,
                        reason=f"subject_cap_exceeded_{per_subject_target}",
                    )
                )
    return selected, drops


def _coerce_text(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value)
    return text if text.strip() else None


def _extract_arc_question(raw_question: Any) -> str | None:
    if raw_question is None:
        return None
    if isinstance(raw_question, Mapping):
        return _coerce_text(raw_question.get("stem"))
    return _coerce_text(raw_question)


def _extract_arc_choices(raw_choices: Any) -> list[str] | None:
    labels: list[str] = []
    texts: list[str] = []

    if isinstance(raw_choices, Mapping):
        raw_labels = raw_choices.get("label")
        raw_texts = raw_choices.get("text")
        if isinstance(raw_labels, list) and isinstance(raw_texts, list):
            labels = [str(x).strip().upper() for x in raw_labels]
            texts = [str(x) for x in raw_texts]
    elif isinstance(raw_choices, list):
        for item in raw_choices:
            if not isinstance(item, Mapping):
                return None
            label = str(item.get("label", "")).strip().upper()
            text = str(item.get("text", ""))
            labels.append(label)
            texts.append(text)
    else:
        return None

    if len(labels) != 4 or len(texts) != 4:
        return None

    choice_map: dict[str, str] = {}
    for label, text in zip(labels, texts):
        choice_map[label] = text

    required = ["A", "B", "C", "D"]
    if any(label not in choice_map for label in required):
        return None
    return [choice_map[label] for label in required]


def _extract_mmlu_choices(value: Any) -> list[str] | None:
    if not isinstance(value, list) or len(value) != 4:
        return None
    return [str(v) for v in value]


def _extract_mmlu_gold(answer: Any) -> str | None:
    if isinstance(answer, int) and 0 <= answer <= 3:
        return ["A", "B", "C", "D"][answer]
    if isinstance(answer, str):
        label = answer.strip().upper()
        if label in {"A", "B", "C", "D"}:
            return label
    return None
