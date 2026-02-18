"""Deterministic option scoring utilities (single-step + teacher-forced)."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence


@dataclass(frozen=True)
class ScoreResult:
    """Deterministic option scoring result."""

    labels: list[str]
    option_scores: list[float]
    option_score_map: dict[str, float]
    pred_label: str
    margin: float
    top1_score: float
    top2_score: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "option_scores": self.option_scores,
            "pred_label": self.pred_label,
            "margin": self.margin,
            "top1_score": self.top1_score,
            "top2_score": self.top2_score,
        }


def score_options(
    model: object,
    tokenizer: object,
    prompt_text: str,
    option_token_ids: Mapping[str, Sequence[int]],
    labels: Sequence[str] | None = None,
    tie_break_eps: float = 1e-6,
) -> ScoreResult:
    """Score options for one prompt with deterministic tie-break behavior."""
    selected_labels = list(labels) if labels is not None else sorted(option_token_ids.keys())
    prompt_ids = _tokenize_prompt_ids(tokenizer, prompt_text)
    return score_options_from_prompt_ids(
        model=model,
        prompt_ids=prompt_ids,
        option_token_ids=option_token_ids,
        labels=selected_labels,
        tie_break_eps=tie_break_eps,
    )


def score_options_from_prompt_ids(
    model: object,
    prompt_ids: Sequence[int],
    option_token_ids: Mapping[str, Sequence[int]],
    labels: Sequence[str] | None = None,
    tie_break_eps: float = 1e-6,
) -> ScoreResult:
    """Score options from pre-tokenized prompt IDs."""
    selected_labels = list(labels) if labels is not None else sorted(option_token_ids.keys())
    lengths = [len(option_token_ids[label]) for label in selected_labels]
    if not lengths or min(lengths) <= 0:
        raise ValueError("Option token IDs must be non-empty for every label")

    scores = _score_options_torch_fast(
        model=model,
        prompt_ids=[int(v) for v in prompt_ids],
        option_token_ids=option_token_ids,
        labels=selected_labels,
    )
    if scores is None:
        if len(set(lengths)) == 1 and lengths[0] == 1:
            logits_2d = _forward_logits(model=model, input_ids=[int(v) for v in prompt_ids])
            last_logits = logits_2d[len(prompt_ids) - 1]
            logp = _log_softmax(last_logits)
            scores = {
                label: float(logp[int(option_token_ids[label][0])]) for label in selected_labels
            }
        else:
            scores = {}
            prompt = [int(v) for v in prompt_ids]
            for label in selected_labels:
                option_ids = [int(v) for v in option_token_ids[label]]
                full_ids = prompt + option_ids
                logits_2d = _forward_logits(model=model, input_ids=full_ids)
                scores[label] = _teacher_forced_mean_logprob(
                    logits_2d=logits_2d,
                    prompt_len=len(prompt),
                    option_ids=option_ids,
                )

    pred_label, top1, top2, margin = choose_prediction(scores, tie_break_eps=tie_break_eps)
    ordered_scores = [float(scores[label]) for label in selected_labels]
    return ScoreResult(
        labels=selected_labels,
        option_scores=ordered_scores,
        option_score_map={label: float(scores[label]) for label in selected_labels},
        pred_label=pred_label,
        margin=float(margin),
        top1_score=float(top1),
        top2_score=float(top2),
    )


def choose_prediction(
    scores: Mapping[str, float],
    tie_break_eps: float = 1e-6,
) -> tuple[str, float, float, float]:
    """Select prediction and margin with deterministic tie-break."""
    if len(scores) < 2:
        raise ValueError("At least two option scores are required")

    items = [(label, float(score)) for label, score in scores.items()]
    items_sorted = sorted(items, key=lambda x: x[1], reverse=True)
    top1 = items_sorted[0][1]
    top2 = items_sorted[1][1]

    if (top1 - top2) < tie_break_eps:
        max_score = top1
        tied = sorted([label for label, score in items if abs(score - max_score) < tie_break_eps])
        pred_label = tied[0]
    else:
        pred_label = items_sorted[0][0]
    return pred_label, top1, top2, top1 - top2


def select_replay_subset(rows: Sequence[Mapping[str, Any]], size: int = 100) -> list[Mapping[str, Any]]:
    """Deterministic replay subset selector (groundwork for G12)."""
    def _key(row: Mapping[str, Any]) -> tuple[Any, ...]:
        return (
            row.get("task_id"),
            row.get("example_id"),
            row.get("model_id"),
            row.get("template_id"),
            row.get("operator_name"),
            row.get("canon_policy"),
            int(row.get("placement_seed_offset", 0)),
        )

    ordered = sorted(rows, key=_key)
    return ordered[: max(0, size)]


def _tokenize_prompt_ids(tokenizer: object, prompt_text: str) -> list[int]:
    encoded = tokenizer(
        prompt_text,
        add_special_tokens=True,
        return_attention_mask=False,
        return_token_type_ids=False,
    )
    ids = encoded.get("input_ids")
    if not isinstance(ids, list):
        raise ValueError("Tokenizer did not return list input_ids")
    return [int(v) for v in ids]


def _teacher_forced_mean_logprob(
    logits_2d: Sequence[Sequence[float]],
    prompt_len: int,
    option_ids: Sequence[int],
) -> float:
    total = 0.0
    for t, token_id in enumerate(option_ids):
        pos = prompt_len + t - 1
        if pos < 0 or pos >= len(logits_2d):
            raise ValueError(f"Invalid logits position {pos} for prompt_len={prompt_len}")
        logp = _log_softmax(logits_2d[pos])
        total += float(logp[int(token_id)])
    return total / len(option_ids)


def _forward_logits(model: object, input_ids: Sequence[int]) -> list[list[float]]:
    """Forward model and return logits as [seq_len, vocab_size]."""
    output: Any = _call_model_logits(model=model, input_ids=[int(v) for v in input_ids])

    if isinstance(output, Mapping):
        logits = output.get("logits")
    else:
        logits = getattr(output, "logits", output)

    logits_list = _to_python_list(logits)
    if not logits_list:
        raise ValueError("Model logits are empty")

    # Accept [batch, seq, vocab] and reduce to first batch.
    if isinstance(logits_list[0], list) and logits_list and logits_list[0]:
        if isinstance(logits_list[0][0], list):
            return [[float(v) for v in row] for row in logits_list[0]]
        return [[float(v) for v in row] for row in logits_list]
    raise ValueError("Unexpected logits shape")


def _call_model_logits(model: object, input_ids: list[int]) -> Any:
    """Call model forward with broad compatibility for test doubles and HF models."""
    if _looks_like_torch_model(model):
        torch_output = _torch_model_forward(model=model, input_ids=input_ids)
        if torch_output is not None:
            return torch_output

    attempts: list[Any] = []
    try:
        return model(input_ids=[input_ids])
    except Exception as exc:  # pragma: no cover - depends on model API
        attempts.append(exc)

    try:
        return model(input_ids=input_ids)
    except Exception as exc:  # pragma: no cover - depends on model API
        attempts.append(exc)

    try:
        return model(input_ids)
    except Exception as exc:  # pragma: no cover - depends on model API
        attempts.append(exc)

    try:  # pragma: no cover - torch path only exercised when torch/hf model is available
        torch_output = _torch_model_forward(model=model, input_ids=input_ids)
        if torch_output is not None:
            return torch_output
    except Exception as exc:  # pragma: no cover - depends on torch/hf availability
        attempts.append(exc)

    details = "; ".join(type(exc).__name__ for exc in attempts[-3:])
    raise ValueError(f"Unable to call model for logits. Last errors: {details}")


def _resolve_model_device(model: object, torch_module: Any) -> object:
    """Resolve the device to place tensor inputs for torch-backed models."""
    device_attr = getattr(model, "device", None)
    if device_attr is not None:
        return device_attr

    hf_map = getattr(model, "hf_device_map", None)
    if isinstance(hf_map, Mapping) and hf_map:
        first = next(iter(hf_map.values()))
        if isinstance(first, str):
            if first.startswith("cuda") or first == "cpu":
                return torch_module.device(first)
        if isinstance(first, int):
            return torch_module.device(f"cuda:{first}")

    return torch_module.device("cpu")


def _score_options_torch_fast(
    *,
    model: object,
    prompt_ids: list[int],
    option_token_ids: Mapping[str, Sequence[int]],
    labels: list[str],
) -> dict[str, float] | None:
    """Fast path for torch-backed HF models: keep logits on device and gather only needed tokens."""
    if not _looks_like_torch_model(model):
        return None
    try:  # pragma: no cover - depends on torch/hf runtime
        import torch
    except Exception:
        return None

    lengths = [len(option_token_ids[label]) for label in labels]
    single_step = len(set(lengths)) == 1 and lengths[0] == 1

    try:  # pragma: no cover - depends on torch/hf runtime
        if single_step:
            logits_2d = _forward_logits_torch(model=model, input_ids=prompt_ids, torch_module=torch)
            if logits_2d is None:
                return None
            last_logits = logits_2d[len(prompt_ids) - 1]
            logp = torch.log_softmax(last_logits, dim=-1)
            return {
                label: float(logp[int(option_token_ids[label][0])].item()) for label in labels
            }

        scores: dict[str, float] = {}
        prompt_len = len(prompt_ids)
        for label in labels:
            option_ids = [int(v) for v in option_token_ids[label]]
            full_ids = prompt_ids + option_ids
            logits_2d = _forward_logits_torch(model=model, input_ids=full_ids, torch_module=torch)
            if logits_2d is None:
                return None

            positions = [prompt_len + t - 1 for t in range(len(option_ids))]
            pos_tensor = torch.tensor(positions, dtype=torch.long, device=logits_2d.device)
            tok_tensor = torch.tensor(option_ids, dtype=torch.long, device=logits_2d.device)
            selected_logits = logits_2d.index_select(0, pos_tensor)
            selected_logp = torch.log_softmax(selected_logits, dim=-1)
            token_logp = selected_logp.gather(1, tok_tensor.unsqueeze(1)).squeeze(1)
            scores[label] = float(token_logp.mean().item())
        return scores
    except Exception:
        return None


def _forward_logits_torch(
    *,
    model: object,
    input_ids: Sequence[int],
    torch_module: Any,
) -> Any | None:
    output = _torch_model_forward(model=model, input_ids=[int(v) for v in input_ids], torch_module=torch_module)
    if output is None:
        return None

    if isinstance(output, Mapping):
        logits = output.get("logits")
    else:
        logits = getattr(output, "logits", output)

    if logits is None:
        return None
    if hasattr(logits, "ndim"):
        if int(logits.ndim) == 3:
            return logits[0]
        if int(logits.ndim) == 2:
            return logits
    return None


def _torch_model_forward(
    *,
    model: object,
    input_ids: list[int],
    torch_module: Any | None = None,
) -> Any | None:
    """Forward helper for torch-backed models."""
    try:  # pragma: no cover - depends on torch/hf runtime
        torch = torch_module
        if torch is None:
            import torch as _torch

            torch = _torch
        with torch.no_grad():
            device = _resolve_model_device(model, torch)
            tensor_ids = torch.tensor([input_ids], dtype=torch.long, device=device)
            attention_mask = torch.ones_like(tensor_ids, dtype=torch.long, device=device)
            return model(input_ids=tensor_ids, attention_mask=attention_mask)
    except Exception:
        return None


def _looks_like_torch_model(model: object) -> bool:
    module_name = str(getattr(type(model), "__module__", ""))
    if "transformers" in module_name or module_name.startswith("torch"):
        return True
    return any(
        hasattr(model, attr)
        for attr in ("parameters", "hf_device_map", "device", "config")
    )


def _to_python_list(values: Any) -> list[Any]:
    if isinstance(values, list):
        return values
    if hasattr(values, "detach"):
        return values.detach().cpu().tolist()  # torch-like tensors
    if hasattr(values, "tolist"):
        return values.tolist()  # numpy arrays and similar
    raise ValueError("Unsupported logits container")


def _log_softmax(logits: Sequence[float]) -> list[float]:
    if not logits:
        raise ValueError("Cannot compute log_softmax of empty logits")
    max_logit = max(float(v) for v in logits)
    exps = [math.exp(float(v) - max_logit) for v in logits]
    denom = sum(exps)
    log_denom = math.log(denom)
    return [float(v) - max_logit - log_denom for v in logits]
