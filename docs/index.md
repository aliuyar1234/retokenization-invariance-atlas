# RIA (Retokenization Invariance Atlas) — Docs Index

This `docs/` folder is the **system of record** for RIA spec v1.1, design decisions, execution plans, and quality gates.

## Read order
1) **Spec v1.1 (SSOT):** `design/spec_v1_1.md`
2) **Acceptance gates (pass/fail):** `design/gates.md`
3) **Figure contracts (Fig 1–6 + optional Fig 7):** `design/figures.md`
4) **Implementation pseudocode (no-code, formulas & edge cases):** `design/pseudocode.md`
5) **End-to-end execution plan (phased):** `exec-plans/active/000_end_to_end.md`
6) **Traceability matrix (every requirement mapped):** `quality/TRACEABILITY.md`

## Design
- Consolidated spec: `design/spec_v1_1.md`
- Figures: `design/figures.md`
- Gates: `design/gates.md`

## Decisions (ADRs)
- Deterministic choices & rationale: `decisions/`

## Execution plans
- Active plan: `exec-plans/active/000_end_to_end.md`
- Session handoff (2026-02-17): `exec-plans/active/001_session_handoff_2026-02-17.md`
- Session handoff (2026-02-18, Path A locked): `exec-plans/active/003_session_handoff_2026-02-18_path_A.md`
- Session handoff (2026-02-18, paper complete): `exec-plans/active/005_session_handoff_2026-02-18_paper_complete.md`
- GPT Pro reply inbox (paste next response): `exec-plans/active/002_gpt_pro_reply_inbox.md`

## Quality
- Requirements → implementation mapping: `quality/TRACEABILITY.md`

## References
- Related work pointers (short, non-exhaustive): `references/related_work.md`

## Codex integration (outside docs/)
- Codex runbook and phase prompts live under `codex/`.
