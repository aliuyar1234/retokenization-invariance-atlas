# Related Work (short pointers)

This is intentionally brief and non-exhaustive. It exists to help structure the related-work section without drifting away from RIA.

## Tokenization artifacts / preprocessing
**Keywords to search:** tokenization artifacts, BPE quirks, Unicode normalization, text normalization, NLP preprocessing pipelines, evaluation reproducibility.

## Adversarial / obfuscation text perturbations (contrast)
**Keywords to search:** Unicode adversarial examples, homoglyph attacks, text obfuscation, invisible characters, zero-width space attacks.

**How RIA differs:** RIA restricts to **semantics-preserving, everyday formatting variance** and treats it as an **evaluation reliability confound**, not an evasion/attack setting.

## Prompt formatting sensitivity (contrast)
**Keywords to search:** prompt template sensitivity, instruction formatting effects, evaluation harness effects.

**How RIA differs:** RIA introduces typed perturbation operators, hard gates (no truncation + semantics), and mitigation (canonicalization) with no-harm rules.

## Robustness reporting / metrics
**Keywords to search:** robustness evaluation protocols, uncertainty reporting, bootstrap confidence intervals, paired evaluation designs.

**How RIA differs:** RIS/Recoverability are harness-native metrics designed to be attached to MCQ-style evaluations.

## Practical citation guidance
- Prefer primary sources describing evaluation methodology and standard benchmark datasets.
- Avoid overstating novelty; place RIA as a reliability/harness contribution.
