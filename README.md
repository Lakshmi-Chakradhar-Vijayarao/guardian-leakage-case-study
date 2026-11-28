> **Note (October 2026).** "Not All Leaks Are Equal" was an earlier title of the paper now published as *Data Reuse, Not Selection: A Code-Verified Audit of Optimism in Hidden-State Hallucination-Detection Pipelines*. This case study comes from an earlier version of that paper. Current artifact: [`selection-leakage-calibration-audit`](https://github.com/Lakshmi-Chakradhar-Vijayarao/selection-leakage-calibration-audit).

> The repository also contains the rest of the original experiment scripts and logs; only the files listed under "What to look at" bear on the leakage claim, and `RESULTS.md` opens with a note on which of its results are superseded.

---

# GUARDIAN — Leakage Case Study 2 (companion material for "Not All Leaks Are Equal")

This repository ships the specific code and result logs needed to independently
verify Case Study 2 (CV-based layer-selection optimism) from "Not All Leaks
Are Equal: A Taxonomy and Audit of Label-Information Leakage in Hidden-State
Hallucination Detection." GUARDIAN itself is a separate, Mistral-7B-based
reliability-governance project; this repo contains only the subset of it
relevant to that one leakage finding, not the full project.

## What to look at to verify the claim

The paper's claim: GUARDIAN selects its detection layer (L11 of 32) by
argmax of 5-fold cross-validated AUROC across all layers, then reports that
same CV number as model performance. CV-selection AUROC at L11: 0.804. True
held-out AUROC at L11: 0.616 — an 18.8-point gap. Argmax over all-data AUROC
instead picks a different layer, L19.

- `experiments/02_layer_sweep.py` — the layer-selection sweep implementing
  the argmax-over-CV-AUROC procedure.
- `experiments/00_preregister.py` — the project's own pre-registration,
  useful context for how L* was originally intended to be selected.
- `results/logs/guardian_results.json` and related logs (`mistral_profile.json`,
  `tqa_log.json`, `halu_log.json`) — contain the per-layer AUROC values
  (CV-selection and held-out) underlying the 0.804/0.616 comparison.
- `RESULTS.md` — the original project's own results writeup, including the
  explicit disclosure of both the 18.8-point CV-vs-held-out gap and the
  L11-vs-L19 layer-selection-criterion dependence.

## What's excluded, and why

Raw hidden-state caches (`results/hidden_states/*.npz`, files up to ~100MB
each across multiple checkpoints) are excluded — these are intermediate
GPU-extraction outputs, not needed to verify the leakage claim itself.
Unrelated parts of the full GUARDIAN project (demo app, latency profiling,
distribution-shift experiments outside the leakage-audit paper's scope) are
also not included — only the files relevant to Case Study 2.
