"""
GUARDIAN — Exp 00: Pre-Registration Verification
Derives and prints the pre-registered predictions from prior project results.
Run this BEFORE Exp 01. The output should match PREDICTION.md exactly.

This is CPU-only. Requires no Mistral data.
"""
import numpy as np
from scipy.stats import norm as scipy_norm

# ─── Prior project constants ────────────────────────────────────────────────
# GEOM-PROOF scale curve: AUROC = sigma(8.62 * log10(params) - 69.10)
SCALE_CURVE_A = 8.62
SCALE_CURVE_B = -69.10

# HaRP: Qwen 2.5 3B depth finding
HARP_OPTIMAL_DEPTH_PCT = 88.9    # L32/36 = 88.9%

# GEOM-PROOF: depth universality refuted
# GPT-2 probe peak = 33%, Qwen probe peak = 100%
# → cannot assume 89% transfers to Mistral

# FAIL-CHAIN: cascade absorption
FAIL_CHAIN_ALPHA = 0.9947
FAIL_CHAIN_AMPLIFICATION = 0.3448

# GEOM-PROOF: conformal target
CONFORMAL_ALPHA_STAR = 0.07

# ─── Mistral 7B architecture ────────────────────────────────────────────────
MISTRAL_PARAMS = 7.24e9
MISTRAL_LAYERS = 32

# ─── P1 derivation ──────────────────────────────────────────────────────────
# GEOM-PROOF Fisher J peak: 69-79% depth for both GPT-2 and Qwen
# HaRP probe peak: 89% for Qwen
# Mistral uses GQA (8 KV heads) + sliding window — more similar to Qwen than GPT-2
# Conservative prediction: 70-90% depth (layers 22-29 out of 32)

P1_LAYER_MIN = 22
P1_LAYER_MAX = 29
P1_DEPTH_MIN = (P1_LAYER_MIN + 1) / MISTRAL_LAYERS * 100
P1_DEPTH_MAX = (P1_LAYER_MAX + 1) / MISTRAL_LAYERS * 100

# ─── P2 derivation ──────────────────────────────────────────────────────────
import math
log_params = math.log10(MISTRAL_PARAMS)
auroc_predicted_scale = 1 / (1 + math.exp(-(SCALE_CURVE_A * log_params + SCALE_CURVE_B)))
# Scale curve saturates at 7B — uninformative point estimate
# Conservative floor: HaRP OOD AUROC was 0.775; in-domain for larger model should exceed this

P2_AUROC_MIN = 0.75
P2_AUROC_REFUTATION = 0.65

# ─── P3 derivation ──────────────────────────────────────────────────────────
# HaRP OOD gap: 0.997 (in) → 0.775 (OOD) = 0.225 gap
# FAIL-CHAIN F-ratio = 0.007 proves global geometry fails OOD
# Local KNN J hypothesis: OOD queries cluster in LOW zone → tighter thresholds → lower false-accept

P3_MIN_REDUCTION_PP = 5.0   # percentage points reduction in OOD false-accept

# ─── Print pre-registration summary ─────────────────────────────────────────
print("=" * 60)
print("GUARDIAN — Pre-Registration Derivation")
print("=" * 60)
print()
print(f"Model: Mistral-7B-Instruct-v0.2 ({MISTRAL_PARAMS/1e9:.2f}B params, {MISTRAL_LAYERS} layers)")
print()
print("P1 — Optimal Layer Depth")
print(f"  Prediction: Fisher peak at {P1_DEPTH_MIN:.0f}–{P1_DEPTH_MAX:.0f}% depth")
print(f"              i.e., layers L{P1_LAYER_MIN}–L{P1_LAYER_MAX} out of {MISTRAL_LAYERS}")
print(f"  Refutation: peak outside L18–L30 (<56% or >94% depth)")
print()
print("P2 — Probe AUROC")
print(f"  Scale curve prediction (Φ formula): {auroc_predicted_scale:.4f}")
print(f"  NOTE: saturated — uninformative at 7B. Floor set conservatively.")
print(f"  Prediction: AUROC ≥ {P2_AUROC_MIN}")
print(f"  Refutation: AUROC < {P2_AUROC_REFUTATION}")
print()
print("P3 — Adaptive Threshold Advantage")
print(f"  Prediction: OOD false-accept reduction ≥ {P3_MIN_REDUCTION_PP}pp")
print(f"  Refutation: reduction < 2pp")
print()
print("FAIL-CHAIN Constraint (non-negotiable, not a prediction):")
print(f"  α = {FAIL_CHAIN_ALPHA} → ABSTAIN ≻ REGENERATE for cascade-risk queries")
print(f"  Amplification rate = {FAIL_CHAIN_AMPLIFICATION:.1%}")
print(f"  Expected recovery steps from wrong state: {1/(1-FAIL_CHAIN_ALPHA):.0f}")
print()
print("Conformal Coverage Target:")
print(f"  α* = {CONFORMAL_ALPHA_STAR} (GEOM-PROOF Exp 10)")
print()
print("These predictions are LOCKED. Commit PREDICTION.md before running Exp 01.")
print("=" * 60)
