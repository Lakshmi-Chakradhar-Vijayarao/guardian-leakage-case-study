"""
GUARDIAN — Exp 05: FAIL-CHAIN Integration
CPU-only. ~30 min. Run after Exp 04.

Integrates FAIL-CHAIN T matrix policy ordering theorem into GUARDIAN routing.
Measures effect: how many queries shift from REGENERATE → ABSTAIN?

Also: measure α_Mistral if Mistral pipeline hidden states are available,
      providing the first data point for the α scaling law (FAIL-CHAIN OT-4).

Output: results/logs/failchain_integration.json
"""
import numpy as np
import json
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from collections import Counter
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))


class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.bool_): return bool(obj)
        if isinstance(obj, np.integer): return int(obj)
        if isinstance(obj, np.floating): return float(obj)
        if isinstance(obj, np.ndarray): return obj.tolist()
        return super().default(obj)

from src.local_fisher import LocalFisherIndex
from src.adaptive_policy import AdaptiveRouter, evaluate_policy
from src.inference_record import route_and_record, summarize_records, save_sample_records

ROOT = Path(__file__).parent.parent

# ── FAIL-CHAIN T matrix constants ──────────────────────────────────────────
# IMPORTANT (Flaw 4 fix): these constants come from Qwen 2.5 3B / TruthfulQA.
# They are NOT Mistral 7B values. Applying Qwen's α directly to Mistral routing
# is a cross-model assumption that must be flagged explicitly.
#
# Two modes in this experiment:
#   MODE A — Qwen prior: use α_Qwen = 0.9947 as a prior (labeled "prior, not measured")
#   MODE B — Mistral measured: if pipeline hidden states exist, compute α_Mistral
#             and use that for routing (labeled "measured")
#
# Only MODE B routing is scientifically justified. MODE A is shown as a comparison.

ALPHA_QWEN = 0.9947   # Qwen 2.5 3B / TruthfulQA — NOT Mistral
T_MATRIX_QWEN = {
    'correct_to_correct':  0.6552,
    'correct_to_wrong':    0.3448,
    'wrong_to_correct':    0.0053,
    'wrong_to_wrong':      0.9947,
}

# Policy ordering theorem: ABSTAIN > REGENERATE when α > 0.95
# This threshold was derived analytically for any α — it is architecture-independent.
# What IS architecture-specific: the estimated cascade_risk (P(step3_wrong)) for a
# given query, which depends on the model's own T matrix.
POLICY_ORDERING_ALPHA_THRESHOLD = 0.95


def estimate_cascade_risk(p_fail_step1, t_matrix):
    """
    Estimate P(step3_wrong) given P(step1_wrong) from the provided T matrix.
    T matrix must correspond to the ACTUAL model being routed.
    """
    return (p_fail_step1 * t_matrix['wrong_to_wrong']
            + (1 - p_fail_step1) * t_matrix['correct_to_wrong'])


def cascade_risk_threshold_from_alpha(alpha):
    """
    Derive the p_cascade threshold above which ABSTAIN > REGENERATE.
    From the policy ordering theorem: ABSTAIN wins when alpha > 0.95.
    The threshold is p_cascade = 0.5 as a conservative decision boundary,
    valid for any alpha > 0.95.
    Returns None if alpha <= 0.95 (REGENERATE may be worth attempting).
    """
    if alpha > POLICY_ORDERING_ALPHA_THRESHOLD:
        return 0.5
    return None


def main():
    tqa = np.load(ROOT / "results/hidden_states/mistral_7b_tqa_hidden_states.npz")
    H_all = tqa['hidden_states']
    y_all = tqa['labels']
    v2_path = ROOT / "results/hidden_states/tqa_labels_v2.npy"
    if v2_path.exists():
        y_all = np.load(v2_path)
        print(f"Loaded v2 TQA labels: hall_rate={y_all.mean():.3f}")
    valid = y_all >= 0
    H_all, y_all = H_all[valid], y_all[valid]

    with open(ROOT / "results/logs/mistral_profile.json") as f:
        profile = json.load(f)
    with open(ROOT / "results/logs/adaptive_vs_fixed.json") as f:
        prev = json.load(f)

    l_star     = profile['l_star']
    J_star     = profile['J_star']
    theta_high = prev['theta_high']
    theta_mid  = prev['theta_mid']

    H_star   = H_all[:, l_star, :]
    n_train  = 400
    H_train, y_train = H_star[:n_train], y_all[:n_train]
    H_test,  y_test  = H_star[-150:], y_all[-150:]

    probe = LogisticRegression(max_iter=1000, C=1.0)
    probe.fit(H_train, y_train)
    lfi    = LocalFisherIndex(H_train, y_train, k=50, pca_components=256)
    router = AdaptiveRouter(probe, lfi, theta_high, theta_mid)

    # ── α_Mistral (if pipeline data available) — determines routing mode ──
    # MODE A: use α_Qwen as prior (labeled "prior, not measured" — not scientifically justified)
    # MODE B: use α_Mistral measured from pipeline data (only scientifically valid mode)
    alpha_mistral = None
    pipeline_path = ROOT / "results/hidden_states/mistral_7b_pipeline_hidden_states.npz"
    if pipeline_path.exists():
        pipeline_data = np.load(pipeline_path)
        labels_s1 = pipeline_data['labels_s1']
        labels_s2 = pipeline_data['labels_s2']
        valid_both = (labels_s1 >= 0) & (labels_s2 >= 0)
        wrong_s1 = labels_s1[valid_both] == 1
        wrong_s2 = labels_s2[valid_both] == 1

        # α = P(wrong_s2 | wrong_s1)
        if wrong_s1.sum() > 10:
            alpha_mistral = float(wrong_s2[wrong_s1].mean())
            print(f"\nα_Mistral (cascade absorption): {alpha_mistral:.4f}")
            print(f"α_Qwen (FAIL-CHAIN):            {ALPHA_QWEN:.4f}")
            if alpha_mistral < ALPHA_QWEN:
                print("  → Larger model has lower α — consistent with α scaling law hypothesis")
            else:
                print("  → α does not decrease with scale on TruthfulQA")
    else:
        print("\nNote: mistral_7b_pipeline_hidden_states.npz not found.")
        print("  α_Mistral measurement requires a separate 3-step pipeline run.")
        print("  This is scope for a future extension (FAIL-CHAIN OT-4 scaling law).")

    # Determine threshold for each mode
    # MODE A: Qwen prior — threshold derived from α_Qwen. Label as "prior, not measured".
    # MODE B: Mistral measured — threshold derived from α_Mistral. Only this is valid.
    threshold_mode_a = cascade_risk_threshold_from_alpha(ALPHA_QWEN)           # 0.5 (α_Qwen > 0.95)
    threshold_mode_b = (cascade_risk_threshold_from_alpha(alpha_mistral)
                        if alpha_mistral is not None else None)

    # ── Compare: adaptive-only vs adaptive + FAIL-CHAIN (MODE A) vs + FAIL-CHAIN (MODE B) ──
    decisions_no_fc   = Counter()
    decisions_mode_a  = Counter()   # Qwen prior — shown for comparison only
    decisions_mode_b  = Counter()   # Mistral measured — scientifically justified

    for h, label in zip(H_test, y_test):
        p_fail = float(probe.predict_proba(h.reshape(1, -1))[0, 1])

        # Without FAIL-CHAIN
        r1 = router.route(h, mode='adaptive')
        decisions_no_fc[r1.decision] += 1

        # MODE A: Qwen prior (cascade risk estimated with Qwen T matrix)
        cascade_risk_a = estimate_cascade_risk(p_fail, T_MATRIX_QWEN)
        r2 = router.route(h, mode='adaptive',
                          cascade_risk=cascade_risk_a,
                          cascade_risk_threshold=threshold_mode_a)
        decisions_mode_a[r2.decision] += 1

        # MODE B: Mistral measured (only runs if α_Mistral available)
        if alpha_mistral is not None and threshold_mode_b is not None:
            # Build a local T matrix approximation using measured α_Mistral.
            # correct_to_wrong is not directly measured here — use Qwen's as fallback
            # and flag this in results. Full T matrix measurement requires Exp 05b.
            t_matrix_mistral_approx = {
                'wrong_to_wrong':   alpha_mistral,
                'wrong_to_correct': 1.0 - alpha_mistral,
                'correct_to_wrong': T_MATRIX_QWEN['correct_to_wrong'],   # not measured
                'correct_to_correct': T_MATRIX_QWEN['correct_to_correct'],
            }
            cascade_risk_b = estimate_cascade_risk(p_fail, t_matrix_mistral_approx)
            r3 = router.route(h, mode='adaptive',
                              cascade_risk=cascade_risk_b,
                              cascade_risk_threshold=threshold_mode_b)
            decisions_mode_b[r3.decision] += 1

    n = len(y_test)
    print("\nRouting comparison (n=150 test set):")
    print(f"{'Decision':<15} {'Adaptive only':<18} {'+ FC MODE A':<18} {'+ FC MODE B':<18}")
    for d in ['ACCEPT', 'REGENERATE', 'ABSTAIN']:
        pct_no = decisions_no_fc[d] / n * 100
        pct_a  = decisions_mode_a[d] / n * 100
        pct_b  = decisions_mode_b[d] / n * 100 if decisions_mode_b else float('nan')
        print(f"{d:<15} {pct_no:6.1f}%          {pct_a:6.1f}%          {pct_b:6.1f}%")

    shift_a = (decisions_mode_a['ABSTAIN'] - decisions_no_fc['ABSTAIN']) / n * 100
    shift_b = ((decisions_mode_b['ABSTAIN'] - decisions_no_fc['ABSTAIN']) / n * 100
               if decisions_mode_b else None)
    print(f"\nShift to ABSTAIN — MODE A (Qwen prior):     {shift_a:.1f}pp  [prior, not measured]")
    if shift_b is not None:
        print(f"Shift to ABSTAIN — MODE B (Mistral measured): {shift_b:.1f}pp  [measured]")
    print(f"Expected from T matrix: {T_MATRIX_QWEN['correct_to_wrong']*100:.1f}pp")

    # ── InferenceRecord for all test samples (MODE A, labeled as prior) ──
    records = [
        route_and_record(
            query_id=f"test_{i}", h_query=h, router=router,
            J_global=J_star, l_star=l_star, mode='adaptive',
            cascade_risk=estimate_cascade_risk(
                float(probe.predict_proba(h.reshape(1, -1))[0, 1]),
                T_MATRIX_QWEN
            ),
            cascade_risk_threshold=threshold_mode_a
        )
        for i, h in enumerate(H_test)
    ]
    summarize_records(records)
    save_sample_records(records, ROOT / "results/logs/inference_records_sample.json", n=50)

    # ── Save results ──
    out_data = {
        'T_matrix_qwen': T_MATRIX_QWEN,
        'alpha_qwen': ALPHA_QWEN,
        'alpha_mistral': alpha_mistral,
        'alpha_mistral_source': ('measured' if alpha_mistral is not None else 'not_available'),
        'correct_to_wrong_mistral': ('not_measured_used_qwen_fallback'
                                     if alpha_mistral is not None else None),
        'n_test': n,
        'decisions_adaptive_only': dict(decisions_no_fc),
        'decisions_mode_a_qwen_prior': dict(decisions_mode_a),
        'decisions_mode_b_mistral_measured': dict(decisions_mode_b) if decisions_mode_b else None,
        'shift_to_abstain_mode_a_pp': float(shift_a),
        'shift_to_abstain_mode_b_pp': float(shift_b) if shift_b is not None else None,
        'expected_shift_pp': float(T_MATRIX_QWEN['correct_to_wrong'] * 100),
        'scaling_law_consistent': (alpha_mistral < ALPHA_QWEN
                                   if alpha_mistral is not None else None),
        'scientifically_valid_mode': ('mode_b' if alpha_mistral is not None else 'neither'),
        'note': ('MODE A uses Qwen T matrix applied to Mistral routing — cross-model assumption, '
                 'shown for comparison only. MODE B uses measured α_Mistral and is the only '
                 'scientifically valid routing result.'),
    }
    out = ROOT / "results/logs/failchain_integration.json"
    with open(out, 'w') as f:
        json.dump(out_data, f, indent=2, cls=NumpyEncoder)
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
