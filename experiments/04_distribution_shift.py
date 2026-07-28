"""
GUARDIAN — Exp 04: Distribution Shift Evaluation (P3 Check)
CPU-only. ~30 min. Run after Exp 03.

Tests adaptive vs fixed routing on HaluEval (OOD).
Checks P3: adaptive reduces OOD false-accept by >= 5pp.

Output: results/logs/distribution_shift.json
        results/plots/adaptive_vs_fixed_ood.png
"""
import numpy as np
import json
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from scipy.stats import norm as scipy_norm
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
from src.evaluation import three_condition_summary, print_three_condition_table

ROOT = Path(__file__).parent.parent

def main():
    # ── Load TQA data ──
    tqa = np.load(ROOT / "results/hidden_states/mistral_7b_tqa_hidden_states.npz")
    H_tqa = tqa['hidden_states']
    y_tqa = tqa['labels']
    v2_tqa = ROOT / "results/hidden_states/tqa_labels_v2.npy"
    if v2_tqa.exists():
        y_tqa = np.load(v2_tqa)
        print(f"Loaded v2 TQA labels: hall_rate={y_tqa.mean():.3f}")
    valid_tqa = y_tqa >= 0
    H_tqa, y_tqa = H_tqa[valid_tqa], y_tqa[valid_tqa]

    # ── Load HaluEval OOD data ──
    halu = np.load(ROOT / "results/hidden_states/mistral_7b_halu_hidden_states.npz")
    H_halu = halu['hidden_states']
    y_halu = halu['labels']
    v2_halu = ROOT / "results/hidden_states/halu_labels_v2.npy"
    if v2_halu.exists():
        y_halu = np.load(v2_halu)
        print(f"Loaded v2 HaluEval labels: hall_rate={y_halu.mean():.3f}")
    valid_halu = y_halu >= 0
    H_halu, y_halu = H_halu[valid_halu], y_halu[valid_halu]

    with open(ROOT / "results/logs/mistral_profile.json") as f:
        profile = json.load(f)
    with open(ROOT / "results/logs/adaptive_vs_fixed.json") as f:
        prev = json.load(f)

    l_star     = profile['l_star']
    J_star     = profile['J_star']
    theta_high = prev['theta_high']
    theta_mid  = prev['theta_mid']

    H_tqa_star  = H_tqa[:,  l_star, :]
    H_halu_star = H_halu[:, l_star, :]

    # ── Rebuild router (stateless, just re-instantiate) ──
    n_train = 400
    H_train, y_train = H_tqa_star[:n_train], y_tqa[:n_train]
    probe = LogisticRegression(max_iter=1000, C=1.0)
    probe.fit(H_train, y_train)

    lfi    = LocalFisherIndex(H_train, y_train, k=50, pca_components=256)
    router = AdaptiveRouter(probe, lfi, theta_high, theta_mid)

    # ── Three-condition evaluation ──
    H_test_tqa = H_tqa_star[-150:]
    y_test_tqa = y_tqa[-150:]
    H_ood = H_halu_star[:150]
    y_ood = y_halu[:150]

    conditions = {
        'in_distribution (TQA test)': H_test_tqa,
        'ood (HaluEval)':             H_ood,
    }
    y_by_cond = {
        'in_distribution (TQA test)': y_test_tqa,
        'ood (HaluEval)':             y_ood,
    }

    print("Three-condition evaluation:")
    results = three_condition_summary(router, conditions, y_by_cond)
    print_three_condition_table(results)

    # ── P3 check ──
    ood_fixed    = results['ood (HaluEval)']['fixed']['false_accept_rate']
    ood_adaptive = results['ood (HaluEval)']['adaptive']['false_accept_rate']
    delta_fa     = ood_fixed - ood_adaptive
    P3_pass      = delta_fa >= 0.05

    print(f"\nPrediction P3 check:")
    print(f"  OOD fixed false_accept:    {ood_fixed:.3f}")
    print(f"  OOD adaptive false_accept: {ood_adaptive:.3f}")
    print(f"  Reduction:                 {delta_fa:.3f} ({delta_fa*100:.1f}pp)")
    print(f"  P3: {'CONFIRMED' if P3_pass else 'REFUTED'}")

    # Flaw 12 fix: statistical significance test for P3
    # Two-proportion z-test: H0: fixed false-accept rate == adaptive false-accept rate
    # n_ood = 150 samples. delta_fa * 150 ≈ 7-8 queries — borderline.
    # Report z-score, p-value, and bootstrap p-value for robustness.
    n_ood_eval = len(y_ood)
    n_fixed_fa   = int(round(ood_fixed    * n_ood_eval))
    n_adapt_fa   = int(round(ood_adaptive * n_ood_eval))
    p_pool = (n_fixed_fa + n_adapt_fa) / (2 * n_ood_eval)
    se_pool = np.sqrt(p_pool * (1 - p_pool) * (2 / n_ood_eval)) + 1e-9
    z_stat = (ood_fixed - ood_adaptive) / se_pool
    from scipy.stats import norm as _norm
    p_value_z = float(1 - _norm.cdf(z_stat))   # one-sided: adaptive < fixed

    # Bootstrap permutation p-value (more reliable at small n)
    rng = np.random.default_rng(42)
    # Collect actual ACCEPT/hallucination decisions per method for bootstrap
    fixed_decisions, adapt_decisions = [], []
    for h, label in zip(H_ood, y_ood):
        r_fixed = router.route(h, mode='fixed')
        r_adapt = router.route(h, mode='adaptive')
        if r_fixed.decision == 'ACCEPT':
            fixed_decisions.append(int(label))
        if r_adapt.decision == 'ACCEPT':
            adapt_decisions.append(int(label))

    fixed_arr = np.array(fixed_decisions) if fixed_decisions else np.array([0])
    adapt_arr = np.array(adapt_decisions) if adapt_decisions else np.array([0])
    obs_delta = fixed_arr.mean() - adapt_arr.mean()
    combined  = np.concatenate([fixed_arr, adapt_arr])
    n_f, n_a  = len(fixed_arr), len(adapt_arr)
    boot_deltas = []
    for _ in range(5000):
        rng.shuffle(combined)
        boot_deltas.append(combined[:n_f].mean() - combined[n_f:].mean())
    p_value_boot = float(np.mean(np.array(boot_deltas) >= obs_delta))

    print(f"  Two-proportion z-test: z={z_stat:.2f}, p={p_value_z:.4f} (one-sided)")
    print(f"  Bootstrap permutation p-value: {p_value_boot:.4f} (5000 permutations)")
    if p_value_z < 0.05 or p_value_boot < 0.05:
        print("  Statistically significant (p < 0.05) — P3 result is not noise.")
    else:
        print("  NOT statistically significant (p >= 0.05) — P3 delta may be noise given n=150.")

    # ── Plot: false_accept comparison ──
    conds    = ['In-Dist\n(TQA)', 'OOD\n(HaluEval)']
    fixed_fa = [results['in_distribution (TQA test)']['fixed']['false_accept_rate'],
                results['ood (HaluEval)']['fixed']['false_accept_rate']]
    adapt_fa = [results['in_distribution (TQA test)']['adaptive']['false_accept_rate'],
                results['ood (HaluEval)']['adaptive']['false_accept_rate']]

    x = np.arange(len(conds))
    w = 0.35
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - w/2, [v*100 for v in fixed_fa],    w, label='Fixed',    color='#e74c3c', alpha=0.8)
    ax.bar(x + w/2, [v*100 for v in adapt_fa],    w, label='Adaptive', color='#2ecc71', alpha=0.8)
    ax.axhline(7.0, ls='--', color='gray', label='α* = 7% target')
    ax.set_ylabel('False-Accept Rate (%)')
    ax.set_title('GUARDIAN — Adaptive vs Fixed: False-Accept Rate')
    ax.set_xticks(x)
    ax.set_xticklabels(conds, fontsize=11)
    ax.legend()
    ax.grid(axis='y', alpha=0.3)

    # Annotate delta
    for i, (f, a) in enumerate(zip(fixed_fa, adapt_fa)):
        ax.annotate(f'Δ={abs(f-a)*100:.1f}pp', xy=(i, max(f, a)*100 + 0.5),
                    ha='center', fontsize=9, color='#2c3e50')

    plt.tight_layout()
    plt.savefig(ROOT / "results/plots/adaptive_vs_fixed_ood.png", dpi=150, bbox_inches='tight')
    plt.close()

    # ── Save results ──
    out_data = {
        'P3_confirmed': P3_pass,
        'ood_fixed_false_accept':    float(ood_fixed),
        'ood_adaptive_false_accept': float(ood_adaptive),
        'delta_false_accept_pp':     float(delta_fa * 100),
        'three_condition_results':   results,
        # Flaw 12 fix: significance test results
        'P3_significance': {
            'n_ood_eval': n_ood_eval,
            'z_statistic': float(z_stat),
            'p_value_z_onesided': float(p_value_z),
            'p_value_bootstrap': float(p_value_boot),
            'n_bootstrap_permutations': 5000,
            'significant_at_0_05': bool(p_value_z < 0.05 or p_value_boot < 0.05),
            'note': ('P3 is tested with a two-proportion z-test and bootstrap permutation. '
                     'n=150 OOD samples — a 5pp delta is ~7-8 queries. '
                     'Report both p-values in the paper.'),
        },
        # Flaw 6: conformal guarantee is in-distribution only
        'conformal_coverage_note': (
            'P3 is an empirical pre-registered prediction, NOT a conformal coverage claim. '
            'The α*=0.07 conformal guarantee applies only to TruthfulQA (calibration distribution). '
            'HaluEval results are empirical observations under distribution shift — '
            'no formal coverage bound applies without covariate-shift conformal correction '
            '(Tibshirani et al. 2019).'
        ),
    }
    out = ROOT / "results/logs/distribution_shift.json"
    with open(out, 'w') as f:
        json.dump(out_data, f, indent=2, cls=NumpyEncoder)
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
