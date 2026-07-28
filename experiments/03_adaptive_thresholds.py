"""
GUARDIAN — Exp 03: Adaptive Threshold System
CPU-only. ~1 hour. Run after Exp 02.

Builds FAISS KNN index. Calibrates three-zone thresholds.
Evaluates in-distribution routing: fixed vs adaptive.

Output: results/logs/adaptive_vs_fixed.json
        results/plots/local_j_distribution.png
"""
import numpy as np
import json
import matplotlib.pyplot as plt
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

ROOT = Path(__file__).parent.parent

def main():
    # ── Load data ──
    data  = np.load(ROOT / "results/hidden_states/mistral_7b_tqa_hidden_states.npz")
    H_all = data['hidden_states']
    y_all = data['labels']
    # Override with v2 labels (ROUGE-L 0.2 threshold, better class balance)
    v2_path = ROOT / "results/hidden_states/tqa_labels_v2.npy"
    if v2_path.exists():
        y_all = np.load(v2_path)
        print(f"Loaded v2 TQA labels: hall_rate={y_all.mean():.3f}")
    valid = y_all >= 0
    H_all, y_all = H_all[valid], y_all[valid]

    with open(ROOT / "results/logs/mistral_profile.json") as f:
        profile = json.load(f)

    l_star = profile['l_star']
    J_star = profile['J_star']
    H_star = H_all[:, l_star, :]   # [n, 4096]

    # ── Train/cal/test split ──
    n_train, n_cal = 400, 150
    H_train, y_train = H_star[:n_train], y_all[:n_train]
    H_cal,   y_cal   = H_star[n_train:n_train+n_cal], y_all[n_train:n_train+n_cal]
    H_test,  y_test  = H_star[-150:], y_all[-150:]

    print(f"Split: train={n_train}, cal={n_cal}, test=150")
    print(f"Hall rates — train: {y_train.mean():.3f}, cal: {y_cal.mean():.3f}, test: {y_test.mean():.3f}")

    # ── Train probe (on raw 4096-dim — probe is a linear model, not KNN) ──
    # Probe does NOT use FAISS. It trains on full-dim hidden states.
    # Only the FAISS KNN index uses PCA-reduced space.
    probe = LogisticRegression(max_iter=1000, C=1.0)
    probe.fit(H_train, y_train)
    print(f"Probe trained. Cal AUROC (approx): {np.mean(probe.predict_proba(H_cal)[:,1] > 0.5):.3f}")

    # ── Build FAISS index with PCA (Flaw 2 fix) ──
    # Raw: 400 points in 4096-dim → 0.098 samples/dim (KNN meaningless)
    # PCA: 400 points in 256-dim  → 1.56  samples/dim (reliable neighborhoods)
    PCA_COMPONENTS = 256
    print(f"\nBuilding FAISS KNN index with PCA ({H_train.shape[1]}d → {PCA_COMPONENTS}d, k=50)...")
    lfi = LocalFisherIndex(H_train, y_train, k=50, pca_components=PCA_COMPONENTS)
    print("Index built.")

    # ── Calibrate thresholds from training distribution ──
    print("Computing local J for training set (for threshold calibration)...")
    local_j_train = lfi.compute_batch_local_j(H_train)
    theta_high = float(np.percentile(local_j_train, 70))
    theta_mid  = float(np.percentile(local_j_train, 30))
    print(f"θ_high (70th pct): {theta_high:.4f}")
    print(f"θ_mid  (30th pct): {theta_mid:.4f}")

    router = AdaptiveRouter(probe, lfi, theta_high, theta_mid)

    # ── Evaluate on calibration set ──
    print("\nCalibration set evaluation (in-distribution):")
    res_fixed    = evaluate_policy(router, H_cal, y_cal, mode='fixed')
    res_adaptive = evaluate_policy(router, H_cal, y_cal, mode='adaptive')

    print(f"Fixed:    accept={res_fixed['accept_rate']:.3f}, "
          f"false_accept={res_fixed['false_accept_rate']:.3f}, "
          f"abstain={res_fixed['abstain_rate']:.3f}")
    print(f"Adaptive: accept={res_adaptive['accept_rate']:.3f}, "
          f"false_accept={res_adaptive['false_accept_rate']:.3f}, "
          f"abstain={res_adaptive['abstain_rate']:.3f}")

    # ── Conformal coverage check (global, HIGH zone threshold) ──
    from src.evaluation import evaluate_conformal_coverage
    probs_cal = probe.predict_proba(H_cal)[:, 1]
    cov_rate, n_accepted, cov_achieved = evaluate_conformal_coverage(
        y_cal, probs_cal, alpha_threshold=0.15, alpha_target=0.07
    )
    print(f"\nConformal coverage on cal set (global, HIGH zone α=0.15):")
    print(f"  P(hallucination | ACCEPT) = {cov_rate:.3f} vs target α* = 0.07")
    print(f"  n_accepted: {n_accepted}  coverage_achieved: {cov_achieved}")

    # ── Per-zone conformal calibration (Flaw 8 fix) ──
    # Hand-tuned thresholds (0.15/0.90, 0.10/0.93, 0.05/0.97) target α*=0.07 by design,
    # but their actual coverage may differ. Calibrate the accept threshold per zone on the
    # calibration set to find what threshold actually achieves α*=0.07 in each zone.
    # This does NOT change the routing policy — it reports whether the hand-tuned thresholds
    # are valid and what conformal thresholds would be.
    ALPHA_TARGET = 0.07
    from src.adaptive_policy import ZONE_THRESHOLDS

    local_j_cal = lfi.compute_batch_local_j(H_cal)
    zones_cal_arr = np.array([router.get_zone(j) for j in local_j_cal])
    probs_cal_arr = probe.predict_proba(H_cal)[:, 1]
    y_cal_arr = np.array(y_cal)

    per_zone_calibration = {}
    print("\nPer-zone conformal calibration (α* = 0.07):")
    print(f"  {'Zone':<10} {'n':<6} {'hand-tuned α':<16} {'measured P(hall|ACCEPT)':<26} {'calibrated α':<14} {'gap'}")
    for zone in ['HIGH', 'MEDIUM', 'LOW']:
        mask = zones_cal_arr == zone
        n_zone = mask.sum()
        if n_zone < 10:
            per_zone_calibration[zone] = {'n': int(n_zone), 'note': 'too few samples'}
            print(f"  {zone:<10} {n_zone:<6} — too few samples")
            continue

        probs_z = probs_cal_arr[mask]
        y_z     = y_cal_arr[mask]
        hand_alpha, _ = ZONE_THRESHOLDS[zone]

        # Measured coverage under hand-tuned threshold
        accepted_mask = probs_z < hand_alpha
        if accepted_mask.sum() > 0:
            measured_cov = float(y_z[accepted_mask].mean())
        else:
            measured_cov = float('nan')

        # Conformal calibration: find largest α such that P(hall | ACCEPT) ≤ ALPHA_TARGET
        # Sort by p_fail ascending; find threshold where hall rate among accepted ≤ 0.07
        sorted_idx = np.argsort(probs_z)
        probs_sorted = probs_z[sorted_idx]
        y_sorted = y_z[sorted_idx]
        calibrated_alpha = hand_alpha   # fallback
        for cutoff in range(1, len(probs_sorted) + 1):
            if y_sorted[:cutoff].mean() > ALPHA_TARGET:
                calibrated_alpha = float(probs_sorted[max(cutoff - 1, 0)])
                break
        else:
            calibrated_alpha = float(probs_sorted[-1]) if len(probs_sorted) else hand_alpha

        gap = measured_cov - ALPHA_TARGET if not np.isnan(measured_cov) else float('nan')

        # Flaw 11 fix: bootstrap CI for measured_coverage (n≈50 per zone is thin)
        N_BOOTSTRAP = 2000
        rng = np.random.default_rng(42)
        boot_coverages = []
        for _ in range(N_BOOTSTRAP):
            idx_boot = rng.integers(0, n_zone, size=n_zone)
            p_boot = probs_z[idx_boot]
            y_boot = y_z[idx_boot]
            acc_boot = p_boot < hand_alpha
            if acc_boot.sum() > 0:
                boot_coverages.append(float(y_boot[acc_boot].mean()))
        if boot_coverages:
            ci_lo = float(np.percentile(boot_coverages, 2.5))
            ci_hi = float(np.percentile(boot_coverages, 97.5))
        else:
            ci_lo = ci_hi = float('nan')

        print(f"  {zone:<10} {n_zone:<6} {hand_alpha:<16.3f} {measured_cov:<26.3f} "
              f"{calibrated_alpha:<14.3f} {gap:+.3f}  95%CI=[{ci_lo:.3f},{ci_hi:.3f}]")
        per_zone_calibration[zone] = {
            'n': int(n_zone),
            'hand_tuned_alpha': float(hand_alpha),
            'measured_coverage': float(measured_cov) if not np.isnan(measured_cov) else None,
            'calibrated_alpha': float(calibrated_alpha),
            'coverage_gap': float(gap) if not np.isnan(gap) else None,
            'hand_tuned_valid': bool(not np.isnan(measured_cov) and measured_cov <= ALPHA_TARGET),
            'bootstrap_ci_95': [ci_lo, ci_hi],
            'bootstrap_n': N_BOOTSTRAP,
            'calibration_note': (f'n={n_zone} per zone — thin. Bootstrap 95% CI=[{ci_lo:.3f},{ci_hi:.3f}] '
                                 f'reflects uncertainty. Report CI in paper.'),
        }

    any_invalid = any(
        not z.get('hand_tuned_valid', True)
        for z in per_zone_calibration.values()
        if 'hand_tuned_valid' in z
    )
    if any_invalid:
        print("\n  WARNING: At least one zone's hand-tuned threshold does not achieve α*=0.07.")
        print("  Consider replacing hand-tuned thresholds with calibrated values before publication.")

    # ── Local J distribution plot ──
    zones_cal = [router.get_zone(j) for j in local_j_cal]  # already computed above

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle("GUARDIAN — Local Fisher J Distribution (Calibration Set)", fontsize=12)

    ax1.hist(local_j_cal, bins=30, color='#3498db', alpha=0.7)
    ax1.axvline(theta_high, color='green', ls='--', label=f'θ_high={theta_high:.3f}')
    ax1.axvline(theta_mid,  color='orange', ls='--', label=f'θ_mid={theta_mid:.3f}')
    ax1.set_xlabel('Local Fisher J')
    ax1.set_ylabel('Count')
    ax1.set_title('Local J Distribution')
    ax1.legend()
    ax1.grid(alpha=0.3)

    zone_counts = Counter(zones_cal)
    ax2.bar(zone_counts.keys(), zone_counts.values(),
            color=['green', 'orange', 'red'])
    ax2.set_xlabel('Reliability Zone')
    ax2.set_ylabel('Count')
    ax2.set_title('Zone Assignment (Cal Set)')
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(ROOT / "results/plots/local_j_distribution.png", dpi=150, bbox_inches='tight')
    plt.close()

    # ── Save results ──
    pca_var = float(lfi.pca.explained_variance_ratio_.sum()) if lfi.pca else None
    results = {
        'l_star': l_star, 'J_star': J_star,
        'theta_high': theta_high, 'theta_mid': theta_mid,
        'n_train': n_train, 'n_cal': n_cal, 'n_test': 150,
        # ── PCA diagnostics (Flaw 2 fix) ──
        'pca_components': PCA_COMPONENTS,
        'pca_variance_retained': pca_var,
        'samples_per_dim_raw':  float(n_train / H_train.shape[1]),
        'samples_per_dim_pca':  float(n_train / PCA_COMPONENTS),
        # ── Routing results ──
        'cal_fixed':    res_fixed,
        'cal_adaptive': res_adaptive,
        'conformal_coverage_rate':     float(cov_rate),
        'conformal_n_accepted':        n_accepted,
        'conformal_coverage_achieved': bool(cov_achieved),
        'local_j_train_mean': float(local_j_train.mean()),
        'local_j_train_std':  float(local_j_train.std()),
        'zone_distribution_cal': dict(zone_counts),
        # ── Per-zone conformal calibration (Flaw 8 fix) ──
        'per_zone_calibration': per_zone_calibration,
        'any_zone_threshold_invalid': any_invalid,
        'threshold_note': ('All hand-tuned zone thresholds achieve α*=0.07 on calibration set.'
                           if not any_invalid else
                           'One or more zones do not achieve α*=0.07. '
                           'Use calibrated_alpha values for publication claims.'),
    }
    out = ROOT / "results/logs/adaptive_vs_fixed.json"
    with open(out, 'w') as f:
        json.dump(results, f, indent=2, cls=NumpyEncoder)
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
