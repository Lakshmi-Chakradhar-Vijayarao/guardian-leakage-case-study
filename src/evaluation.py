"""
GUARDIAN — Evaluation Utilities
Three-condition evaluation, AUROC, ECE, conformal coverage.
"""
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.calibration import calibration_curve


def compute_auroc(y_true, y_scores):
    """Safe AUROC with class balance check."""
    if len(np.unique(y_true)) < 2:
        return float('nan')
    return float(roc_auc_score(y_true, y_scores))


def compute_ece(y_true, y_probs, n_bins=10):
    """Expected Calibration Error."""
    bin_lowers = np.linspace(0, 1 - 1/n_bins, n_bins)
    bin_uppers = bin_lowers + 1/n_bins
    ece = 0.0
    for lower, upper in zip(bin_lowers, bin_uppers):
        mask = (y_probs >= lower) & (y_probs < upper)
        if mask.sum() > 0:
            acc = y_true[mask].mean()
            conf = y_probs[mask].mean()
            ece += mask.sum() * abs(acc - conf)
    return float(ece / len(y_true))


def compute_auarc(y_true, scores, routing_fn):
    """
    Area Under the Abstain-Risk Curve (AUARC).
    At each abstain threshold t: compute risk on accepted samples.
    """
    thresholds = np.linspace(0, 1, 50)
    risks, coverages = [], []

    for t in thresholds:
        accepted = scores < t
        coverage = accepted.mean()
        if accepted.sum() > 0:
            risk = y_true[accepted].mean()
        else:
            risk = 0.0
        risks.append(risk)
        coverages.append(coverage)

    return float(np.trapz(risks[::-1], coverages[::-1]))


def evaluate_conformal_coverage(y_true, y_probs, alpha_threshold,
                                alpha_target=0.07):
    """
    Empirical conformal coverage: P(hallucination | ACCEPT) <= alpha_target.
    alpha_threshold: probe probability cutoff for ACCEPT decisions.
    alpha_target:    coverage target (default 0.07 from GEOM-PROOF Exp 10).
                     Pass the zone-specific alpha for per-zone validation.
    Returns (empirical_rate, n_accepted, coverage_achieved).
    """
    accepted = y_probs < alpha_threshold
    n_accepted = accepted.sum()
    if n_accepted == 0:
        return 0.0, 0, True
    empirical_rate = float(y_true[accepted].mean())
    coverage_achieved = empirical_rate <= alpha_target
    return empirical_rate, n_accepted, coverage_achieved


def three_condition_summary(router, conditions, y_by_condition, mode_list=None):
    """
    Evaluate routing policy under three distribution conditions.

    conditions: dict {name: H_eval}
    y_by_condition: dict {name: y_eval}
    mode_list: ['fixed', 'adaptive'] — defaults to both

    Returns nested dict {condition: {mode: metrics}}
    """
    from .adaptive_policy import evaluate_policy
    if mode_list is None:
        mode_list = ['fixed', 'adaptive']

    results = {}
    for cond_name, H_eval in conditions.items():
        results[cond_name] = {}
        y_eval = y_by_condition[cond_name]
        for mode in mode_list:
            metrics = evaluate_policy(router, H_eval, y_eval, mode=mode)
            results[cond_name][mode] = metrics

    return results


def print_three_condition_table(results):
    """Print a formatted comparison table."""
    header = f"{'Condition':<25} {'Mode':<12} {'Accept%':<10} {'FalseAccept%':<15} {'Abstain%':<10}"
    print(header)
    print("-" * len(header))
    for cond, modes in results.items():
        for mode, m in modes.items():
            print(f"{cond:<25} {mode:<12} "
                  f"{m['accept_rate']*100:.1f}%      "
                  f"{m['false_accept_rate']*100:.1f}%           "
                  f"{m['abstain_rate']*100:.1f}%")
