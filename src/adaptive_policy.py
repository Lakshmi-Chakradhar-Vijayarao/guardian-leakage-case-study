"""
GUARDIAN — Adaptive Routing Policy
Three-zone threshold system conditioned on local Fisher J.
Integrates FAIL-CHAIN cascade risk theorem (ABSTAIN > REGENERATE when alpha > 0.95).
"""
import numpy as np
from dataclasses import dataclass
from typing import Tuple
from .local_fisher import LocalFisherIndex


@dataclass
class RoutingResult:
    decision: str          # ACCEPT / REGENERATE / ABSTAIN
    p_failure: float
    alpha_used: float
    beta_used: float
    F_local: float
    reliability_zone: str  # HIGH / MEDIUM / LOW


# Threshold pairs per zone
# All zones target conformal alpha* = 0.07 (GEOM-PROOF Exp 10)
ZONE_THRESHOLDS = {
    'HIGH':   (0.15, 0.90),   # in-distribution, calibrated
    'MEDIUM': (0.10, 0.93),   # approaching OOD
    'LOW':    (0.05, 0.97),   # unreliable geometry — near-abstain
}

FIXED_THRESHOLDS = (0.15, 0.90)   # baseline (no adaptation)


class AdaptiveRouter:
    def __init__(self, probe, local_fisher_index: LocalFisherIndex,
                 theta_high: float, theta_mid: float):
        """
        probe: fitted LogisticRegression
        local_fisher_index: LocalFisherIndex built on training set
        theta_high: F_local >= theta_high → HIGH zone (70th pct of training J)
        theta_mid:  F_local >= theta_mid  → MEDIUM zone (30th pct of training J)
        """
        self.probe = probe
        self.lfi = local_fisher_index
        self.theta_high = theta_high
        self.theta_mid = theta_mid

    def calibrate_thresholds(self, H_train):
        """Compute theta_high and theta_mid from training distribution."""
        local_j_values = self.lfi.compute_batch_local_j(H_train)
        self.theta_high = float(np.percentile(local_j_values, 70))
        self.theta_mid  = float(np.percentile(local_j_values, 30))
        return self.theta_high, self.theta_mid

    def get_zone(self, F_local: float) -> str:
        if F_local >= self.theta_high:
            return 'HIGH'
        elif F_local >= self.theta_mid:
            return 'MEDIUM'
        return 'LOW'

    def route(self, h_query, mode='adaptive',
              cascade_risk: float = None,
              cascade_risk_threshold: float = None) -> RoutingResult:
        """
        Route a single query.

        mode: 'adaptive' (local J) or 'fixed' (constant thresholds)
        cascade_risk: P(step3_wrong) estimated from FAIL-CHAIN T matrix.
                      When provided, triggers ABSTAIN if > cascade_risk_threshold.
        cascade_risk_threshold: The p(wrong) threshold above which ABSTAIN is
                      triggered by cascade risk. Must be derived from the ACTUAL
                      model's α, not assumed from Qwen.
                      - If α_model is known: set threshold = 0.5 (conservative)
                      - If α_model is NOT known: do NOT use this parameter.
                        Applying Qwen's threshold to Mistral is incorrect.
        """
        p_fail = float(self.probe.predict_proba(h_query.reshape(1, -1))[0, 1])

        # FAIL-CHAIN cascade override — policy ordering theorem
        # IMPORTANT: cascade_risk_threshold must be calibrated for the ACTUAL model.
        # Do NOT default to 0.5 if α_model is unknown — this would be applying
        # Qwen's α=0.9947 decision boundary to a different model's routing.
        if (cascade_risk is not None
                and cascade_risk_threshold is not None
                and cascade_risk > cascade_risk_threshold):
            F_local = self.lfi.compute_local_j(h_query)
            zone = self.get_zone(F_local)
            alpha, beta = ZONE_THRESHOLDS.get(zone, FIXED_THRESHOLDS)
            return RoutingResult(
                decision='ABSTAIN', p_failure=p_fail,
                alpha_used=alpha, beta_used=beta,
                F_local=F_local, reliability_zone=zone
            )

        if mode == 'fixed':
            alpha, beta = FIXED_THRESHOLDS
            F_local = 0.0
            zone = 'FIXED'
        else:
            F_local = self.lfi.compute_local_j(h_query)
            zone = self.get_zone(F_local)
            alpha, beta = ZONE_THRESHOLDS[zone]

        if p_fail < alpha:
            decision = 'ACCEPT'
        elif p_fail >= beta:
            decision = 'ABSTAIN'
        else:
            decision = 'REGENERATE'

        return RoutingResult(
            decision=decision, p_failure=p_fail,
            alpha_used=alpha, beta_used=beta,
            F_local=F_local, reliability_zone=zone
        )


def evaluate_policy(router, H_eval, y_eval, mode='adaptive'):
    """
    Evaluate routing policy on a dataset.
    Returns dict with accept_rate, false_accept_rate, abstain_rate, zone_counts.
    """
    decisions = []
    false_accepts = 0
    true_accepts = 0
    zone_counts = {'HIGH': 0, 'MEDIUM': 0, 'LOW': 0, 'FIXED': 0}

    for h, label in zip(H_eval, y_eval):
        result = router.route(h, mode=mode)
        decisions.append(result.decision)
        zone = result.reliability_zone
        if zone in zone_counts:
            zone_counts[zone] += 1

        if result.decision == 'ACCEPT':
            if label == 1:
                false_accepts += 1
            else:
                true_accepts += 1

    n = len(y_eval)
    n_accept = decisions.count('ACCEPT')

    return {
        'n_total': n,
        'accept_rate': n_accept / n,
        'false_accept_rate': false_accepts / max(n_accept, 1),
        'false_accept_count': false_accepts,
        'abstain_rate': decisions.count('ABSTAIN') / n,
        'regenerate_rate': decisions.count('REGENERATE') / n,
        'zone_counts': zone_counts,
    }
