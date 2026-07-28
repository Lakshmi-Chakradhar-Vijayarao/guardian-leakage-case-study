"""
Exp 08 — AUARC and ECE
CPU-only. Computes:
  - AUARC (Area Under Abstain-Risk Curve) — probe reliability as a function of coverage
  - ECE  (Expected Calibration Error)     — probe probability calibration
  - Reliability diagram data              — for paper figure
Uses hidden states + probe from Exp 02/03 at L*.
Output: results/logs/auarc_ece.json
"""
import json, sys
import numpy as np
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import label_binarize
from sklearn.decomposition import PCA
from sklearn.calibration import calibration_curve

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

class NumpyEncoder(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, (np.integer,)): return int(o)
        if isinstance(o, (np.floating,)): return float(o)
        if isinstance(o, np.ndarray):    return o.tolist()
        return super().default(o)

def auarc(y_true, scores, n_points=100):
    """Area Under Abstain-Risk Curve.
    At each coverage level c, abstain on the (1-c) fraction with highest uncertainty.
    Risk = hallucination rate among accepted. AUARC = integral over coverage levels.
    Lower is better (less hallucination risk at same coverage).
    """
    # Abstain on highest p_failure first
    order = np.argsort(scores)  # ascending p_failure -> most confident first
    thresholds = np.percentile(scores, np.linspace(0, 100, n_points))
    coverages, risks = [], []
    for thr in thresholds:
        accepted = scores <= thr
        if accepted.sum() == 0:
            continue
        coverages.append(accepted.mean())
        risks.append(y_true[accepted].mean())  # hallucination rate among accepted
    coverages, risks = np.array(coverages), np.array(risks)
    if len(coverages) < 2:
        return float('nan'), coverages, risks
    trapz_fn = getattr(np, 'trapezoid', None) or getattr(np, 'trapz', None)
    auarc_val = float(trapz_fn(risks, coverages))
    return auarc_val, coverages, risks

def ece(y_true, probs, n_bins=10):
    """Expected Calibration Error."""
    bins = np.linspace(0, 1, n_bins + 1)
    ece_val = 0.0
    bin_data = []
    for i in range(n_bins):
        lo, hi = bins[i], bins[i+1]
        mask = (probs >= lo) & (probs < hi)
        if mask.sum() == 0:
            bin_data.append({'bin': f'{lo:.1f}-{hi:.1f}', 'n': 0, 'mean_conf': None, 'mean_acc': None})
            continue
        mean_conf = probs[mask].mean()
        mean_acc  = y_true[mask].mean()
        ece_val += mask.mean() * abs(mean_conf - mean_acc)
        bin_data.append({'bin': f'{lo:.1f}-{hi:.1f}', 'n': int(mask.sum()),
                         'mean_conf': float(mean_conf), 'mean_acc': float(mean_acc)})
    return float(ece_val), bin_data

def main():
    print("=== Exp 08: AUARC + ECE ===")
    tqa  = np.load(ROOT / "results/hidden_states/mistral_7b_tqa_hidden_states.npz")
    prof = json.load(open(ROOT / "results/logs/mistral_profile.json"))
    l_star = prof['l_star']

    # Load v2 labels (ROUGE-L 0.2 threshold)
    y_v2_path = ROOT / "results/hidden_states/tqa_labels_v2.npy"
    y = np.load(y_v2_path) if y_v2_path.exists() else tqa['labels']
    H = tqa['hidden_states'][:, l_star, :]  # (700, 4096)
    valid = y >= 0
    H, y = H[valid].astype('float32'), y[valid].astype(int)
    n = len(y)
    print(f"  n={n}, hall_rate={y.mean():.3f}, layer=L{l_star}")

    # PCA-256 + Logistic probe (same as Exp 02/03)
    n_train = 400
    pca = PCA(n_components=256, random_state=42)
    H_pca = pca.fit_transform(H)
    X_train, y_train = H_pca[:n_train], y[:n_train]
    X_test,  y_test  = H_pca[n_train:], y[n_train:]

    clf = LogisticRegression(max_iter=1000, C=1.0, random_state=42)
    clf.fit(X_train, y_train)
    probs_test = clf.predict_proba(X_test)[:, 1]   # p(hallucinated)
    probs_all  = clf.predict_proba(H_pca)[:, 1]

    # AUARC
    auarc_val, cov, risk = auarc(y_test, probs_test)
    auarc_random = float(y_test.mean())  # random baseline = hall rate
    print(f"  AUARC (test)  = {auarc_val:.4f}  (random baseline = {auarc_random:.4f})")

    # ECE
    ece_val, bin_data = ece(y_test, probs_test)
    print(f"  ECE  (test)   = {ece_val:.4f}")

    # Reliability diagram: fraction_of_positives vs mean_predicted_value
    frac_pos, mean_pred = calibration_curve(y_test, probs_test, n_bins=10, strategy='uniform')

    out = {
        "l_star": int(l_star),
        "n_train": n_train,
        "n_test": int(len(y_test)),
        "hall_rate_test": float(y_test.mean()),
        "auarc_test": float(auarc_val),
        "auarc_random_baseline": float(auarc_random),
        "auarc_improvement_over_random": float(auarc_random - auarc_val),
        "ece_test": float(ece_val),
        "ece_bins": bin_data,
        "reliability_diagram": {
            "mean_predicted": mean_pred.tolist(),
            "fraction_positives": frac_pos.tolist(),
        },
        "auarc_curve": {
            "coverage": cov.tolist(),
            "risk": risk.tolist(),
        },
        "summary": (
            f"AUARC={auarc_val:.4f} vs random={auarc_random:.4f} "
            f"(improvement={auarc_random-auarc_val:.4f}). ECE={ece_val:.4f}."
        )
    }

    out_path = ROOT / "results/logs/auarc_ece.json"
    with open(out_path, 'w') as f:
        json.dump(out, f, indent=2, cls=NumpyEncoder)
    print(f"  Saved: {out_path}")
    print(f"  Summary: {out['summary']}")

if __name__ == "__main__":
    main()

