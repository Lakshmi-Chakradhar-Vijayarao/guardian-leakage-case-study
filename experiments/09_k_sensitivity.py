"""
Exp 09 — k-Sensitivity Analysis (CPU)
Tests robustness of local Fisher J routing signal across k = 10, 25, 50, 100.
Uses TQA hidden states at L* (L11). For each k:
  - Recompute FAISS KNN, local Fisher J
  - Re-calibrate thresholds, measure AUROC and zone distribution
Output: results/logs/k_sensitivity.json
"""
import json, sys
import numpy as np
from pathlib import Path
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
import faiss

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

class NumpyEncoder(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, (np.integer,)): return int(o)
        if isinstance(o, (np.floating,)): return float(o)
        if isinstance(o, np.ndarray):    return o.tolist()
        return super().default(o)

def compute_local_fisher_j(H_pca, y, k, index):
    """Compute local Fisher J for each sample using k nearest neighbors."""
    n = len(H_pca)
    local_j = np.zeros(n)
    for i in range(n):
        q = H_pca[i:i+1].copy()
        D, I = index.search(q, k + 1)
        nbrs = I[0][1:]  # exclude self
        if len(nbrs) == 0:
            local_j[i] = 0.0
            continue
        y_nbrs = y[nbrs]
        H_nbrs = H_pca[nbrs]
        pos_mask = y_nbrs == 1
        neg_mask = y_nbrs == 0
        n_pos = pos_mask.sum()
        n_neg = neg_mask.sum()
        if n_pos < 2 or n_neg < 2:
            local_j[i] = 0.0
            continue
        mu_pos = H_nbrs[pos_mask].mean(axis=0)
        mu_neg = H_nbrs[neg_mask].mean(axis=0)
        s_pos = H_nbrs[pos_mask].var(axis=0).sum()
        s_neg = H_nbrs[neg_mask].var(axis=0).sum()
        between = np.sum((mu_pos - mu_neg) ** 2)
        within = s_pos + s_neg + 1e-8
        local_j[i] = between / within
    return local_j

def main():
    print("=== Exp 09: k-Sensitivity Analysis ===")
    tqa  = np.load(ROOT / "results/hidden_states/mistral_7b_tqa_hidden_states.npz")
    prof = json.load(open(ROOT / "results/logs/mistral_profile.json"))
    l_star = prof['l_star']

    y_v2_path = ROOT / "results/hidden_states/tqa_labels_v2.npy"
    y = np.load(y_v2_path) if y_v2_path.exists() else tqa['labels']
    H = tqa['hidden_states'][:, l_star, :]
    valid = y >= 0
    H, y = H[valid].astype('float32'), y[valid].astype(int)

    pca = PCA(n_components=256, random_state=42)
    H_pca = pca.fit_transform(H).astype('float32')

    n_train = 400
    X_train, y_train = H_pca[:n_train], y[:n_train]
    X_test,  y_test  = H_pca[n_train:], y[n_train:]

    clf = LogisticRegression(max_iter=1000, C=1.0, random_state=42)
    clf.fit(X_train, y_train)
    probs = clf.predict_proba(H_pca)[:, 1]

    k_values = [10, 25, 50, 100]
    results = {}

    # Build FAISS index once
    index = faiss.IndexFlatL2(256)
    index.add(H_pca)

    for k in k_values:
        print(f"  k={k} ...", end="", flush=True)
        lj = compute_local_fisher_j(H_pca, y, k, index)
        lj_train = lj[:n_train]
        lj_test  = lj[n_train:]

        # AUROC of local J as a standalone predictor
        auroc_lj_train = roc_auc_score(y_train, lj_train) if lj_train.std() > 0 else 0.5
        auroc_lj_test  = roc_auc_score(y_test, lj_test)   if lj_test.std() > 0  else 0.5

        # Zone thresholds (same percentile approach as Exp 03)
        theta_high = float(np.percentile(lj_train, 75))
        theta_mid  = float(np.percentile(lj_train, 40))

        zones = np.where(lj >= theta_high, 'HIGH',
                np.where(lj >= theta_mid, 'MEDIUM', 'LOW'))
        high_pct  = (zones == 'HIGH').mean()
        mid_pct   = (zones == 'MEDIUM').mean()
        low_pct   = (zones == 'LOW').mean()

        # Probe AUROC on test (probe itself is k-independent but local J thresholds may shift)
        auroc_probe_test = roc_auc_score(y_test, clf.predict_proba(X_test)[:, 1])

        results[str(k)] = {
            "k": k,
            "local_j_mean": float(lj.mean()),
            "local_j_std":  float(lj.std()),
            "auroc_local_j_train": float(auroc_lj_train),
            "auroc_local_j_test":  float(auroc_lj_test),
            "theta_high": theta_high,
            "theta_mid":  theta_mid,
            "high_pct":   float(high_pct),
            "mid_pct":    float(mid_pct),
            "low_pct":    float(low_pct),
            "auroc_probe_test": float(auroc_probe_test),
        }
        print(f" J_mean={lj.mean():.2f} AUROC_lj={auroc_lj_test:.4f} zones=({high_pct:.2%}/{mid_pct:.2%}/{low_pct:.2%})")

    out = {"l_star": int(l_star), "k_values": k_values, "results": results,
           "summary": "k-sensitivity analysis across k=10,25,50,100 for local Fisher J routing."}
    out_path = ROOT / "results/logs/k_sensitivity.json"
    with open(out_path, 'w') as f:
        json.dump(out, f, indent=2, cls=NumpyEncoder)
    print(f"  Saved: {out_path}")

if __name__ == "__main__":
    main()

