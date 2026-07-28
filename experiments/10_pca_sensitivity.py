"""
Exp 10 — PCA Dimension Sensitivity (CPU)
Tests how probe AUROC and routing quality vary with PCA dimensionality.
Dims tested: 32, 64, 128, 256, 512 (capped at n_samples-1)
Uses TQA hidden states at L* (L11).
Output: results/logs/pca_sensitivity.json
"""
import json, sys
import numpy as np
from pathlib import Path
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_score

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

class NumpyEncoder(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, (np.integer,)): return int(o)
        if isinstance(o, (np.floating,)): return float(o)
        if isinstance(o, np.ndarray):    return o.tolist()
        return super().default(o)

def main():
    print("=== Exp 10: PCA Dimension Sensitivity ===")
    tqa  = np.load(ROOT / "results/hidden_states/mistral_7b_tqa_hidden_states.npz")
    prof = json.load(open(ROOT / "results/logs/mistral_profile.json"))
    l_star = prof['l_star']

    y_v2_path = ROOT / "results/hidden_states/tqa_labels_v2.npy"
    y = np.load(y_v2_path) if y_v2_path.exists() else tqa['labels']
    H = tqa['hidden_states'][:, l_star, :]
    valid = y >= 0
    H, y = H[valid].astype('float32'), y[valid].astype(int)
    n = len(y)

    n_train = 400
    H_raw_train = H[:n_train]
    H_raw_test  = H[n_train:]
    y_train = y[:n_train]
    y_test  = y[n_train:]

    # PCA on train only, apply to test
    pca_full = PCA(n_components=min(n_train - 1, 512), random_state=42)
    pca_full.fit(H_raw_train)
    explained = np.cumsum(pca_full.explained_variance_ratio_)

    dims = [32, 64, 128, 256, 512]
    dims = [d for d in dims if d < n_train]
    results = {}

    for d in dims:
        print(f"  d={d} ...", end="", flush=True)
        pca_d = PCA(n_components=d, random_state=42)
        X_tr = pca_d.fit_transform(H_raw_train).astype('float32')
        X_te = pca_d.transform(H_raw_test).astype('float32')

        clf = LogisticRegression(max_iter=1000, C=1.0, random_state=42)

        # 5-fold CV on training set
        cv_scores = cross_val_score(clf, X_tr, y_train, cv=5, scoring='roc_auc')
        auroc_cv = float(cv_scores.mean())
        auroc_cv_std = float(cv_scores.std())

        # Held-out test
        clf.fit(X_tr, y_train)
        probs_test = clf.predict_proba(X_te)[:, 1]
        auroc_test = float(roc_auc_score(y_test, probs_test))

        # Explained variance at this d
        var_explained = float(pca_full.explained_variance_ratio_[:d].sum())
        samples_per_dim = float(n_train / d)

        results[str(d)] = {
            "d": d,
            "samples_per_dim": samples_per_dim,
            "variance_explained": var_explained,
            "auroc_cv_mean": auroc_cv,
            "auroc_cv_std": auroc_cv_std,
            "auroc_test": auroc_test,
        }
        print(f" samp/dim={samples_per_dim:.2f} var_exp={var_explained:.3f}"
              f" auroc_cv={auroc_cv:.4f}±{auroc_cv_std:.4f} auroc_test={auroc_test:.4f}")

    # Key insight: variance explained at standard d=256
    var_at_256 = float(pca_full.explained_variance_ratio_[:256].sum()) if 256 < n_train else None

    out = {
        "l_star": int(l_star),
        "n_total": n,
        "n_train": n_train,
        "n_test": int(len(y_test)),
        "dims_tested": dims,
        "results": results,
        "variance_explained_at_256": var_at_256,
        "summary": (
            f"PCA sensitivity across dims={dims}. "
            f"Var explained at d=256: {var_at_256:.3f}. "
            f"Best test AUROC: {max(v['auroc_test'] for v in results.values()):.4f}."
        )
    }

    out_path = ROOT / "results/logs/pca_sensitivity.json"
    with open(out_path, 'w') as f:
        json.dump(out, f, indent=2, cls=NumpyEncoder)
    print(f"  Saved: {out_path}")
    print(f"  Summary: {out['summary']}")

if __name__ == "__main__":
    main()

