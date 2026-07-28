"""
GUARDIAN — Exp 02: Layer Sweep + Prediction Check
CPU-only. ~1 hour. Run after Exp 01 results downloaded.

Computes Fisher J and probe AUROC at all 32 layers.
Checks P1 (depth prediction) and P2 (AUROC floor).
Validates GEOM-PROOF Φ(√J/2) bound on Mistral 7B.

Output: results/logs/mistral_profile.json
        results/plots/layer_sweep_mistral.png
"""
import numpy as np
import json
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.stats import norm as scipy_norm
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).parent.parent


class NumpyEncoder(json.JSONEncoder):
    """Make numpy scalars / arrays JSON-serializable."""
    def default(self, obj):
        if isinstance(obj, np.bool_):
            return bool(obj)
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)

def compute_global_fisher_j(X_c, X_h):
    """
    Compute Fisher J using a diagonal (per-dimension) variance approximation.
    The full-covariance pinv is degenerate in 4096-dim space with ~400 samples
    (rank-deficient: all layers give identical J ≈ 5.54 under pinv).
    Diagonal approximation: J = sum_d [ (mu_c_d - mu_h_d)^2 / pooled_var_d ]
    This is a sum of per-dimension signal-to-noise ratios, analogous to the
    diagonal LDA criterion, and meaningfully varies across layers.
    """
    mu_c, mu_h = X_c.mean(0), X_h.mean(0)
    delta = mu_c - mu_h
    # Pooled within-class variance per dimension
    var_pooled = (X_c.var(0) + X_h.var(0)) / 2.0
    return float((delta ** 2 / (var_pooled + 1e-8)).sum())


def main():
    # Load TQA hidden states
    data = np.load(ROOT / "results/hidden_states/mistral_7b_tqa_hidden_states.npz")
    H = data['hidden_states']   # [700, 32, 4096]
    y = data['labels']
    # Override with v2 labels (ROUGE-L 0.2 threshold, better class balance ~1:3.2)
    v2_path = ROOT / "results/hidden_states/tqa_labels_v2.npy"
    if v2_path.exists():
        y = np.load(v2_path)
        print(f"Loaded v2 labels: hall_rate={y.mean():.3f}")

    # Remove failed extractions (label == -1)
    valid = y >= 0
    H, y = H[valid], y[valid]
    print(f"Valid samples: {valid.sum()}/700. Hall rate: {y.mean():.3f}")

    # Flaw 4 fix — uncontaminated l_star selection:
    # Use probe AUROC on the training split to select l_star.
    # Diagonal Fisher J grows monotonically with depth (residual norms grow),
    # so argmax(Fisher J) always picks the last layer regardless of separability.
    # Probe AUROC on training split is the correct selection criterion:
    # it is maximized at the layer with the best linear separability,
    # and computing it only on the training split avoids test contamination.
    N_TRAIN_SELECT = 400
    H_sel, y_sel = H[:N_TRAIN_SELECT], y[:N_TRAIN_SELECT]

    n_layers = H.shape[1]
    cv_full  = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_train = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    fisher_j_all        = []
    probe_auroc_all     = []   # 5-fold CV on all data, for reporting
    probe_auroc_train   = []   # 5-fold CV on training split only, for l_star selection
    bound_error_all     = []

    for l in range(n_layers):
        X_l = H[:, l, :]
        X_c, X_h = X_l[y==0], X_l[y==1]

        J = compute_global_fisher_j(X_c, X_h)

        # Full-data 5-fold CV AUROC (for reporting/paper)
        auroc = float(cross_val_score(
            LogisticRegression(max_iter=1000), X_l, y,
            cv=cv_full, scoring='roc_auc'
        ).mean())

        # Train-split 5-fold CV AUROC (for uncontaminated l_star selection)
        X_l_sel = H_sel[:, l, :]
        auroc_train = float(cross_val_score(
            LogisticRegression(max_iter=1000), X_l_sel, y_sel,
            cv=cv_train, scoring='roc_auc'
        ).mean())

        auroc_pred = float(scipy_norm.cdf(np.sqrt(J / 2)))
        bound_err  = float(abs(auroc_pred - auroc))

        fisher_j_all.append(float(J))
        probe_auroc_all.append(auroc)
        probe_auroc_train.append(auroc_train)
        bound_error_all.append(bound_err)

        depth = (l + 1) / n_layers * 100
        print(f"L{l:02d} ({depth:4.0f}%): J={J:6.2f}, AUROC={auroc:.3f}, "
              f"TrainAUROC={auroc_train:.3f}, BoundErr={bound_err:.3f}")

    # ── Optimal layer: argmax on training-split probe AUROC ──
    # Fisher J (diagonal) is monotonically increasing — not used for selection.
    l_star          = int(np.argmax(probe_auroc_train))
    l_star_all_data = int(np.argmax(probe_auroc_all))   # full-data version, for comparison
    if l_star != l_star_all_data:
        print(f"Note: l_star differs — train-only: L{l_star}, all-data: L{l_star_all_data}.")
        print(f"  Using train-only L{l_star} as official l_star (uncontaminated).")
    depth_pct    = (l_star + 1) / n_layers * 100
    J_star       = fisher_j_all[l_star]
    auroc_actual = probe_auroc_all[l_star]
    auroc_pred   = float(scipy_norm.cdf(np.sqrt(J_star / 2)))
    bound_err_star = bound_error_all[l_star]

    # ── Prediction checks ──
    # P1 has two thresholds from PREDICTION.md:
    #   Strong (point estimate): L25–L27 (78–84% depth, 9.4% of layers)
    #   Broad (fallback):        L22–L29 (70–90% depth, 25% of layers)
    P1_strong = 25 <= l_star <= 27   # point estimate — primary claim
    P1_broad  = 22 <= l_star <= 29   # fallback — weaker confirmation
    P2_pass   = auroc_actual >= 0.75

    if P1_strong:
        P1_note = f"CONFIRMED (strong — L{l_star} = {depth_pct:.1f}% in point estimate range L25–L27)"
    elif P1_broad:
        P1_note = f"PARTIAL — broad range only (L{l_star} = {depth_pct:.1f}%, outside point estimate L25–L27)"
    else:
        P1_note = f"REFUTED (L{l_star} = {depth_pct:.1f}%, outside L22–L29)"
    P2_note = "CONFIRMED" if P2_pass else f"REFUTED (AUROC = {auroc_actual:.3f})"

    print("\n" + "="*55)
    print(f"Optimal layer:   L{l_star} ({depth_pct:.1f}% depth)")
    print(f"Fisher J*:       {J_star:.3f}")
    print(f"AUROC actual:    {auroc_actual:.3f}")
    print(f"AUROC predicted: {auroc_pred:.3f}  (bound error: {bound_err_star:.3f})")
    print(f"Max bound error: {max(bound_error_all):.3f} (GEOM-PROOF target: ≤ 0.03)")
    print(f"P1 (depth):      {P1_note}")
    print(f"P2 (AUROC):      {P2_note}")
    if P1_broad and not P1_strong:
        print("  Note: Broad P1 confirmed but point estimate missed — report as partial confirmation.")

    # ── Held-out probe AUROC at l_star (Flaw 5 fix — uncontaminated) ──
    # Train probe on first 400, evaluate on remainder. This is the clean AUROC
    # estimate. The 5-fold CV AUROC above uses all valid samples — it may be
    # slightly optimistic because l_star was already chosen by looking at all data
    # (though we now fix l_star selection to train-only above).
    from sklearn.metrics import roc_auc_score as _roc_auc
    _probe_heldout = LogisticRegression(max_iter=1000).fit(
        H[:N_TRAIN_SELECT, l_star, :], y[:N_TRAIN_SELECT]
    )
    H_heldout_star = H[N_TRAIN_SELECT:, l_star, :]
    y_heldout      = y[N_TRAIN_SELECT:]
    if len(np.unique(y_heldout)) >= 2:
        auroc_heldout_lstar = float(_roc_auc(
            y_heldout, _probe_heldout.predict_proba(H_heldout_star)[:, 1]
        ))
    else:
        auroc_heldout_lstar = float('nan')
    print(f"Held-out AUROC at L{l_star}: {auroc_heldout_lstar:.3f}  (train→held-out, uncontaminated)")
    print(f"5-fold CV AUROC at L{l_star}: {auroc_actual:.3f}  (all data, for reference)")

    # ── GEOM-PROOF certificate validity under 4-bit NF4 quantization ──
    # The Φ(√J/2) bound was derived for full-precision models. NF4 quantization
    # distorts hidden-state covariance — if max bound error > 0.03, the certificate
    # may not hold and the AUROC guarantee is unreliable for a quantized model.
    BOUND_ERROR_THRESHOLD = 0.03
    max_bound_err = max(bound_error_all)
    geom_proof_valid = max_bound_err <= BOUND_ERROR_THRESHOLD
    if not geom_proof_valid:
        print(f"\nWARNING: Max bound error {max_bound_err:.3f} > {BOUND_ERROR_THRESHOLD}.")
        print("  GEOM-PROOF certificate may not hold under 4-bit NF4 quantization.")
        print("  Report in paper as limitation; do not claim Φ(√J/2) bound is tight.")

    # Initialise ROUGE-LLM gap variables — defined in the block below if LLM labels exist.
    # Must be initialised here so the results dict can reference them (Bug 1 fix: NameError).
    auroc_llm_labels = None
    kappa            = None
    rouge_llm_gap    = None

    # ── Save results ──
    results = {
        'l_star': l_star, 'depth_pct': depth_pct, 'J_star': J_star,
        'auroc_actual': auroc_actual, 'auroc_predicted': auroc_pred,
        'bound_error_at_lstar': bound_err_star,
        'max_bound_error_all_layers': max_bound_err,
        'geom_proof_certificate_valid': geom_proof_valid,
        'geom_proof_bound_threshold': BOUND_ERROR_THRESHOLD,
        'geom_proof_note': ('Certificate valid under NF4 quantization.' if geom_proof_valid
                            else f'Certificate INVALID: max bound error {max_bound_err:.3f} > {BOUND_ERROR_THRESHOLD}. '
                                 'Quantization likely distorts hidden-state covariance. '
                                 'Do not claim tight Φ(√J/2) bound in paper.'),
        'P1_confirmed_strong': P1_strong,
        'P1_confirmed_broad': P1_broad,
        'P1_note': P1_note,
        'P2_confirmed': P2_pass, 'P2_note': P2_note,
        'fisher_j_all_layers': fisher_j_all,
        'probe_auroc_all_layers': probe_auroc_all,
        'probe_auroc_train_layers': probe_auroc_train,
        'bound_error_all_layers': bound_error_all,
        'l_star_selection_method': 'argmax(probe_auroc_train) — diagonal Fisher J monotonically increases with depth, not usable for layer selection',
        'n_valid': int(valid.sum()), 'hall_rate': float(y.mean()),
        # ── Flaw 4/5 fix: l_star selection metadata ──
        'l_star_selected_on': f'training_split_first_{N_TRAIN_SELECT}_samples',
        'l_star_all_data': l_star_all_data,
        'auroc_heldout_lstar': auroc_heldout_lstar,
        'n_train_select': N_TRAIN_SELECT,
        # Flaw 7: metric space — Fisher J in Exp 02 is global (Mahalanobis via pinv).
        # Local Fisher J in src/local_fisher.py uses cosine space (IndexFlatIP + L2 norm).
        'global_fisher_j_metric': 'Mahalanobis (pinv of pooled covariance)',
        'local_fisher_j_metric':  'cosine similarity (L2-normalized IndexFlatIP in PCA space)',
        # ── ROUGE-LLM gap (Flaw 7) ──
        'auroc_llm_labels_lstar': auroc_llm_labels,   # None if not run
        'rouge_llm_auroc_gap': rouge_llm_gap,          # positive = ROUGE > LLM semantic
        'label_cohens_kappa': kappa,
        'rouge_llm_gap_note': (
            'Not computed — set OPENAI_API_KEY before Exp 01 to enable.'
            if auroc_llm_labels is None else
            f'Gap={rouge_llm_gap:+.3f}. Primary AUROC={auroc_actual:.3f} (ROUGE-L labels). '
            f'All primary results conditioned on ROUGE-L surface-form labels, not semantic hallucination.'
        ),
    }
    out = ROOT / "results/logs/mistral_profile.json"
    with open(out, 'w') as f:
        json.dump(results, f, indent=2, cls=NumpyEncoder)
    print(f"\nSaved: {out}")

    # ── ROUGE-LLM gap: dual AUROC at L* (if GPT-4o-mini labels available) ──
    # All primary AUROC numbers above use ROUGE-L labels.
    # If llm_labels_subset.json exists (from Exp 01), compute AUROC at L* under
    # GPT-4o-mini semantic labels to quantify the ROUGE-LLM gap.
    # This is reported as a limitation — it does NOT change the primary results.
    llm_label_path = ROOT / "results/logs/llm_labels_subset.json"
    auroc_llm_labels = None
    kappa = None
    rouge_llm_gap = None
    if llm_label_path.exists():
        with open(llm_label_path) as f:
            llm_data = json.load(f)
        kappa = llm_data.get('cohens_kappa')
        sample_ids = llm_data['sample_ids']
        rouge_labels_sub = np.array(llm_data['rouge_labels'])
        llm_labels_sub   = np.array(llm_data['llm_labels'])

        # Filter to samples with valid LLM labels
        valid_llm = llm_labels_sub >= 0
        if valid_llm.sum() >= 20:
            H_star_sub = H[np.array(sample_ids)[valid_llm], l_star, :]
            y_rouge_sub = rouge_labels_sub[valid_llm]
            y_llm_sub   = llm_labels_sub[valid_llm]

            from sklearn.linear_model import LogisticRegression as LR
            from sklearn.model_selection import cross_val_score as cvs
            from sklearn.model_selection import StratifiedKFold as SKF
            cv_sub = SKF(n_splits=5, shuffle=True, random_state=42)

            auroc_rouge_sub = cvs(LR(max_iter=1000), H_star_sub, y_rouge_sub,
                                  cv=cv_sub, scoring='roc_auc').mean()
            auroc_llm_labels = cvs(LR(max_iter=1000), H_star_sub, y_llm_sub,
                                   cv=cv_sub, scoring='roc_auc').mean()
            rouge_llm_gap = float(auroc_rouge_sub - auroc_llm_labels)

            print(f"\nROUGE-LLM gap at L{l_star}:")
            print(f"  AUROC (ROUGE-L labels):      {auroc_rouge_sub:.3f}")
            print(f"  AUROC (GPT-4o-mini labels):  {auroc_llm_labels:.3f}")
            print(f"  Gap:                         {rouge_llm_gap:+.3f}")
            print(f"  Cohen's κ (label agreement): {kappa:.3f}")
            if abs(rouge_llm_gap) > 0.05:
                print("  WARNING: Gap > 0.05 — primary AUROC numbers are label-set dependent.")
                print("  Report both in paper; frame primary results as 'surface-form failure'.")
        else:
            print("\nNote: Too few valid LLM labels for dual AUROC comparison.")
    else:
        print("\nNote: llm_labels_subset.json not found.")
        print("  Dual AUROC (ROUGE-LLM gap) requires GPT-4o-mini labels from Exp 01.")
        print("  Set OPENAI_API_KEY before running Exp 01 to enable this check.")

    # ── Plot: Fisher J + probe AUROC ──
    layers = list(range(n_layers))
    depths = [(l+1)/n_layers*100 for l in layers]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    fig.suptitle("Mistral 7B Instruct v0.2 — Layer Sweep", fontsize=14, fontweight='bold')

    ax1.plot(depths, fisher_j_all, 'b-o', ms=4, label='Fisher J (global)')
    ax1.axvspan(70, 90, alpha=0.15, color='green', label='P1 prediction zone (70–90%)')
    ax1.axvline(depth_pct, color='red', ls='--', label=f'L{l_star} optimal ({depth_pct:.0f}%)')
    ax1.set_ylabel('Fisher J')
    ax1.legend(fontsize=9)
    ax1.grid(alpha=0.3)

    ax2.plot(depths, probe_auroc_all, 'b-o', ms=4, label='Probe AUROC (5-fold)')
    ax2.plot(depths, [float(scipy_norm.cdf(np.sqrt(J/2))) for J in fisher_j_all],
             'g--', label='Φ(√J/2) bound (GEOM-PROOF)')
    ax2.axhline(0.75, color='orange', ls=':', label='P2 floor (0.75)')
    ax2.axvspan(70, 90, alpha=0.15, color='green')
    ax2.axvline(depth_pct, color='red', ls='--')
    ax2.set_xlabel('Layer Depth (%)')
    ax2.set_ylabel('AUROC')
    ax2.legend(fontsize=9)
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    plot_path = ROOT / "results/plots/layer_sweep_mistral.png"
    plot_path.parent.mkdir(exist_ok=True)
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {plot_path}")


if __name__ == "__main__":
    main()
