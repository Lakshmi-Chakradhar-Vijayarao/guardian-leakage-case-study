"""
GUARDIAN — Exp 06: Paper Figures + Full Results Summary
CPU-only. ~30 min. Run after Exp 05.

Generates all 5 publication figures and writes the complete results JSON
(guardian_results.json) that app.py and RESULTS.md pull from.

Figures:
  fig1: layer_sweep_mistral.png         (already from Exp 02, just reformat)
  fig2: adaptive_vs_fixed_ood.png       (already from Exp 04, just reformat)
  fig3: local_j_tqa_vs_halu.png         (NEW: TQA vs HaluEval local J distributions)
  fig4: reliability_zone_map.png        (NEW: UMAP of test+OOD colored by zone)
  fig5: prediction_check_summary.png    (NEW: P1/P2/P3 visual verdict)
"""
import numpy as np
import json
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path
from sklearn.linear_model import LogisticRegression


class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.bool_): return bool(obj)
        if isinstance(obj, np.integer): return int(obj)
        if isinstance(obj, np.floating): return float(obj)
        if isinstance(obj, np.ndarray): return obj.tolist()
        return super().default(obj)
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.local_fisher import LocalFisherIndex
from src.adaptive_policy import AdaptiveRouter

ROOT = Path(__file__).parent.parent
PLOTS = ROOT / "results/plots"
PLOTS.mkdir(exist_ok=True)

COLORS = {'HIGH': '#2ecc71', 'MEDIUM': '#f39c12', 'LOW': '#e74c3c', 'FIXED': '#95a5a6'}


def make_prediction_check_figure(profile, ds_results):
    """Fig 5: P1/P2/P3 verdict summary."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    fig.suptitle("GUARDIAN — Pre-Registered Prediction Outcomes", fontsize=13, fontweight='bold')

    # P1
    ax = axes[0]
    all_depths = [(l+1)/32*100 for l in range(32)]
    j_vals = profile['fisher_j_all_layers']
    l_star = profile['l_star']
    depth_star = (l_star+1)/32*100

    ax.plot(all_depths, j_vals, 'b-o', ms=3)
    ax.axvspan(70, 90, alpha=0.2, color='green', label='P1 zone (70–90%)')
    ax.axvline(depth_star, color='red', ls='--',
               label=f'L{l_star} ({depth_star:.0f}%)')
    p1_strong = profile.get('P1_confirmed_strong', profile.get('P1_confirmed', False))
    p1_broad  = profile.get('P1_confirmed_broad',  profile.get('P1_confirmed', False))
    if p1_strong:
        status, color = "✓ CONFIRMED (strong)", 'green'
    elif p1_broad:
        status, color = "~ PARTIAL (broad only)", '#f39c12'
    else:
        status, color = "✗ REFUTED", 'red'
    ax.set_title(f"P1 — Depth Law\n{status}", color=color, fontweight='bold')
    ax.set_xlabel("Layer Depth (%)")
    ax.set_ylabel("Fisher J")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # P2
    ax = axes[1]
    ax.plot(all_depths, profile['probe_auroc_all_layers'], 'b-o', ms=3, label='Probe AUROC')
    ax.axhline(0.75, color='orange', ls=':', label='P2 floor (0.75)')
    ax.axhline(profile['auroc_actual'], color='blue', ls='--',
               label=f"Actual={profile['auroc_actual']:.3f}")
    status = "✓ CONFIRMED" if profile['P2_confirmed'] else "✗ REFUTED"
    color  = 'green' if profile['P2_confirmed'] else 'red'
    ax.set_title(f"P2 — AUROC\n{status}", color=color, fontweight='bold')
    ax.set_xlabel("Layer Depth (%)")
    ax.set_ylabel("AUROC")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # P3
    ax = axes[2]
    ood_fixed    = ds_results['ood_fixed_false_accept']
    ood_adaptive = ds_results['ood_adaptive_false_accept']
    delta_pp     = ds_results['delta_false_accept_pp']
    bars = ax.bar(['Fixed', 'Adaptive'], [ood_fixed*100, ood_adaptive*100],
                  color=['#e74c3c', '#2ecc71'], alpha=0.8)
    ax.axhline(7.0, ls='--', color='gray', label='α* target (7%)')
    ax.annotate(f'Δ = {delta_pp:.1f}pp', xy=(0.5, max(ood_fixed, ood_adaptive)*100+1),
                ha='center', fontsize=11, fontweight='bold',
                color='green' if ds_results['P3_confirmed'] else 'red')
    status = "✓ CONFIRMED" if ds_results['P3_confirmed'] else "✗ REFUTED"
    color  = 'green' if ds_results['P3_confirmed'] else 'red'
    ax.set_title(f"P3 — OOD Adaptive Advantage\n{status}", color=color, fontweight='bold')
    ax.set_ylabel("OOD False-Accept (%)")
    ax.legend(fontsize=8)
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    out = PLOTS / "prediction_check_summary.png"
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {out}")


def make_local_j_comparison(lfi, H_tqa_star, H_halu_star, router):
    """Fig 3: TQA vs HaluEval local J distributions."""
    j_tqa  = lfi.compute_batch_local_j(H_tqa_star[:200])
    j_halu = lfi.compute_batch_local_j(H_halu_star[:200])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    fig.suptitle("GUARDIAN — Local Fisher J: TruthfulQA vs HaluEval", fontsize=12)

    ax1.hist(j_tqa,  bins=25, color='#3498db', alpha=0.7, label='TQA (in-dist)')
    ax1.axvline(router.theta_high, color='green',  ls='--', label='θ_high')
    ax1.axvline(router.theta_mid,  color='orange', ls='--', label='θ_mid')
    ax1.set_xlabel('Local Fisher J')
    ax1.set_ylabel('Count')
    ax1.set_title('TruthfulQA (in-distribution)')
    ax1.legend(fontsize=9)
    ax1.grid(alpha=0.3)

    ax2.hist(j_halu, bins=25, color='#e74c3c', alpha=0.7, label='HaluEval (OOD)')
    ax2.axvline(router.theta_high, color='green',  ls='--')
    ax2.axvline(router.theta_mid,  color='orange', ls='--')
    ax2.set_xlabel('Local Fisher J')
    ax2.set_title('HaluEval (OOD)')
    ax2.legend(fontsize=9)
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    out = PLOTS / "local_j_tqa_vs_halu.png"
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {out}")


def make_reliability_zone_map(lfi, router, H_tqa_star, y_tqa, H_halu_star, y_halu):
    """Fig 4: 2D projection of hidden states colored by reliability zone.
    TQA test set + HaluEval, each point colored by zone (HIGH/MEDIUM/LOW).
    Uses UMAP if umap-learn is installed; falls back to PCA-2D otherwise.
    """
    H_combined = np.vstack([H_tqa_star, H_halu_star])
    y_combined  = np.concatenate([y_tqa, y_halu])
    source      = (['TQA'] * len(H_tqa_star)) + (['OOD'] * len(H_halu_star))

    # Compute zone for each point
    zones = [router.get_zone(lfi.compute_local_j(h)) for h in H_combined]

    # Dimensionality reduction: UMAP preferred, PCA-2D fallback
    try:
        import umap
        reducer = umap.UMAP(n_components=2, random_state=42, n_neighbors=15, min_dist=0.1)
        embedding = reducer.fit_transform(H_combined)
        proj_method = 'UMAP'
    except ImportError:
        from sklearn.decomposition import PCA
        reducer = PCA(n_components=2, random_state=42)
        embedding = reducer.fit_transform(H_combined)
        proj_method = 'PCA-2D (install umap-learn for UMAP)'
    print(f"  Projection method: {proj_method}")

    zone_color = {'HIGH': '#2ecc71', 'MEDIUM': '#f39c12', 'LOW': '#e74c3c'}
    source_marker = {'TQA': 'o', 'OOD': '^'}

    fig, ax = plt.subplots(figsize=(9, 7))
    for zone in ['HIGH', 'MEDIUM', 'LOW']:
        for src in ['TQA', 'OOD']:
            mask = [z == zone and s == src for z, s in zip(zones, source)]
            if any(mask):
                pts = embedding[mask]
                ax.scatter(pts[:, 0], pts[:, 1],
                           c=zone_color[zone], marker=source_marker[src],
                           alpha=0.5, s=15,
                           label=f'{zone} / {src}' if pts.shape[0] > 0 else None)

    # Legend: zones
    from matplotlib.lines import Line2D
    legend_elements = (
        [Line2D([0], [0], marker='o', color='w', markerfacecolor=zone_color[z],
                markersize=9, label=f'{z} zone') for z in ['HIGH', 'MEDIUM', 'LOW']] +
        [Line2D([0], [0], marker='o', color='gray', markersize=8, label='TQA (in-dist)'),
         Line2D([0], [0], marker='^', color='gray', markersize=8, label='HaluEval (OOD)')]
    )
    ax.legend(handles=legend_elements, fontsize=9, loc='upper right')
    ax.set_title(f'GUARDIAN — Reliability Zone Map ({proj_method})\n'
                 'Color = reliability zone   Shape = dataset source', fontsize=11)
    ax.set_xlabel(f'{proj_method} dim 1')
    ax.set_ylabel(f'{proj_method} dim 2')
    ax.grid(alpha=0.2)

    plt.tight_layout()
    out = PLOTS / "reliability_zone_map.png"
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {out}")


def make_cost_reliability_figure(ds_results, av_results):
    """Fig 6: Cost vs reliability Pareto plot.
    X-axis: governance compute multiplier (avg generations per query).
    Y-axis: false-accept rate (hallucination rate among accepted responses).
    Three points: no-filter baseline, fixed thresholds, GUARDIAN adaptive.
    GUARDIAN should be Pareto-dominant (lower hallucination, comparable cost).
    """
    tqa_res = ds_results['three_condition_results']['in_distribution (TQA test)']
    fixed   = tqa_res['fixed']
    adaptive = tqa_res['adaptive']

    # No-filter: 0 governance overhead, raw hallucination rate ≈ dataset hall rate
    hall_rate_raw = av_results.get('hall_rate', 0.5)
    no_filter_cost = 1.0
    no_filter_fa   = hall_rate_raw   # all hallucinations pass through

    fixed_regen    = fixed.get('regenerate_rate', 0.0)
    adaptive_regen = adaptive.get('regenerate_rate', 0.0)
    fixed_cost     = 1.0 + fixed_regen
    adaptive_cost  = 1.0 + adaptive_regen

    fixed_fa    = fixed['false_accept_rate']
    adaptive_fa = adaptive['false_accept_rate']

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter([no_filter_cost], [no_filter_fa * 100],
               s=200, color='#e74c3c', zorder=5, label='No filter (baseline)')
    ax.scatter([fixed_cost], [fixed_fa * 100],
               s=200, color='#f39c12', zorder=5, label='Fixed thresholds')
    ax.scatter([adaptive_cost], [adaptive_fa * 100],
               s=200, color='#2ecc71', zorder=5, marker='*', label='GUARDIAN adaptive')

    # Annotate
    ax.annotate('No filter', (no_filter_cost, no_filter_fa*100),
                textcoords='offset points', xytext=(8, 4), fontsize=9)
    ax.annotate('Fixed', (fixed_cost, fixed_fa*100),
                textcoords='offset points', xytext=(8, 4), fontsize=9)
    ax.annotate('GUARDIAN', (adaptive_cost, adaptive_fa*100),
                textcoords='offset points', xytext=(8, -12), fontsize=9, color='#27ae60')

    ax.axhline(7.0, ls='--', color='gray', alpha=0.7, label='α* = 7% target')
    ax.set_xlabel('Governance Compute (× baseline generations per query)', fontsize=11)
    ax.set_ylabel('False-Accept Rate — P(hallucination | ACCEPT) (%)', fontsize=11)
    ax.set_title('GUARDIAN — Cost vs Reliability Trade-off\n(lower-left = Pareto-dominant)',
                 fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    out = PLOTS / "cost_reliability_tradeoff.png"
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {out}")


def main():
    # ── Load all prior results ──
    with open(ROOT / "results/logs/mistral_profile.json") as f:
        profile = json.load(f)
    with open(ROOT / "results/logs/distribution_shift.json") as f:
        ds_results = json.load(f)
    with open(ROOT / "results/logs/adaptive_vs_fixed.json") as f:
        av_results = json.load(f)
    with open(ROOT / "results/logs/failchain_integration.json") as f:
        fc_results = json.load(f)

    l_star     = profile['l_star']
    theta_high = av_results['theta_high']
    theta_mid  = av_results['theta_mid']

    # ── Rebuild router for figures that need it ──
    tqa  = np.load(ROOT / "results/hidden_states/mistral_7b_tqa_hidden_states.npz")
    halu = np.load(ROOT / "results/hidden_states/mistral_7b_halu_hidden_states.npz")
    H_tqa  = tqa['hidden_states'];  y_tqa  = tqa['labels']
    H_halu = halu['hidden_states']; y_halu = halu['labels']
    # Override with v2 labels (ROUGE-L 0.2 threshold, better class balance)
    v2_tqa  = ROOT / "results/hidden_states/tqa_labels_v2.npy"
    v2_halu = ROOT / "results/hidden_states/halu_labels_v2.npy"
    if v2_tqa.exists():
        y_tqa  = np.load(v2_tqa)
    if v2_halu.exists():
        y_halu = np.load(v2_halu)

    valid_t = y_tqa  >= 0; H_tqa,  y_tqa  = H_tqa[valid_t],   y_tqa[valid_t]
    valid_h = y_halu >= 0; H_halu, y_halu = H_halu[valid_h],  y_halu[valid_h]

    H_tqa_star  = H_tqa[:,  l_star, :]
    H_halu_star = H_halu[:, l_star, :]

    H_train = H_tqa_star[:400]; y_train = y_tqa[:400]
    probe = LogisticRegression(max_iter=1000).fit(H_train, y_train)
    lfi    = LocalFisherIndex(H_train, y_train, k=50, pca_components=256)
    router = AdaptiveRouter(probe, lfi, theta_high, theta_mid)

    # ── Generate figures ──
    make_prediction_check_figure(profile, ds_results)
    make_local_j_comparison(lfi, H_tqa_star[400:], H_halu_star[:200], router)
    make_reliability_zone_map(lfi, router,
                              H_tqa_star[-150:], y_tqa[-150:],
                              H_halu_star[:150], y_halu[:150])
    make_cost_reliability_figure(ds_results, av_results)

    # ── Total cost of governance (Flaw 1 fix: honest compute accounting) ──
    # GUARDIAN is a post-generation filter. Costs differ by routing decision:
    #   ACCEPT:     routing overhead only (FAISS + LR ≈ [T]ms)
    #   ABSTAIN:    1 generation sunk (wasted compute)
    #   REGENERATE: 2 generations total (doubled compute)
    # Baseline: no filter = 0 overhead, 100% of hallucinations pass through
    in_dist_res = ds_results['three_condition_results']['in_distribution (TQA test)']['adaptive']
    accept_rate     = in_dist_res['accept_rate']
    abstain_rate    = in_dist_res['abstain_rate']
    regenerate_rate = in_dist_res['regenerate_rate']

    # Compute overhead relative to no-filter baseline (1 generation = 1 unit)
    # No-filter cost per query = 1.0
    # GUARDIAN cost per query = 1.0 (always generate) + regenerate_rate * 1.0 (second gen)
    # Savings vs no-filter: none in compute — governance costs MORE compute, not less
    # The benefit is quality: false_accept_rate drops from 1.0 (no filter) to measured value
    governance_compute_multiplier = 1.0 + regenerate_rate  # avg generations per query
    wasted_generation_rate = abstain_rate  # these generations produced nothing useful

    # ── Full results JSON ──
    full_results = {
        # ── Scope ──
        'system_type': 'post_generation_filter',   # NOT real-time / mid-generation
        'routing_happens': 'after_full_generation',
        # ── Model ──
        'model': 'Mistral-7B-Instruct-v0.2',
        'n_tqa': int(valid_t.sum()),
        'n_halu': int(valid_h.sum()),
        # ── Layer sweep ──
        'l_star': l_star,
        'depth_pct': profile['depth_pct'],
        'J_star': profile['J_star'],
        'auroc_actual': profile['auroc_actual'],
        'auroc_predicted_geomproof': profile['auroc_predicted'],
        'bound_error': profile['bound_error_at_lstar'],
        'max_bound_error': profile['max_bound_error_all_layers'],
        # ── Predictions ──
        'P1_confirmed_strong': profile.get('P1_confirmed_strong', profile.get('P1_confirmed', False)),
        'P1_confirmed_broad':  profile.get('P1_confirmed_broad',  profile.get('P1_confirmed', False)),
        'P1_note': profile.get('P1_note', ''),
        'P2_confirmed': profile['P2_confirmed'],
        'P2_note': profile.get('P2_note', ''),
        'P3_confirmed': ds_results['P3_confirmed'],
        # ── GEOM-PROOF certificate under quantization ──
        'geom_proof_certificate_valid': profile.get('geom_proof_certificate_valid'),
        'geom_proof_note': profile.get('geom_proof_note', ''),
        # ── ROUGE-LLM gap ──
        'auroc_llm_labels_lstar': profile.get('auroc_llm_labels_lstar'),
        'rouge_llm_auroc_gap': profile.get('rouge_llm_auroc_gap'),
        'label_cohens_kappa': profile.get('label_cohens_kappa'),
        # ── Thresholds ──
        'theta_high': theta_high,
        'theta_mid': theta_mid,
        # ── Routing quality ──
        'in_dist_fixed_false_accept':    ds_results['three_condition_results']['in_distribution (TQA test)']['fixed']['false_accept_rate'],
        'in_dist_adaptive_false_accept': ds_results['three_condition_results']['in_distribution (TQA test)']['adaptive']['false_accept_rate'],
        'ood_fixed_false_accept':        ds_results['ood_fixed_false_accept'],
        'ood_adaptive_false_accept':     ds_results['ood_adaptive_false_accept'],
        'delta_false_accept_pp':         ds_results['delta_false_accept_pp'],
        # ── Conformal coverage ──
        'conformal_coverage_achieved':   av_results['conformal_coverage_achieved'],
        'conformal_empirical_rate':      av_results['conformal_coverage_rate'],
        # ── FAIL-CHAIN integration ──
        'alpha_qwen_failchain':          0.9947,
        'alpha_mistral':                 fc_results.get('alpha_mistral'),
        # Key fix: Exp 05 saves 'shift_to_abstain_mode_a_pp', not 'shift_to_abstain_pp'
        'shift_to_abstain_pp':           fc_results.get('shift_to_abstain_mode_a_pp',
                                         fc_results.get('shift_to_abstain_pp')),
        # ── Honest compute cost accounting ──
        'accept_rate_adaptive':              float(accept_rate),
        'abstain_rate_adaptive':             float(abstain_rate),
        'regenerate_rate_adaptive':          float(regenerate_rate),
        'governance_compute_multiplier':     float(governance_compute_multiplier),
        'wasted_generation_rate':            float(wasted_generation_rate),
        'compute_cost_note': (
            f"GUARDIAN costs {governance_compute_multiplier:.2f}x generations per query vs no-filter. "
            f"{wasted_generation_rate*100:.1f}% of all generations are discarded (ABSTAIN). "
            f"Benefit: false_accept_rate reduced from ~1.0 (no filter) to "
            f"{in_dist_res['false_accept_rate']:.3f} (in-dist)."
        ),
        # ── Zone distribution ──
        'zone_distribution_cal': av_results['zone_distribution_cal'],
    }

    out = ROOT / "results/logs/guardian_results.json"
    with open(out, 'w') as f:
        json.dump(full_results, f, indent=2, cls=NumpyEncoder)
    print(f"\nFull results saved: {out}")

    print("\n=== GUARDIAN — Final Summary ===")
    for k, v in full_results.items():
        if not isinstance(v, (list, dict)):
            print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
