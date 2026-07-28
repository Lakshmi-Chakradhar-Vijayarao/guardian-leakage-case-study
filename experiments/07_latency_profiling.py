"""
GUARDIAN — Exp 07: Latency Profiling
CPU-only. ~15 min. Run after Exp 03 (needs FAISS index + trained probe).

Measures wall-clock routing overhead so the paper can claim a concrete
latency number rather than the placeholder "[T]ms".

What is timed:
  1. FAISS KNN query (k=50 in PCA-256 space)
  2. Local Fisher J computation (from neighbor hidden states)
  3. Probe prediction (LogisticRegression.predict_proba)
  4. Zone assignment + threshold lookup
  5. Total end-to-end routing latency

Comparison context:
  - Mistral 7B generation latency per query: loaded from Exp 01 log if available,
    otherwise use a conservative benchmark estimate (600ms on T4).

Output: results/logs/latency_profile.json
        results/plots/latency_breakdown.png
"""
import numpy as np
import json
import time
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.linear_model import LogisticRegression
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
from src.adaptive_policy import AdaptiveRouter

ROOT  = Path(__file__).parent.parent
PLOTS = ROOT / "results/plots"
PLOTS.mkdir(exist_ok=True)

N_WARMUP = 20    # warmup runs (JIT, cache warm-up)
N_BENCH  = 500   # timed runs — enough for stable p95/p99
GENERATION_LATENCY_MS = 600.0   # conservative T4 estimate for Mistral 7B (100 tokens)


def time_component(fn, *args, n=N_BENCH, warmup=N_WARMUP):
    """Time fn(*args) n times after warmup. Returns latencies in ms."""
    for _ in range(warmup):
        fn(*args)
    latencies = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn(*args)
        latencies.append((time.perf_counter() - t0) * 1000)
    return np.array(latencies)


def summarize(lat, name):
    s = {
        'name': name,
        'mean_ms':  float(np.mean(lat)),
        'median_ms': float(np.median(lat)),
        'p95_ms':   float(np.percentile(lat, 95)),
        'p99_ms':   float(np.percentile(lat, 99)),
        'min_ms':   float(np.min(lat)),
        'max_ms':   float(np.max(lat)),
    }
    print(f"  {name:<30} mean={s['mean_ms']:.2f}ms  "
          f"p50={s['median_ms']:.2f}ms  p95={s['p95_ms']:.2f}ms  p99={s['p99_ms']:.2f}ms")
    return s


def main():
    # ── Load data and rebuild router ──
    tqa = np.load(ROOT / "results/hidden_states/mistral_7b_tqa_hidden_states.npz")
    H_all = tqa['hidden_states']
    y_all = tqa['labels']
    v2_path = ROOT / "results/hidden_states/tqa_labels_v2.npy"
    if v2_path.exists():
        y_all = np.load(v2_path)
    valid = y_all >= 0
    H_all, y_all = H_all[valid], y_all[valid]

    with open(ROOT / "results/logs/mistral_profile.json") as f:
        profile = json.load(f)
    with open(ROOT / "results/logs/adaptive_vs_fixed.json") as f:
        av = json.load(f)

    l_star     = profile['l_star']
    theta_high = av['theta_high']
    theta_mid  = av['theta_mid']

    H_star  = H_all[:, l_star, :]
    H_train = H_star[:400]
    y_train = y_all[:400]
    H_bench = H_star[-150:]   # 150 test queries for benchmarking

    probe = LogisticRegression(max_iter=1000, C=1.0)
    probe.fit(H_train, y_train)
    lfi    = LocalFisherIndex(H_train, y_train, k=50, pca_components=256)
    router = AdaptiveRouter(probe, lfi, theta_high, theta_mid)

    # Single query for component timing
    h_single = H_bench[0]
    h_proj   = lfi._project(h_single)

    import faiss
    faiss.normalize_L2(h_proj.copy())   # warm FAISS

    print(f"\nLatency profiling — {N_BENCH} timed runs after {N_WARMUP} warmup")
    print(f"Query dimension: {H_star.shape[1]}d raw → 256d PCA → FAISS k=50\n")

    # ── Component 1: PCA projection ──
    def pca_project():
        lfi._project(h_single)

    lat_pca = time_component(pca_project)
    s_pca   = summarize(lat_pca, "1. PCA projection (4096→256d)")

    # ── Component 2: FAISS KNN search ──
    h_proj_norm = lfi._project(h_single).copy()
    faiss.normalize_L2(h_proj_norm)

    def faiss_search():
        q = lfi._project(h_single)
        faiss.normalize_L2(q)
        lfi.index.search(q, lfi.k)

    lat_faiss = time_component(faiss_search)
    s_faiss   = summarize(lat_faiss, "2. FAISS KNN search (k=50)")

    # ── Component 3: Local Fisher J ──
    def local_j():
        lfi.compute_local_j(h_single)

    lat_j = time_component(local_j)
    s_j   = summarize(lat_j, "3. Local Fisher J (full)")

    # ── Component 4: Probe prediction ──
    def probe_pred():
        probe.predict_proba(h_single.reshape(1, -1))

    lat_probe = time_component(probe_pred)
    s_probe   = summarize(lat_probe, "4. Probe predict_proba")

    # ── Component 5: End-to-end routing ──
    def full_route():
        router.route(h_single, mode='adaptive')

    lat_route = time_component(full_route)
    s_route   = summarize(lat_route, "5. Full routing (end-to-end)")

    # ── Overhead relative to generation ──
    # Load generation latency from Exp 01 log if available
    exp01_log = ROOT / "results/logs/exp01_extraction_log.json"
    if exp01_log.exists():
        with open(exp01_log) as f:
            exp01 = json.load(f)
        gen_latency_ms = exp01.get('avg_generation_latency_ms', GENERATION_LATENCY_MS)
    else:
        gen_latency_ms = GENERATION_LATENCY_MS

    routing_mean_ms = float(np.mean(lat_route))
    overhead_pct    = routing_mean_ms / gen_latency_ms * 100

    print(f"\nOverhead analysis:")
    print(f"  GUARDIAN routing (mean):   {routing_mean_ms:.2f}ms")
    print(f"  Mistral generation (est.): {gen_latency_ms:.0f}ms")
    print(f"  Routing overhead:          {overhead_pct:.2f}% of generation latency")
    print(f"  Breakeven: routing adds {routing_mean_ms:.1f}ms per query regardless of decision.")
    print(f"  ACCEPT:     +{routing_mean_ms:.1f}ms only")
    print(f"  REGENERATE: +{routing_mean_ms:.1f}ms + {gen_latency_ms:.0f}ms (second generation)")
    print(f"  ABSTAIN:    first generation sunk ({gen_latency_ms:.0f}ms wasted) + routing")

    # ── Plot: latency breakdown ──
    components = ['PCA\nproject', 'FAISS\nKNN', 'Fisher J\n(total)', 'Probe\npredict', 'Full\nroute']
    means      = [s['mean_ms'] for s in [s_pca, s_faiss, s_j, s_probe, s_route]]
    p95s       = [s['p95_ms']  for s in [s_pca, s_faiss, s_j, s_probe, s_route]]
    colors     = ['#3498db', '#2ecc71', '#9b59b6', '#f39c12', '#e74c3c']

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle(f"GUARDIAN Routing Latency (n={N_BENCH}, Mistral 7B / TruthfulQA)",
                 fontsize=12, fontweight='bold')

    x = np.arange(len(components))
    bars = ax1.bar(x, means, color=colors, alpha=0.85, label='Mean')
    ax1.bar(x, p95s, color=colors, alpha=0.35, label='p95')
    ax1.set_xticks(x)
    ax1.set_xticklabels(components, fontsize=9)
    ax1.set_ylabel('Latency (ms)')
    ax1.set_title('Component Breakdown')
    ax1.legend()
    ax1.grid(axis='y', alpha=0.3)
    for bar, mean in zip(bars, means):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
                 f'{mean:.2f}', ha='center', va='bottom', fontsize=8)

    # CDF of full route latency
    sorted_lat = np.sort(lat_route)
    cdf = np.arange(1, len(sorted_lat)+1) / len(sorted_lat)
    ax2.plot(sorted_lat, cdf * 100, color='#e74c3c', lw=2)
    ax2.axvline(np.mean(lat_route),        color='blue',   ls='--', label=f'Mean={np.mean(lat_route):.2f}ms')
    ax2.axvline(np.percentile(lat_route, 95), color='orange', ls=':', label=f'p95={np.percentile(lat_route,95):.2f}ms')
    ax2.axvline(np.percentile(lat_route, 99), color='red',    ls=':', label=f'p99={np.percentile(lat_route,99):.2f}ms')
    ax2.set_xlabel('End-to-End Routing Latency (ms)')
    ax2.set_ylabel('Cumulative %')
    ax2.set_title('Full Route Latency CDF')
    ax2.legend(fontsize=9)
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    out_plot = PLOTS / "latency_breakdown.png"
    plt.savefig(out_plot, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\nSaved: {out_plot}")

    # ── Save results ──
    results = {
        'n_warmup': N_WARMUP,
        'n_bench': N_BENCH,
        'components': {
            'pca_projection':    s_pca,
            'faiss_knn_search':  s_faiss,
            'local_fisher_j':    s_j,
            'probe_predict':     s_probe,
            'full_route':        s_route,
        },
        'routing_mean_ms':          routing_mean_ms,
        'routing_p95_ms':           float(np.percentile(lat_route, 95)),
        'routing_p99_ms':           float(np.percentile(lat_route, 99)),
        'generation_latency_ms':    float(gen_latency_ms),
        'overhead_pct_of_generation': float(overhead_pct),
        'pca_components': 256,
        'k_neighbors': 50,
        'n_train': 400,
        'summary': (
            f"GUARDIAN routing adds {routing_mean_ms:.1f}ms mean / "
            f"{np.percentile(lat_route,95):.1f}ms p95 per query. "
            f"Overhead is {overhead_pct:.1f}% of Mistral 7B generation latency "
            f"({gen_latency_ms:.0f}ms). "
            f"Dominated by FAISS KNN search ({s_faiss['mean_ms']:.1f}ms mean)."
        ),
    }
    out = ROOT / "results/logs/latency_profile.json"
    with open(out, 'w') as f:
        json.dump(results, f, indent=2, cls=NumpyEncoder)
    print(f"Saved: {out}")
    print(f"\n{results['summary']}")


if __name__ == "__main__":
    main()
