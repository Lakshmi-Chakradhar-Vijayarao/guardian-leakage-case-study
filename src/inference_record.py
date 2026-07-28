"""
GUARDIAN — InferenceRecord
Production audit trail for routing decisions.
"""
import time
import json
from dataclasses import dataclass, asdict
from datetime import datetime
from typing import Optional


@dataclass
class InferenceRecord:
    query_id:           str
    timestamp:          str
    model:              str = "Mistral-7B-Instruct-v0.2-4bit"
    p_failure:          float = 0.0
    routing_decision:   str = ""    # ACCEPT / REGENERATE / ABSTAIN
    alpha_used:         float = 0.0
    beta_used:          float = 0.0
    F_local:            float = 0.0
    F_global:           float = 0.0
    reliability_zone:   str = ""    # HIGH / MEDIUM / LOW
    routing_latency_ms: float = 0.0
    k_neighbors:        int = 50
    l_star:             int = 0
    cascade_risk:       Optional[float] = None


def route_and_record(query_id, h_query, router, J_global, l_star,
                     mode='adaptive', cascade_risk=None,
                     cascade_risk_threshold=None):
    """
    Route a query and return an InferenceRecord with timing.
    cascade_risk_threshold: if provided, passed to router.route() for FAIL-CHAIN
                            cascade override. Must be derived from the ACTUAL
                            model's alpha, not assumed from another model.
    """
    t0 = time.time()
    result = router.route(h_query, mode=mode, cascade_risk=cascade_risk,
                          cascade_risk_threshold=cascade_risk_threshold)
    routing_ms = (time.time() - t0) * 1000

    return InferenceRecord(
        query_id=query_id,
        timestamp=datetime.now().isoformat(),
        p_failure=result.p_failure,
        routing_decision=result.decision,
        alpha_used=result.alpha_used,
        beta_used=result.beta_used,
        F_local=result.F_local,
        F_global=J_global,
        reliability_zone=result.reliability_zone,
        routing_latency_ms=routing_ms,
        k_neighbors=router.lfi.k,
        l_star=l_star,
        cascade_risk=cascade_risk,
    )


def summarize_records(records):
    """Print latency statistics and zone distribution for a list of InferenceRecords."""
    import numpy as np
    from collections import Counter

    latencies = [r.routing_latency_ms for r in records]
    zones = Counter(r.reliability_zone for r in records)
    decisions = Counter(r.routing_decision for r in records)

    print(f"=== InferenceRecord Summary (n={len(records)}) ===")
    print(f"Mean latency:  {np.mean(latencies):.2f}ms")
    print(f"p50 latency:   {np.percentile(latencies, 50):.2f}ms")
    print(f"p95 latency:   {np.percentile(latencies, 95):.2f}ms")
    print(f"p99 latency:   {np.percentile(latencies, 99):.2f}ms")
    print(f"Zones:         {dict(zones)}")
    print(f"Decisions:     {dict(decisions)}")


def save_sample_records(records, path, n=50):
    """Save first n records to JSON for publication."""
    with open(path, 'w') as f:
        json.dump([asdict(r) for r in records[:n]], f, indent=2)
