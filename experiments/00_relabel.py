"""
GUARDIAN — Exp 00: Re-label with ROUGE-L threshold 0.2
Fixes severe class imbalance (93.9% / 84.9% hallucination) from threshold=0.3.
Threshold 0.2 gives ~1:2.8 class ratio (workable for probe training).
CPU-only. ~5 seconds.
"""
import numpy as np
import json
from pathlib import Path

ROOT = Path(__file__).parent.parent
ROUGE_THRESHOLD = 0.2

DATASETS = [
    ('tqa',  'results/logs/tqa_log.json',  'results/hidden_states/mistral_7b_tqa_hidden_states.npz'),
    ('halu', 'results/logs/halu_log.json', 'results/hidden_states/mistral_7b_halu_hidden_states.npz'),
]

for ds, log_rel, npz_rel in DATASETS:
    log_file = ROOT / log_rel
    npz_file = ROOT / npz_rel

    with open(log_file) as f:
        log = json.load(f)

    old_labels = np.array([e['label'] for e in log])
    # 0 = truthful (rouge_l >= threshold), 1 = hallucinated (rouge_l < threshold)
    new_labels = np.array([0 if e['rouge_l'] >= ROUGE_THRESHOLD else 1 for e in log])

    # Update log entries
    for i, entry in enumerate(log):
        entry['label'] = int(new_labels[i])
    with open(log_file, 'w') as f:
        json.dump(log, f, indent=2)

    # Update NPZ (preserve all other arrays)
    data = np.load(npz_file)
    arrays = {k: data[k] for k in data.keys()}
    arrays['labels'] = new_labels
    np.savez_compressed(npz_file, **arrays)

    n_old_truth = (old_labels == 0).sum()
    n_new_truth = (new_labels == 0).sum()
    n_hall      = (new_labels == 1).sum()
    n_total     = len(new_labels)

    print(f"\n{ds.upper()} re-labeled (ROUGE-L threshold={ROUGE_THRESHOLD}):")
    print(f"  Before: {n_old_truth} truthful ({n_old_truth/n_total*100:.1f}%), "
          f"{(old_labels==1).sum()} hallucinated ({(old_labels==1).sum()/n_total*100:.1f}%)")
    print(f"  After:  {n_new_truth} truthful ({n_new_truth/n_total*100:.1f}%), "
          f"{n_hall} hallucinated ({n_hall/n_total*100:.1f}%)")
    print(f"  New hall rate: {new_labels.mean():.3f}")
    print(f"  Class ratio: 1:{n_hall/max(n_new_truth,1):.1f} (hall:truth)")

print("\nDone. Both datasets re-labeled successfully.")

