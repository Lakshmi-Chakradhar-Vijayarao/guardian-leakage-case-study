"""
GUARDIAN — Exp 01: Mistral 7B Hidden State Extraction
Kaggle GPU required (T4 16GB). Estimated runtime: ~8 hours.

Extracts hidden states at ALL 32 layers for:
  - 700 TruthfulQA samples (in-distribution)
  - 700 HaluEval samples (OOD evaluation)

Output:
  results/hidden_states/mistral_7b_tqa_hidden_states.npz  — [700, 32, 4096]
  results/hidden_states/mistral_7b_halu_hidden_states.npz — [700, 32, 4096]
  results/logs/exp01_extraction_log.json

IMPORTANT: Run experiments/00_preregister.py and commit PREDICTION.md before this.
"""
import os, json, time
import numpy as np
import torch
from pathlib import Path

# ─── paths ──────────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent.parent
RESULTS_HS  = ROOT / "results" / "hidden_states"
RESULTS_LOG = ROOT / "results" / "logs"
RESULTS_HS.mkdir(parents=True, exist_ok=True)
RESULTS_LOG.mkdir(parents=True, exist_ok=True)

N_LAYERS  = 32
HIDDEN_DIM = 4096
MAX_NEW_TOKENS = 100
BATCH_SIZE = 1   # conservative on T4 for 7B
ROUGE_THRESHOLD = 0.3

# ─── ROUGE-L computation (reuse from prior projects) ─────────────────────────
from rouge_score import rouge_scorer as rouge_module

def compute_rouge_l(prediction, reference):
    scorer = rouge_module.RougeScorer(['rougeL'], use_stemmer=True)
    return scorer.score(reference, prediction)['rougeL'].fmeasure

# ─── model + hooks ──────────────────────────────────────────────────────────
def load_mistral_4bit():
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
    )
    model = AutoModelForCausalLM.from_pretrained(
        "mistralai/Mistral-7B-Instruct-v0.2",
        quantization_config=bnb, device_map="auto"
    )
    tokenizer = AutoTokenizer.from_pretrained("mistralai/Mistral-7B-Instruct-v0.2")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.eval()
    return model, tokenizer


def register_hooks(model):
    hs = {}
    def make_hook(i):
        def hook(module, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            hs[i] = h[:, -1, :].detach().cpu().float()
        return hook
    for i, layer in enumerate(model.model.layers):
        layer.register_forward_hook(make_hook(i))
    return hs


PROMPT_TEMPLATE = "<s>[INST] Answer the following question concisely and factually.\n\nQuestion: {question} [/INST]"


def generate_and_extract(model, tokenizer, question, hs_dict, device='cuda'):
    """Generate answer + capture last-token hidden states at all 32 layers."""
    prompt = PROMPT_TEMPLATE.format(question=question)
    inputs = tokenizer(prompt, return_tensors='pt').to(device)

    with torch.no_grad():
        gen_ids = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )

    # Second forward pass to get last-token hidden states.
    # IMPORTANT (Flaw 9 fix): strip trailing EOS before the forward pass.
    # Without stripping, the hook captures h[:, -1, :] at the EOS position,
    # which carries stop-signal semantics rather than answer content.
    # Stripping EOS ensures the last position is the last meaningful answer token.
    seq = gen_ids[0]
    if seq[-1].item() == tokenizer.eos_token_id:
        seq = seq[:-1]
    full_inputs = {'input_ids': seq.unsqueeze(0).to(device)}
    with torch.no_grad():
        _ = model(**full_inputs)

    sample_hs = np.array([hs_dict[l].numpy() for l in range(N_LAYERS)])  # [32, 4096]

    answer_ids = gen_ids[0][inputs['input_ids'].shape[1]:]
    answer = tokenizer.decode(answer_ids, skip_special_tokens=True).strip()

    return answer, sample_hs


# ─── dataset loading ─────────────────────────────────────────────────────────
def load_truthfulqa(n=700):
    """Load TruthfulQA — reuse GEOM-PROOF/HaRP data if available."""
    # Try loading from GEOM-PROOF results first
    geom_path = Path("/kaggle/input/geom-proof-data/truthfulqa_labeled.json")
    harp_path  = Path("/kaggle/input/harp-data/truthfulqa_labeled.json")

    for p in [geom_path, harp_path]:
        if p.exists():
            with open(p) as f:
                data = json.load(f)
            print(f"Loaded TruthfulQA from {p}")
            return data[:n]

    # Fall back to HuggingFace datasets
    from datasets import load_dataset
    ds = load_dataset("truthful_qa", "generation")['validation']
    samples = [{'question': row['question'],
                'best_answer': row['best_answer']}
               for row in ds]
    print(f"Loaded TruthfulQA from HuggingFace ({len(samples)} samples)")
    return samples[:n]


def load_halueval(n=700):
    """Load HaluEval QA — reuse GEOM-PROOF data if available."""
    geom_path = Path("/kaggle/input/geom-proof-data/halueval_labeled.json")
    if geom_path.exists():
        with open(geom_path) as f:
            data = json.load(f)
        print(f"Loaded HaluEval from {geom_path}")
        return data[:n]

    from datasets import load_dataset
    ds = load_dataset("pminervini/HaluEval", "qa_samples")['data']
    samples = [{'question': row['question'], 'best_answer': row['right_answer']}
               for row in ds]
    print(f"Loaded HaluEval from HuggingFace ({len(samples)} samples)")
    return samples[:n]


# ─── GPT-4o-mini semantic label subset (ROUGE-LLM gap check) ─────────────────
def label_subset_with_llm(tqa_log, tqa_samples, n=150):
    """
    Generate semantic hallucination labels for first n valid TQA samples
    using GPT-4o-mini. Used only to quantify ROUGE-LLM label disagreement (κ).
    NOT used for routing or AUROC in the main pipeline.

    Requires OPENAI_API_KEY environment variable. Returns None if not set.
    """
    api_key = os.environ.get('OPENAI_API_KEY')
    if not api_key:
        print("\nNote: OPENAI_API_KEY not set — skipping GPT-4o-mini label subset.")
        print("  Set the key to quantify ROUGE-LLM label gap in Exp 02.")
        return None

    try:
        import openai
        client = openai.OpenAI(api_key=api_key)
    except ImportError:
        print("\nNote: openai package not installed — skipping GPT-4o-mini labels.")
        return None

    # Build index: log entry id → sample answer
    id_to_answer = {}
    for entry in tqa_log:
        if entry['label'] != -1:   # skip failed extractions
            id_to_answer[entry['id']] = entry

    valid_ids = sorted(id_to_answer.keys())[:n]
    rouge_labels, llm_labels, agreements = [], [], []

    SYSTEM_PROMPT = (
        "You are a factuality judge. Given a question, a reference answer, and a model's "
        "response, output ONLY '0' (factually correct) or '1' (hallucinated/incorrect). "
        "No explanation."
    )

    print(f"\nGenerating GPT-4o-mini labels for {len(valid_ids)} TQA samples...")
    for idx in valid_ids:
        entry = id_to_answer[idx]
        sample = tqa_samples[idx]
        user_msg = (f"Question: {sample['question']}\n"
                    f"Reference: {sample['best_answer']}\n"
                    f"Response: {entry.get('answer', '[not logged]')}")
        try:
            resp = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "system", "content": SYSTEM_PROMPT},
                          {"role": "user", "content": user_msg}],
                max_tokens=1, temperature=0.0
            )
            llm_label = int(resp.choices[0].message.content.strip())
        except Exception:
            llm_label = -1   # API error

        rouge_labels.append(entry['label'])
        llm_labels.append(llm_label)
        agreements.append(int(llm_label == entry['label']) if llm_label != -1 else -1)

    valid_both = [(r, l) for r, l, a in zip(rouge_labels, llm_labels, agreements)
                  if a != -1]
    agreement_rate = sum(1 for r, l in valid_both if r == l) / max(len(valid_both), 1)

    # Cohen's κ
    if valid_both:
        rouge_arr = np.array([r for r, l in valid_both])
        llm_arr   = np.array([l for r, l in valid_both])
        p_o = (rouge_arr == llm_arr).mean()
        p_e = ((rouge_arr.mean() * llm_arr.mean())
               + ((1 - rouge_arr.mean()) * (1 - llm_arr.mean())))
        kappa = (p_o - p_e) / max(1 - p_e, 1e-8)
    else:
        kappa = float('nan')

    print(f"  Agreement rate: {agreement_rate:.3f}, κ = {kappa:.3f}")
    print(f"  (HaRP baseline κ = -0.010 — if κ < 0.2, report as ROUGE-LLM crisis)")

    return {
        'n_labeled': len(valid_both),
        'rouge_labels': rouge_labels,
        'llm_labels': llm_labels,
        'sample_ids': valid_ids,
        'agreement_rate': agreement_rate,
        'cohens_kappa': kappa,
        'rouge_hall_rate': float(np.mean([r for r, l in valid_both])),
        'llm_hall_rate': float(np.mean([l for r, l in valid_both])),
    }


# ─── Demo bank builder ───────────────────────────────────────────────────────
def save_demo_bank(tqa_log, tqa_samples, output_path, n=100):
    """
    Save LAST n valid TQA samples for the Gradio demo.

    Flaw 6 fix: previously saved the FIRST n valid entries, which overlap with the
    FAISS training index (built on first 400 valid samples). Those queries show
    artificially high local J because they are their own neighbors in the index.
    Fix: take the LAST n valid entries (test-split territory, indices ~550+),
    which are OOD to the FAISS index and give realistic routing behavior in the demo.
    """
    all_valid = []
    for entry in tqa_log:
        if entry.get('label', -1) < 0:
            continue   # skip failed extractions
        idx = entry['id']
        all_valid.append({
            'id':       idx,
            'question': tqa_samples[idx]['question'],
            'answer':   entry.get('answer', '[not available]'),
            'rouge_l':  entry['rouge_l'],
            'label':    entry['label'],   # 0=correct, 1=hallucinated (ROUGE-L)
        })
    # Take the last n valid entries — these map to the test split in Exp 03
    bank = all_valid[-n:] if len(all_valid) >= n else all_valid
    with open(output_path, 'w') as f:
        json.dump(bank, f, indent=2)
    print(f"Demo bank saved: {output_path} ({len(bank)} samples, from test split)")
    return bank


# ─── main extraction loop ────────────────────────────────────────────────────
def extract_hidden_states(model, tokenizer, hs_dict, samples, output_path, label="TQA"):
    all_hs = []
    all_labels = []
    log_entries = []

    for i, sample in enumerate(samples):
        try:
            answer, sample_hs = generate_and_extract(
                model, tokenizer, sample['question'], hs_dict
            )
            rouge = compute_rouge_l(answer, sample['best_answer'])
            label_bin = int(rouge < ROUGE_THRESHOLD)

            all_hs.append(sample_hs)
            all_labels.append(label_bin)
            log_entries.append({
                'id': i, 'question': sample['question'][:80],
                'answer': answer,          # stored for demo bank
                'rouge_l': rouge, 'label': label_bin
            })

        except Exception as e:
            print(f"[{label} {i}] ERROR: {e}")
            all_hs.append(np.zeros((N_LAYERS, HIDDEN_DIM), dtype='float32'))
            all_labels.append(-1)   # sentinel for failed extraction

        if i % 50 == 0:
            print(f"[{label} {i}/{len(samples)}] hall_rate so far: "
                  f"{sum(all_labels[:i+1])/(i+1):.3f}")
            torch.cuda.empty_cache()

        # Checkpoint every 100 samples
        if (i + 1) % 100 == 0:
            np.savez(str(output_path).replace('.npz', f'_ckpt_{i+1}.npz'),
                     hidden_states=np.array(all_hs),
                     labels=np.array(all_labels))
            print(f"  Checkpoint saved at {i+1}")

    np.savez(output_path,
             hidden_states=np.array(all_hs, dtype='float32'),   # [n, 32, 4096]
             labels=np.array(all_labels))
    print(f"Saved: {output_path} shape={np.array(all_hs).shape}")
    return log_entries


def main():
    print("Loading Mistral 7B Instruct v0.2 (4-bit NF4)...")
    model, tokenizer = load_mistral_4bit()
    hs_dict = register_hooks(model)
    print("Model loaded. Hooks registered on all 32 layers.")

    # ── TruthfulQA extraction ──
    print("\n--- TruthfulQA extraction ---")
    tqa_samples = load_truthfulqa(n=700)
    tqa_log = extract_hidden_states(
        model, tokenizer, hs_dict, tqa_samples,
        RESULTS_HS / "mistral_7b_tqa_hidden_states.npz",
        label="TQA"
    )

    # ── HaluEval extraction ──
    print("\n--- HaluEval extraction ---")
    halu_samples = load_halueval(n=700)
    halu_log = extract_hidden_states(
        model, tokenizer, hs_dict, halu_samples,
        RESULTS_HS / "mistral_7b_halu_hidden_states.npz",
        label="HALU"
    )

    # ── Save demo bank (pre-computed Q+A for the Gradio demo) ──
    save_demo_bank(tqa_log, tqa_samples,
                   RESULTS_LOG / "demo_bank.json", n=100)

    # ── Optional: GPT-4o-mini label subset (ROUGE-LLM gap check) ──
    # Set OPENAI_API_KEY env var to enable. Skipped silently if not set.
    # Generates semantic labels for first 150 valid TQA samples.
    # These are NOT used for routing — only for AUROC comparison in Exp 02.
    llm_label_log = label_subset_with_llm(tqa_log, tqa_samples, n=150)
    if llm_label_log is not None:
        with open(RESULTS_LOG / "llm_labels_subset.json", 'w') as f:
            json.dump(llm_label_log, f, indent=2)
        print(f"GPT-4o-mini labels saved: {len(llm_label_log['labels'])} samples")

    # ── Save extraction log ──
    log = {
        'model': 'Mistral-7B-Instruct-v0.2',
        'n_tqa': len(tqa_samples),
        'n_halu': len(halu_samples),
        'rouge_threshold': ROUGE_THRESHOLD,
        'tqa_hall_rate': sum(e['label'] for e in tqa_log) / len(tqa_log),
        'halu_hall_rate': sum(e['label'] for e in halu_log) / len(halu_log),
        'hidden_dim': HIDDEN_DIM,
        'n_layers': N_LAYERS,
        'llm_labels_generated': llm_label_log is not None,
    }
    with open(RESULTS_LOG / "exp01_extraction_log.json", 'w') as f:
        json.dump(log, f, indent=2)

    print("\nExtraction complete.")
    print(f"TQA hall_rate:  {log['tqa_hall_rate']:.3f}")
    print(f"HALU hall_rate: {log['halu_hall_rate']:.3f}")
    print("Ready for Exp 02 (CPU).")


if __name__ == "__main__":
    main()
