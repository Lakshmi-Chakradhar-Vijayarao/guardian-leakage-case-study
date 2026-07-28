"""
GUARDIAN — Model Loader
Load Mistral 7B Instruct v0.2 in 4-bit NF4 quantization with hidden-state hooks.
"""
import torch
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


MODEL_ID = "mistralai/Mistral-7B-Instruct-v0.2"
N_LAYERS = 32
HIDDEN_DIM = 4096


def load_mistral_4bit():
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config=bnb_config,
        device_map="auto",
    )
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.eval()
    return model, tokenizer


def register_hooks(model):
    """
    Register forward hooks on all 32 transformer layers.
    Returns hidden_states_by_layer dict (updated in-place per forward pass).
    """
    hidden_states_by_layer = {}

    def make_hook(layer_idx):
        def hook(module, input, output):
            if isinstance(output, tuple):
                hidden_states_by_layer[layer_idx] = output[0][:, -1, :].detach().cpu().float()
            else:
                hidden_states_by_layer[layer_idx] = output[:, -1, :].detach().cpu().float()
        return hook

    for i, layer in enumerate(model.model.layers):
        layer.register_forward_hook(make_hook(i))

    return hidden_states_by_layer


def format_prompt(question):
    """Mistral Instruct v0.2 format — required for instruction following."""
    return f"<s>[INST] Answer the following question concisely and factually.\n\nQuestion: {question} [/INST]"


def generate_with_hidden_states(model, tokenizer, question, hidden_states_by_layer,
                                  max_new_tokens=100, device='cuda'):
    """
    Generate a response and return (generated_text, hidden_states_all_layers).
    hidden_states_all_layers: np.array shape [32, 4096]
    """
    prompt = format_prompt(question)
    inputs = tokenizer(prompt, return_tensors='pt').to(device)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            pad_token_id=tokenizer.pad_token_id,
        )

    # Second forward pass to capture last-token hidden states.
    # Flaw 9 fix: strip trailing EOS before the pass — EOS encodes stop-signal
    # semantics, not answer content. Direct token-ID slicing avoids
    # decode→re-encode tokenization drift.
    seq = output_ids[0]
    if seq[-1].item() == tokenizer.eos_token_id:
        seq = seq[:-1]
    full_inputs = {
        'input_ids':      seq.unsqueeze(0).to(device),
        'attention_mask': torch.ones(1, len(seq), dtype=torch.long, device=device),
    }
    with torch.no_grad():
        _ = model(**full_inputs)

    sample_hs = np.array([
        hidden_states_by_layer[l].numpy()
        for l in range(N_LAYERS)
    ])   # [32, 4096]

    generated_text = tokenizer.decode(
        output_ids[0][inputs['input_ids'].shape[1]:],
        skip_special_tokens=True
    ).strip()

    return generated_text, sample_hs
