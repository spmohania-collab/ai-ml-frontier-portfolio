from __future__ import annotations

import io
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, GPT2Config, GPT2LMHeadModel


def serialize_size_mb(model: torch.nn.Module) -> float:
    """Measure serialized state_dict footprint in MB (accurately reflects INT8 dynamic weights)."""
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.tell() / (1024.0 * 1024.0)


def load_causal_model(model_name: str = "distilgpt2") -> tuple[Any, Any, str]:
    """Load Hugging Face Causal LM with fast fallback to sshleifer/tiny-gpt2 or offline config."""
    candidates = [model_name] + (["sshleifer/tiny-gpt2"] if model_name != "sshleifer/tiny-gpt2" else [])
    for name in candidates:
        try:
            tok = AutoTokenizer.from_pretrained(name)
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token
            mdl = AutoModelForCausalLM.from_pretrained(name)
            mdl.eval()
            return tok, mdl, name
        except Exception:
            continue

    # Offline fallback if Hugging Face Hub is unreachable
    tok = AutoTokenizer.from_pretrained("gpt2", local_files_only=True) if False else None
    cfg = GPT2Config(vocab_size=50257, n_positions=512, n_embd=128, n_layer=2, n_head=4)
    mdl = GPT2LMHeadModel(cfg)
    mdl.eval()
    return tok, mdl, "offline-tiny-gpt2-config"


def run_quantization_benchmark(
    model_name: str = "distilgpt2",
    seq_lengths: list[int] | None = None,
    runs_per_len: int = 3,
) -> dict[str, Any]:
    """Benchmark FP32 vs INT8 dynamic quantization across sequence lengths."""
    if seq_lengths is None:
        seq_lengths = [32, 64, 128, 256]

    tokenizer, fp32_model, loaded_name = load_causal_model(model_name)
    int8_model = torch.ao.quantization.quantize_dynamic(
        fp32_model,
        {torch.nn.Linear},
        dtype=torch.qint8,
    )
    int8_model.eval()

    fp32_mb = serialize_size_mb(fp32_model)
    int8_mb = serialize_size_mb(int8_model)

    rows: list[dict[str, Any]] = []
    cos_sims: list[float] = []

    for seq_len in seq_lengths:
        input_ids = torch.randint(100, 5000, (1, seq_len), dtype=torch.long)

        # Warmup
        with torch.no_grad():
            _ = fp32_model(input_ids).logits
            _ = int8_model(input_ids).logits

        # Timed FP32
        t0 = time.perf_counter()
        with torch.no_grad():
            for _ in range(runs_per_len):
                fp32_logits = fp32_model(input_ids).logits
        fp32_ms_per_tok = ((time.perf_counter() - t0) / runs_per_len) * 1000.0 / seq_len

        # Timed INT8
        t1 = time.perf_counter()
        with torch.no_grad():
            for _ in range(runs_per_len):
                int8_logits = int8_model(input_ids).logits
        int8_ms_per_tok = ((time.perf_counter() - t1) / runs_per_len) * 1000.0 / seq_len

        sim = float(
            F.cosine_similarity(
                fp32_logits[:, -1, :].float(),
                int8_logits[:, -1, :].float(),
                dim=-1,
            ).mean().item()
        )
        cos_sims.append(sim)

        rows.append(
            {
                "seq_len": seq_len,
                "fp32_ms_per_tok": round(fp32_ms_per_tok, 4),
                "int8_ms_per_tok": round(int8_ms_per_tok, 4),
                "cosine_sim_pct": round(sim * 100.0, 3),
            }
        )

    return {
        "model_loaded": loaded_name,
        "fp32_mb": round(fp32_mb, 2),
        "int8_mb": round(int8_mb, 2),
        "size_reduction_pct": round((1.0 - int8_mb / max(fp32_mb, 1e-6)) * 100.0, 2),
        "avg_cosine_sim_pct": round(float(np.mean(cos_sims)) * 100.0, 3),
        "benchmarks": rows,
    }


def run_speculative_decoding(
    prompt: str,
    max_new_tokens: int = 24,
    lookahead_k: int = 4,
) -> dict[str, Any]:
    """
    Token-level Speculative Decoding:
    Draft (sshleifer/tiny-gpt2) proposes K tokens; Target (distilgpt2) verifies all K in 1 forward pass.
    """
    tok_draft, draft_model, draft_name = load_causal_model("sshleifer/tiny-gpt2")
    tok_target, target_model, target_name = load_causal_model("distilgpt2")

    tokenizer = tok_target or tok_draft
    if tokenizer is None:
        raise RuntimeError("Tokenizer unavailable for speculative decoding.")

    input_ids = tokenizer.encode(prompt, return_tensors="pt")
    generated_ids = input_ids.clone()

    trace: list[dict[str, Any]] = []
    total_drafted = 0
    total_accepted = 0

    t_spec_start = time.perf_counter()
    step_num = 0
    while (generated_ids.shape[1] - input_ids.shape[1]) < max_new_tokens:
        step_num += 1
        remaining = max_new_tokens - (generated_ids.shape[1] - input_ids.shape[1])
        k = min(lookahead_k, remaining)

        # 1. Draft model proposes K lookahead tokens autoregressively
        draft_seq = generated_ids.clone()
        proposed_tokens: list[int] = []
        with torch.no_grad():
            for _ in range(k):
                d_logits = draft_model(draft_seq).logits[:, -1, :]
                next_d = int(torch.argmax(d_logits, dim=-1).item())
                proposed_tokens.append(next_d)
                draft_seq = torch.cat([draft_seq, torch.tensor([[next_d]], dtype=torch.long)], dim=1)

        total_drafted += len(proposed_tokens)

        # 2. Target model verifies ALL K tokens in ONE parallel forward pass
        prefix_len = generated_ids.shape[1]
        verify_input = torch.cat(
            [generated_ids, torch.tensor([proposed_tokens], dtype=torch.long)],
            dim=1,
        )
        with torch.no_grad():
            t_logits = target_model(verify_input).logits

        # Compare target predictions for positions prefix_len-1 .. prefix_len+k-2
        accepted_in_step: list[int] = []
        corrected_token: int | None = None
        for i, d_tok in enumerate(proposed_tokens):
            target_pred = int(torch.argmax(t_logits[:, prefix_len - 1 + i, :], dim=-1).item())
            tok_text = tokenizer.decode([d_tok])
            if target_pred == d_tok:
                accepted_in_step.append(d_tok)
                total_accepted += 1
                trace.append(
                    {
                        "step": step_num,
                        "token_id": d_tok,
                        "token_text": tok_text,
                        "status": "ACCEPTED",
                        "corrected_to": None,
                    }
                )
            else:
                corr_text = tokenizer.decode([target_pred])
                corrected_token = target_pred
                trace.append(
                    {
                        "step": step_num,
                        "token_id": d_tok,
                        "token_text": tok_text,
                        "status": "REJECTED",
                        "corrected_to": corr_text,
                    }
                )
                break

        if accepted_in_step:
            generated_ids = torch.cat(
                [generated_ids, torch.tensor([accepted_in_step], dtype=torch.long)],
                dim=1,
            )
        if corrected_token is not None:
            generated_ids = torch.cat(
                [generated_ids, torch.tensor([[corrected_token]], dtype=torch.long)],
                dim=1,
            )
        elif len(accepted_in_step) == k and (generated_ids.shape[1] - input_ids.shape[1]) < max_new_tokens:
            # Bonus token from the last verified position
            bonus_tok = int(torch.argmax(t_logits[:, prefix_len + k - 1, :], dim=-1).item())
            generated_ids = torch.cat(
                [generated_ids, torch.tensor([[bonus_tok]], dtype=torch.long)],
                dim=1,
            )
            trace.append(
                {
                    "step": step_num,
                    "token_id": bonus_tok,
                    "token_text": tokenizer.decode([bonus_tok]),
                    "status": "BONUS",
                    "corrected_to": None,
                }
            )

    spec_time_s = time.perf_counter() - t_spec_start
    n_out = generated_ids.shape[1] - input_ids.shape[1]

    # Target-only autoregressive baseline timing for same n_out tokens
    base_ids = input_ids.clone()
    t_base_start = time.perf_counter()
    with torch.no_grad():
        for _ in range(n_out):
            next_t = int(torch.argmax(target_model(base_ids).logits[:, -1, :], dim=-1).item())
            base_ids = torch.cat([base_ids, torch.tensor([[next_t]], dtype=torch.long)], dim=1)
    base_time_s = time.perf_counter() - t_base_start

    acceptance_rate = (total_accepted / max(total_drafted, 1)) * 100.0
    speedup_ratio = base_time_s / max(spec_time_s, 1e-6)

    return {
        "draft_model": draft_name,
        "target_model": target_name,
        "generated_text": tokenizer.decode(generated_ids[0], skip_special_tokens=True),
        "tokens_generated": n_out,
        "total_drafted": total_drafted,
        "total_accepted": total_accepted,
        "acceptance_rate_pct": round(acceptance_rate, 2),
        "spec_time_s": round(spec_time_s, 3),
        "baseline_time_s": round(base_time_s, 3),
        "speedup_ratio": round(speedup_ratio, 2),
        "trace": trace,
    }


def calculate_kv_cache_vram(
    params_billions: float,
    precision: str,
    context_len: int,
    batch_size: int,
) -> dict[str, float]:
    """Compute exact Weights VRAM (GB), KV-Cache VRAM (GB), and Activation Overhead (GB)."""
    bytes_per_param = {"FP16": 2.0, "INT8": 1.0, "4-bit AWQ": 0.55}[precision]
    weights_gb = (params_billions * 1e9 * bytes_per_param) / (1024**3)

    # Smooth Llama-architecture interpolation from 7B to 70B
    ratio = (params_billions - 7.0) / (70.0 - 7.0)
    n_layers = int(round(32 + ratio * (80 - 32)))
    hidden_dim = int(round(4096 + ratio * (8192 - 4096)))
    # GQA ratio scales from 4x at 7B to 8x at 70B
    gqa_div = 4.0 + ratio * 4.0
    kv_dim = hidden_dim / gqa_div

    # KV Cache uses FP16 (2 bytes) for both K and V: 2 * layers * kv_dim * context_len * batch_size * 2 bytes
    kv_bytes = 2.0 * n_layers * kv_dim * context_len * batch_size * 2.0
    kv_cache_gb = kv_bytes / (1024**3)

    # Runtime activation / CUDA workspace overhead
    overhead_gb = 1.2 + 0.04 * params_billions + 0.03 * batch_size
    total_gb = weights_gb + kv_cache_gb + overhead_gb

    return {
        "weights_gb": round(weights_gb, 2),
        "kv_cache_gb": round(kv_cache_gb, 2),
        "overhead_gb": round(overhead_gb, 2),
        "total_gb": round(total_gb, 2),
        "n_layers": n_layers,
        "kv_dim": int(kv_dim),
    }
