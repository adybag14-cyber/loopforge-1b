"""Fast KV-cached autoregressive text generator with dynamic test-time loop scaling."""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, Optional

import tiktoken
import torch
import torch.nn.functional as F

from .data import EOT_TOKEN
from .model import ChronoLoopTransformer


@torch.no_grad()
def generate_text(
    model: ChronoLoopTransformer,
    prompt: str,
    max_new_tokens: int = 160,
    temperature: float = 0.7,
    top_p: float = 0.9,
    top_k: int = 50,
    repetition_penalty: float = 1.08,
    n_loops_override: Optional[int] = None,
    on_token: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    enc = tiktoken.get_encoding("gpt2")
    device = next(model.parameters()).device
    prompt_ids = enc.encode_ordinary(prompt) or [EOT_TOKEN]
    prompt_ids = prompt_ids[-(model.cfg.max_seq_len - 16) :]

    model.eval()
    amp_ok = device.type == "cuda"
    t0 = time.perf_counter()

    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_ok):
        logits, past_kvs = model.forward_cached_step(input_ids, past_kvs=None, n_loops_override=n_loops_override)

    generated_ids = []
    seen = list(prompt_ids)
    t_prefill = time.perf_counter() - t0
    t_dec0 = time.perf_counter()

    for _ in range(max_new_tokens):
        step_logits = logits[0].float()
        if repetition_penalty != 1.0 and seen:
            recent = set(seen[-128:])
            for tid in recent:
                if step_logits[tid] > 0:
                    step_logits[tid] /= repetition_penalty
                else:
                    step_logits[tid] *= repetition_penalty

        # Mask padded vocab tokens above 50256
        step_logits[50257:] = -float("inf")

        if temperature <= 1e-4:
            next_id = int(torch.argmax(step_logits).item())
        else:
            step_logits = step_logits / temperature
            if top_k > 0:
                vals, _ = torch.topk(step_logits, min(top_k, step_logits.numel()))
                step_logits[step_logits < vals[-1]] = -float("inf")
            probs = F.softmax(step_logits, dim=-1)
            if 0.0 < top_p < 1.0:
                sorted_p, sorted_idx = torch.sort(probs, descending=True)
                cum_p = torch.cumsum(sorted_p, dim=-1)
                mask = cum_p - sorted_p > top_p
                sorted_p[mask] = 0.0
                sorted_p = sorted_p / sorted_p.sum().clamp_min(1e-8)
                sampled = torch.multinomial(sorted_p, 1)
                next_id = int(sorted_idx[sampled].item())
            else:
                next_id = int(torch.multinomial(probs, 1).item())

        if next_id == EOT_TOKEN:
            break

        generated_ids.append(next_id)
        seen.append(next_id)
        if on_token is not None:
            on_token(enc.decode([next_id]))

        if len(seen) >= model.cfg.max_seq_len:
            break

        next_t = torch.tensor([[next_id]], dtype=torch.long, device=device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_ok):
            logits, past_kvs = model.forward_cached_step(next_t, past_kvs=past_kvs, n_loops_override=n_loops_override)

    t_decode = max(time.perf_counter() - t_dec0, 1e-5)
    completion = enc.decode(generated_ids)
    active_loops = n_loops_override if n_loops_override is not None else model.cfg.n_loops
    return {
        "prompt": prompt,
        "completion": completion,
        "full_text": prompt + completion,
        "prompt_tokens": len(prompt_ids),
        "generated_tokens": len(generated_ids),
        "prefill_ms": round(t_prefill * 1000.0, 1),
        "decode_tok_s": round(len(generated_ids) / t_decode, 1),
        "active_loops": active_loops,
        "effective_layers": model.cfg.n_prelude + active_loops * model.cfg.n_core + model.cfg.n_coda,
    }
