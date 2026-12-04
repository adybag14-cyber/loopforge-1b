"""ChronoLoopTransformer: Unified Looped & Dense 1B Transformer Architecture.

Key architectural features:
- Prelude -> Recurrent Core (looped K times) -> Coda topology
- Peri-LN (Sandwich Pre + Post RMSNorm) for variance stability across deep loops
- QK-RMSNorm + RoPE + Grouped-Query Attention (GQA) with Flash SDPA
- SwiGLU Feed-Forward Network
- Learned Loop-Step Embeddings, Per-Loop Residual Scales, and Gated Input-Injection Highway
- Test-Time Compute Scaling: override `n_loops` dynamically at inference time (1..16 loops)
- Memory-efficient Checkpointed Chunked Linear Cross-Entropy for 24 GB single-GPU 1B training
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .config import ModelConfig


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Use native PyTorch 2.4+ fused rms_norm kernel when available
        if hasattr(F, "rms_norm"):
            return F.rms_norm(x, (x.shape[-1],), self.weight, self.eps)
        in_dtype = x.dtype
        x_f = x.float()
        x_f = x_f * torch.rsqrt(x_f.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x_f * self.weight.float()).to(in_dtype)


def _build_rope_cache(seq_len: int, head_dim: int, theta: float, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    t = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)  # [T, head_dim/2]
    return torch.cos(freqs), torch.sin(freqs)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # Contiguous half-split RoPE (2x faster memory access than strided 0::2/1::2)
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    c = cos.to(x.dtype)
    s = sin.to(x.dtype)
    return torch.cat((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1)


def _repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return x
    B, n_kv, T, hd = x.shape
    return x[:, :, None, :, :].expand(B, n_kv, n_rep, T, hd).reshape(B, n_kv * n_rep, T, hd)


class GQAAttention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.n_rep = cfg.n_heads // cfg.n_kv_heads
        self.head_dim = cfg.head_dim
        self.qk_norm = cfg.qk_norm
        self.gated_attn_mode = getattr(cfg, "gated_attn_mode", "none")

        self.q_proj = nn.Linear(cfg.d_model, cfg.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.n_heads * self.head_dim, cfg.d_model, bias=False)

        if self.gated_attn_mode == "head":
            self.g_proj = nn.Linear(cfg.d_model, cfg.n_heads, bias=False)
        elif self.gated_attn_mode == "element":
            self.g_proj = nn.Linear(cfg.d_model, cfg.n_heads * self.head_dim, bias=False)
        else:
            self.g_proj = None

        if self.qk_norm:
            self.q_norm = RMSNorm(self.head_dim, cfg.norm_eps)
            self.k_norm = RMSNorm(self.head_dim, cfg.norm_eps)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        v0: Optional[torch.Tensor] = None,
        v_res_alpha: Optional[torch.Tensor] = None,
        lora_o_a: Optional[torch.Tensor] = None,
        lora_o_b: Optional[torch.Tensor] = None,
        lora_scale: float = 1.0,
        return_v: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]], Optional[torch.Tensor]]:
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        if self.qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)

        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)

        v_raw = v if return_v else None
        if v0 is not None and v_res_alpha is not None:
            av = v_res_alpha.to(v.dtype)
            v = (1.0 - av) * v + av * v0

        new_cache = None
        if kv_cache is not None:
            prev_k, prev_v = kv_cache
            k = torch.cat([prev_k, k], dim=2)
            v = torch.cat([prev_v, v], dim=2)
            new_cache = (k, v)

        k_exp = _repeat_kv(k, self.n_rep)
        v_exp = _repeat_kv(v, self.n_rep)

        is_causal = kv_cache is None and T > 1
        out = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=is_causal)
        out = out.transpose(1, 2)
        if self.g_proj is not None:
            gate = (2.0 * torch.sigmoid(self.g_proj(x))).to(out.dtype)
            if self.gated_attn_mode == "head":
                out = (out * gate.unsqueeze(-1)).contiguous().view(B, T, self.n_heads * self.head_dim)
            else:
                out = out.contiguous().view(B, T, self.n_heads * self.head_dim) * gate
        else:
            out = out.contiguous().view(B, T, self.n_heads * self.head_dim)

        y = self.o_proj(out)
        if lora_o_a is not None and lora_o_b is not None:
            y = y + F.linear(F.linear(out, lora_o_a), lora_o_b) * lora_scale
        return y, new_cache, v_raw


class SwiGLUMLP(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.up_proj = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.down_proj = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        lora_d_a: Optional[torch.Tensor] = None,
        lora_d_b: Optional[torch.Tensor] = None,
        lora_scale: float = 1.0,
    ) -> torch.Tensor:
        h = F.silu(self.gate_proj(x)) * self.up_proj(x)
        y = self.down_proj(h)
        if lora_d_a is not None and lora_d_b is not None:
            y = y + F.linear(F.linear(h, lora_d_a), lora_d_b) * lora_scale
        return y


class ChronoBlock(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.peri_ln = cfg.peri_ln
        self.attn_pre_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.attn = GQAAttention(cfg)
        self.attn_post_norm = RMSNorm(cfg.d_model, cfg.norm_eps) if cfg.peri_ln else nn.Identity()

        self.mlp_pre_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.mlp = SwiGLUMLP(cfg)
        self.mlp_post_norm = RMSNorm(cfg.d_model, cfg.norm_eps) if cfg.peri_ln else nn.Identity()

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_scale: Optional[torch.Tensor] = None,
        mlp_scale: Optional[torch.Tensor] = None,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        v0: Optional[torch.Tensor] = None,
        v_res_alpha: Optional[torch.Tensor] = None,
        lora_o_a: Optional[torch.Tensor] = None,
        lora_o_b: Optional[torch.Tensor] = None,
        lora_d_a: Optional[torch.Tensor] = None,
        lora_d_b: Optional[torch.Tensor] = None,
        lora_scale: float = 1.0,
        return_v: bool = False,
    ):
        a_out, new_cache, v_raw = self.attn(
            self.attn_pre_norm(x),
            cos,
            sin,
            kv_cache=kv_cache,
            v0=v0,
            v_res_alpha=v_res_alpha,
            lora_o_a=lora_o_a,
            lora_o_b=lora_o_b,
            lora_scale=lora_scale,
            return_v=return_v,
        )
        a_out = self.attn_post_norm(a_out)
        x = x + (a_out * attn_scale if attn_scale is not None else a_out)

        m_out = self.mlp_post_norm(
            self.mlp(self.mlp_pre_norm(x), lora_d_a=lora_d_a, lora_d_b=lora_d_b, lora_scale=lora_scale)
        )
        x = x + (m_out * mlp_scale if mlp_scale is not None else m_out)
        if return_v:
            return x, new_cache, v_raw
        return x, new_cache


def _chunked_linear_ce_fn(h_chunk: torch.Tensor, weight: torch.Tensor, y_chunk: torch.Tensor) -> torch.Tensor:
    logits = F.linear(h_chunk, weight)
    return F.cross_entropy(logits.float(), y_chunk, reduction="sum")


def _linear_ce_mean_fn(h_flat: torch.Tensor, weight: torch.Tensor, y_flat: torch.Tensor) -> torch.Tensor:
    logits = F.linear(h_flat, weight)
    return F.cross_entropy(logits.float(), y_flat)


def _chunked_factorized_ce_fn(
    h_chunk: torch.Tensor, out_proj_w: torch.Tensor, wte_w: torch.Tensor, y_chunk: torch.Tensor
) -> torch.Tensor:
    logits = F.linear(F.linear(h_chunk, out_proj_w), wte_w)
    return F.cross_entropy(logits.float(), y_chunk, reduction="sum")


def _factorized_ce_mean_fn(
    h_flat: torch.Tensor, out_proj_w: torch.Tensor, wte_w: torch.Tensor, y_flat: torch.Tensor
) -> torch.Tensor:
    logits = F.linear(F.linear(h_flat, out_proj_w), wte_w)
    return F.cross_entropy(logits.float(), y_flat)


def _ortho_inject_impl(
    s: torch.Tensor,
    h_anchor: torch.Tensor,
    decay_logit: torch.Tensor,
    gamma_logit: torch.Tensor,
    norm_w: torch.Tensor,
    norm_eps: float,
) -> torch.Tensor:
    """Fused Orthogonal Input Injection: RMSNorm(Q_q(Lambda * s) + gamma * q)."""
    lam = torch.sigmoid(decay_logit).to(s.dtype)
    v = s * lam
    v_f = v.float()
    q_f = h_anchor.float()
    proj = (v_f * q_f).sum(dim=-1, keepdim=True) / (q_f.pow(2).sum(dim=-1, keepdim=True) + 1e-6)
    gamma = torch.sigmoid(gamma_logit).float()
    out = (v_f - proj * q_f + gamma * q_f).to(s.dtype)
    return F.rms_norm(out, (out.shape[-1],), norm_w.to(out.dtype), norm_eps)


class ChronoLoopTransformer(nn.Module):
    """Unified Dense & Depth-Recurrent Looped Transformer (330M×3, 200M×5, 1B Dense, or custom)."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        e_dim = cfg.emb_dim if cfg.emb_dim > 0 else cfg.d_model
        self.wte = nn.Embedding(cfg.vocab_size, e_dim)
        if cfg.emb_dim > 0:
            self.emb_in_proj = nn.Linear(e_dim, cfg.d_model, bias=False)
            self.emb_out_proj = nn.Linear(cfg.d_model, e_dim, bias=False)
        else:
            self.emb_in_proj = None
            self.emb_out_proj = None
        self.emb_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.prelude = nn.ModuleList([ChronoBlock(cfg) for _ in range(cfg.n_prelude)])
        self.core = nn.ModuleList([ChronoBlock(cfg) for _ in range(cfg.n_core)])
        self.coda = nn.ModuleList([ChronoBlock(cfg) for _ in range(cfg.n_coda)])
        self.final_norm = RMSNorm(cfg.d_model, cfg.norm_eps)

        if cfg.tie_embeddings:
            self.lm_head = None
        else:
            self.lm_head = nn.Linear(e_dim, cfg.vocab_size, bias=False)

        # Depth-recurrence conditioning modules (only for looped models)
        self.loop_lora_scale = 1.0 / math.sqrt(max(cfg.loop_lora_rank, 1))
        if cfg.n_loops > 1:
            if cfg.use_loop_embed:
                self.loop_emb = nn.Parameter(torch.randn(cfg.n_loops, 1, 1, cfg.d_model) * 0.02)
                init_scale = 1.0 / math.sqrt(max(cfg.effective_layers, 1))
                self.loop_attn_scales = nn.Parameter(torch.full((cfg.n_loops, cfg.n_core), init_scale))
                self.loop_mlp_scales = nn.Parameter(torch.full((cfg.n_loops, cfg.n_core), init_scale))
            if cfg.use_input_injection:
                self.loop_inj_norms = nn.ModuleList([RMSNorm(cfg.d_model, cfg.norm_eps) for _ in range(cfg.n_loops)])
                self.loop_inj_gates = nn.Parameter(torch.full((cfg.n_loops,), 0.0 if cfg.ortho_input_injection else -1.0))
                if cfg.ortho_input_injection:
                    # Per-channel contractive carryover Lambda_k = sigmoid(loop_ortho_decay[k]) in (0, 1)
                    self.loop_ortho_decay = nn.Parameter(torch.full((cfg.n_loops, cfg.d_model), 1.0))
            if cfg.use_loop_attnres:
                # Kimi / Moonshot Attention Residuals over loop states [h_0 .. h_k] + final readout
                self.loop_attnres_q = nn.Parameter(torch.zeros(cfg.n_loops, cfg.d_model))
                self.readout_attnres_q = nn.Parameter(torch.zeros(cfg.d_model))
                self.loop_attnres_key_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
                self.loop_attnres_recency_bias = nn.Parameter(torch.tensor(0.0))
                self.readout_attnres_recency_bias = nn.Parameter(torch.tensor(0.0))
            if cfg.loop_lora_rank > 0:
                r = cfg.loop_lora_rank
                self.loop_lora_o_a = nn.Parameter(torch.empty(cfg.n_loops, cfg.n_core, r, cfg.d_model))
                self.loop_lora_o_b = nn.Parameter(torch.zeros(cfg.n_loops, cfg.n_core, cfg.d_model, r))
                self.loop_lora_d_a = nn.Parameter(torch.empty(cfg.n_loops, cfg.n_core, r, cfg.d_ff))
                self.loop_lora_d_b = nn.Parameter(torch.zeros(cfg.n_loops, cfg.n_core, cfg.d_model, r))
            if cfg.use_exit_gate:
                self.exit_gate = nn.Linear(cfg.d_model, 1, bias=True)
        if cfg.use_value_residual:
            self.v_res_logits = nn.Parameter(torch.full((max(cfg.effective_layers, 32),), -2.0))

        self.register_buffer("rope_cos", torch.empty(0), persistent=False)
        self.register_buffer("rope_sin", torch.empty(0), persistent=False)
        self._ce_mean_fn = _linear_ce_mean_fn
        self._ce_chunk_fn = _chunked_linear_ce_fn
        self._fce_mean_fn = _factorized_ce_mean_fn
        self._fce_chunk_fn = _chunked_factorized_ce_fn
        self._ortho_fn = _ortho_inject_impl
        self._init_weights()

    def enable_compiled_ce(self, mode: str = "max-autotune-no-cudagraphs") -> None:
        """Compile lm_head linear + cross-entropy and fused OrthoInj into Triton kernels."""
        try:
            self._ce_mean_fn = torch.compile(_linear_ce_mean_fn, mode=mode)
            self._ce_chunk_fn = torch.compile(_chunked_linear_ce_fn, mode=mode)
            self._fce_mean_fn = torch.compile(_factorized_ce_mean_fn, mode=mode)
            self._fce_chunk_fn = torch.compile(_chunked_factorized_ce_fn, mode=mode)
            self._ortho_fn = torch.compile(_ortho_inject_impl, mode="default")
        except Exception:
            self._ce_mean_fn = _linear_ce_mean_fn
            self._ce_chunk_fn = _chunked_linear_ce_fn
            self._fce_mean_fn = _factorized_ce_mean_fn
            self._fce_chunk_fn = _chunked_factorized_ce_fn
            self._ortho_fn = _ortho_inject_impl

    def _init_weights(self) -> None:
        d = self.cfg.d_model
        std = 0.02
        out_std = std / math.sqrt(2.0 * max(self.cfg.effective_layers, 1))
        nn.init.normal_(self.wte.weight, mean=0.0, std=std)
        if self.emb_in_proj is not None:
            nn.init.normal_(self.emb_in_proj.weight, mean=0.0, std=1.0 / math.sqrt(self.emb_in_proj.in_features))
            nn.init.normal_(self.emb_out_proj.weight, mean=0.0, std=1.0 / math.sqrt(d))
        if self.lm_head is not None:
            nn.init.normal_(self.lm_head.weight, mean=0.0, std=std)

        for block in list(self.prelude) + list(self.core) + list(self.coda):
            nn.init.normal_(block.attn.q_proj.weight, mean=0.0, std=std)
            nn.init.normal_(block.attn.k_proj.weight, mean=0.0, std=std)
            nn.init.normal_(block.attn.v_proj.weight, mean=0.0, std=std)
            nn.init.normal_(block.attn.o_proj.weight, mean=0.0, std=out_std)
            if block.attn.g_proj is not None:
                nn.init.zeros_(block.attn.g_proj.weight)  # 2 * sigmoid(0) = 1.0 exact identity at init
            nn.init.normal_(block.mlp.gate_proj.weight, mean=0.0, std=std)
            nn.init.normal_(block.mlp.up_proj.weight, mean=0.0, std=std)
            nn.init.normal_(block.mlp.down_proj.weight, mean=0.0, std=out_std)
            # Scale Peri-LN post-norms for dense blocks so residual stream starts O(1)
            if self.cfg.peri_ln and self.cfg.n_loops == 1:
                init_p = 1.0 / math.sqrt(2.0 * max(self.cfg.effective_layers, 1))
                nn.init.constant_(block.attn_post_norm.weight, init_p)
                nn.init.constant_(block.mlp_post_norm.weight, init_p)

        if self.cfg.n_loops > 1 and self.cfg.loop_lora_rank > 0:
            nn.init.normal_(self.loop_lora_o_a, mean=0.0, std=1.0 / math.sqrt(d))
            nn.init.zeros_(self.loop_lora_o_b)
            nn.init.normal_(self.loop_lora_d_a, mean=0.0, std=1.0 / math.sqrt(self.cfg.d_ff))
            nn.init.zeros_(self.loop_lora_d_b)
        if self.cfg.n_loops > 1 and self.cfg.use_exit_gate:
            nn.init.zeros_(self.exit_gate.weight)
            nn.init.constant_(self.exit_gate.bias, -1.5)

    def apply_graft_zero_init(self, loaded_keys: set[str]) -> None:
        """Identity-initialize newly added v2.2 modules when warm-starting from an older checkpoint."""
        with torch.no_grad():
            if self.cfg.use_loop_attnres:
                if "loop_attnres_recency_bias" not in loaded_keys:
                    self.loop_attnres_recency_bias.fill_(6.0)
                if "readout_attnres_recency_bias" not in loaded_keys:
                    self.readout_attnres_recency_bias.fill_(6.0)
            if self.cfg.use_value_residual and "v_res_logits" not in loaded_keys:
                self.v_res_logits.fill_(-8.0)

    def _ortho_inject(
        self,
        s: torch.Tensor,
        h_anchor: torch.Tensor,
        decay_logit: torch.Tensor,
        gamma_logit: torch.Tensor,
        norm_mod: RMSNorm,
    ) -> torch.Tensor:
        """Orthogonal Input Injection: Q_q(Lambda * s) + gamma * q (arXiv:2610.06833)."""
        return self._ortho_fn(s, h_anchor, decay_logit, gamma_logit, norm_mod.weight, norm_mod.eps)

    def _loop_attnres(
        self,
        states: List[torch.Tensor],
        normed_keys: List[torch.Tensor],
        query: torch.Tensor,
        recency_bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Fast Loop-Depth Attention Residuals over pre-normed loop states [h_0..h_k] (zero redundant RMSNorms)."""
        inv_sqrt_d = self.cfg.d_model ** -0.5
        q_scaled = (query * inv_sqrt_d).to(normed_keys[0].dtype)
        score_list = [F.linear(k_j, q_scaled.unsqueeze(0)).squeeze(-1).float() for k_j in normed_keys]
        if recency_bias is not None:
            score_list[-1] = score_list[-1] + recency_bias.float()
        weights = torch.softmax(torch.stack(score_list, dim=0), dim=0).to(states[0].dtype)  # (M, B, T)
        out = states[0] * weights[0].unsqueeze(-1)
        for j in range(1, len(states)):
            out = out + states[j] * weights[j].unsqueeze(-1)
        return out

    def _get_rope(self, seq_len: int, offset: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        need = offset + seq_len
        if self.rope_cos.numel() == 0 or self.rope_cos.shape[0] < need or self.rope_cos.device != device:
            cap = max(need, self.cfg.max_seq_len)
            cos, sin = _build_rope_cache(cap, self.cfg.head_dim, self.cfg.rope_theta, device)
            self.rope_cos = cos
            self.rope_sin = sin
        cos = self.rope_cos[offset : offset + seq_len].unsqueeze(0).unsqueeze(0)
        sin = self.rope_sin[offset : offset + seq_len].unsqueeze(0).unsqueeze(0)
        return cos, sin

    def count_parameters(self) -> Dict[str, Any]:
        unique = sum(p.numel() for p in self.parameters())
        core_p = sum(p.numel() for p in self.core.parameters())
        effective = unique + core_p * max(0, self.cfg.n_loops - 1)
        return {
            "unique_params": int(unique),
            "unique_params_m": round(unique / 1e6, 2),
            "effective_params": int(effective),
            "effective_params_m": round(effective / 1e6, 2),
            "unique_layers": self.cfg.unique_layers,
            "effective_layers": self.cfg.effective_layers,
            "n_loops": self.cfg.n_loops,
        }

    def _run_block(
        self,
        block: ChronoBlock,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_scale: Optional[torch.Tensor] = None,
        mlp_scale: Optional[torch.Tensor] = None,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        v0: Optional[torch.Tensor] = None,
        v_res_alpha: Optional[torch.Tensor] = None,
        lora_o_a: Optional[torch.Tensor] = None,
        lora_o_b: Optional[torch.Tensor] = None,
        lora_d_a: Optional[torch.Tensor] = None,
        lora_d_b: Optional[torch.Tensor] = None,
        return_v: bool = False,
    ):
        if self.training and self.cfg.grad_checkpointing and kv_cache is None and not return_v:
            def _fn(h, a_s, m_s, _v0, _va, _oa, _ob, _da, _db):
                out, _ = block(
                    h, cos, sin, attn_scale=a_s, mlp_scale=m_s, kv_cache=None,
                    v0=_v0, v_res_alpha=_va, lora_o_a=_oa, lora_o_b=_ob,
                    lora_d_a=_da, lora_d_b=_db, lora_scale=self.loop_lora_scale, return_v=False,
                )
                return out
            out = checkpoint(
                _fn, x, attn_scale, mlp_scale, v0, v_res_alpha, lora_o_a, lora_o_b, lora_d_a, lora_d_b,
                use_reentrant=False,
            )
            return out, None
        return block(
            x,
            cos,
            sin,
            attn_scale=attn_scale,
            mlp_scale=mlp_scale,
            kv_cache=kv_cache,
            v0=v0,
            v_res_alpha=v_res_alpha,
            lora_o_a=lora_o_a,
            lora_o_b=lora_o_b,
            lora_d_a=lora_d_a,
            lora_d_b=lora_d_b,
            lora_scale=self.loop_lora_scale,
            return_v=return_v,
        )

    def _lm_weight(self) -> torch.Tensor:
        return self.wte.weight if self.lm_head is None else self.lm_head.weight

    def _embed_tokens(self, input_ids: torch.Tensor) -> torch.Tensor:
        h = self.wte(input_ids)
        if self.emb_in_proj is not None:
            h = self.emb_in_proj(h)
        return self.emb_norm(h)

    def _project_logits(self, h: torch.Tensor) -> torch.Tensor:
        if self.emb_out_proj is not None:
            h = self.emb_out_proj(h)
        return F.linear(h, self._lm_weight())

    def compute_chunked_loss(self, h: torch.Tensor, targets: torch.Tensor, chunk_size: int = 1024) -> torch.Tensor:
        h_flat = h.reshape(-1, h.shape[-1])
        y_flat = targets.reshape(-1)
        weight = self._lm_weight()
        n = h_flat.shape[0]
        if self.emb_out_proj is not None:
            out_w = self.emb_out_proj.weight
            if n <= chunk_size:
                return self._fce_mean_fn(h_flat, out_w, weight, y_flat)
            loss_sum = torch.zeros((), device=h.device, dtype=torch.float32)
            for i in range(0, n, chunk_size):
                hc = h_flat[i : i + chunk_size]
                yc = y_flat[i : i + chunk_size]
                if self.training:
                    loss_sum = loss_sum + checkpoint(self._fce_chunk_fn, hc, out_w, weight, yc, use_reentrant=False)
                else:
                    loss_sum = loss_sum + self._fce_chunk_fn(hc, out_w, weight, yc)
            return loss_sum / n

        if n <= chunk_size:
            return self._ce_mean_fn(h_flat, weight, y_flat)

        loss_sum = torch.zeros((), device=h.device, dtype=torch.float32)
        for i in range(0, n, chunk_size):
            hc = h_flat[i : i + chunk_size]
            yc = y_flat[i : i + chunk_size]
            if self.training:
                loss_sum = loss_sum + checkpoint(self._ce_chunk_fn, hc, weight, yc, use_reentrant=False)
            else:
                loss_sum = loss_sum + self._ce_chunk_fn(hc, weight, yc)
        return loss_sum / n

    def _run_coda_prefix(
        self,
        h_p: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        v0: Optional[torch.Tensor],
        coda_vlayer_start: int,
    ) -> torch.Tensor:
        T_p = h_p.shape[1]
        cos_p = cos[:, :, :T_p, :]
        sin_p = sin[:, :, :T_p, :]
        v0_p = v0[:, :, :T_p, :] if v0 is not None else None
        vl = coda_vlayer_start
        for blk in self.coda:
            va = torch.sigmoid(self.v_res_logits[min(vl, self.v_res_logits.numel() - 1)]) if (self.cfg.use_value_residual and v0_p is not None) else None
            h_p, _ = self._run_block(blk, h_p, cos_p, sin_p, v0=v0_p, v_res_alpha=va)
            vl += 1
        return self.final_norm(h_p)

    def _per_token_ce(self, h: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Per-token cross-entropy (B, T) in FP32 for Ouro exit-gate weighting."""
        B, T, _ = h.shape
        logits = self._project_logits(h).float()
        return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="none").view(B, T)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        n_loops_override: Optional[int] = None,
        past_kvs: Optional[List[Optional[Tuple[torch.Tensor, torch.Tensor]]]] = None,
        use_cache: bool = False,
        chunk_size: int = 1024,
        return_loop_metrics: bool = False,
        aux_loop_loss_weight: float = 0.0,
        aux_loop_tokens: int = 256,
        ouro_entropy_beta: float = 0.01,
    ) -> Dict[str, Any]:
        B, T = input_ids.shape
        offset = 0
        if past_kvs is not None and len(past_kvs) > 0 and past_kvs[0] is not None:
            offset = past_kvs[0][0].shape[2]

        cos, sin = self._get_rope(T, offset, input_ids.device)
        h = self._embed_tokens(input_ids)

        active_loops = n_loops_override if n_loops_override is not None else self.cfg.n_loops
        new_kvs: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = [] if use_cache else None
        vlayer = 0
        v0: Optional[torch.Tensor] = None

        # 1. Prelude blocks
        for blk in self.prelude:
            kv = past_kvs[vlayer] if past_kvs is not None else None
            need_v0 = self.cfg.use_value_residual and v0 is None
            va = torch.sigmoid(self.v_res_logits[min(vlayer, self.v_res_logits.numel() - 1)]) if (self.cfg.use_value_residual and v0 is not None) else None
            res = self._run_block(blk, h, cos, sin, kv_cache=kv, v0=v0, v_res_alpha=va, return_v=need_v0)
            if need_v0:
                h, nkv, v0 = res
            else:
                h, nkv = res
            if use_cache:
                new_kvs.append(nkv)
            vlayer += 1

        h_anchor = h  # Anchor representation for input-injection / OrthoInj
        use_ar = self.cfg.n_loops > 1 and self.cfg.use_loop_attnres
        loop_states: List[torch.Tensor] = [h_anchor] if use_ar else []
        loop_keys: List[torch.Tensor] = [self.loop_attnres_key_norm(h_anchor)] if use_ar else []
        loop_deltas: List[float] = []
        aux_losses: List[torch.Tensor] = []
        ouro_hazards: List[torch.Tensor] = []
        ouro_step_ces: List[torch.Tensor] = []

        use_aux = targets is not None and aux_loop_loss_weight > 0.0 and active_loops > 1
        T_aux = min(T, max(16, aux_loop_tokens))
        coda_vlayer_start = self.cfg.n_prelude + self.cfg.n_core * active_loops
        # When not using Ouro exit gate, supervise up to 2 intermediate depths (midpoint & K-1) for low overhead
        aux_loop_indices = {active_loops - 2, max(0, (active_loops // 2) - 1)} if (use_aux and not self.cfg.use_exit_gate) else set()

        # 2. Recurrent Core executed `active_loops` times
        for k in range(active_loops):
            h_prev = h.detach() if return_loop_metrics else None
            k_idx = min(k, max(self.cfg.n_loops - 1, 0))

            if self.cfg.n_loops > 1:
                if k > 0:
                    if use_ar:
                        h = self._loop_attnres(loop_states, loop_keys, self.loop_attnres_q[k_idx], self.loop_attnres_recency_bias)
                    if self.cfg.use_input_injection:
                        if self.cfg.ortho_input_injection:
                            h = self._ortho_inject(
                                h,
                                h_anchor,
                                self.loop_ortho_decay[k_idx],
                                self.loop_inj_gates[k_idx],
                                self.loop_inj_norms[k_idx],
                            )
                        else:
                            alpha = torch.sigmoid(self.loop_inj_gates[k_idx]).to(h.dtype)
                            h = self.loop_inj_norms[k_idx](h + alpha * h_anchor)
                if self.cfg.use_loop_embed:
                    h = h + self.loop_emb[k_idx].to(h.dtype)

            for l_idx, blk in enumerate(self.core):
                kv = past_kvs[vlayer] if past_kvs is not None else None
                if self.cfg.n_loops > 1 and self.cfg.use_loop_embed:
                    a_s = self.loop_attn_scales[k_idx, l_idx].to(h.dtype)
                    m_s = self.loop_mlp_scales[k_idx, l_idx].to(h.dtype)
                else:
                    a_s = None
                    m_s = None
                if self.cfg.n_loops > 1 and self.cfg.loop_lora_rank > 0:
                    oa = self.loop_lora_o_a[k_idx, l_idx].to(h.dtype)
                    ob = self.loop_lora_o_b[k_idx, l_idx].to(h.dtype)
                    da = self.loop_lora_d_a[k_idx, l_idx].to(h.dtype)
                    db = self.loop_lora_d_b[k_idx, l_idx].to(h.dtype)
                else:
                    oa = ob = da = db = None

                need_v0 = self.cfg.use_value_residual and v0 is None
                va = torch.sigmoid(self.v_res_logits[min(vlayer, self.v_res_logits.numel() - 1)]) if (self.cfg.use_value_residual and v0 is not None) else None
                res = self._run_block(
                    blk, h, cos, sin, attn_scale=a_s, mlp_scale=m_s, kv_cache=kv,
                    v0=v0, v_res_alpha=va, lora_o_a=oa, lora_o_b=ob, lora_d_a=da, lora_d_b=db, return_v=need_v0,
                )
                if need_v0:
                    h, nkv, v0 = res
                else:
                    h, nkv = res
                if use_cache:
                    new_kvs.append(nkv)
                vlayer += 1

            if use_ar:
                loop_states.append(h)
                loop_keys.append(self.loop_attnres_key_norm(h))

            if return_loop_metrics and h_prev is not None:
                with torch.no_grad():
                    num = (h.detach() - h_prev).float().norm()
                    den = h_prev.float().norm().clamp_min(1e-6)
                    loop_deltas.append(round((num / den).item(), 4))

            if use_aux:
                if self.cfg.use_exit_gate:
                    h_step_p = (
                        self._loop_attnres(
                            [s[:, :T_aux, :] for s in loop_states],
                            [kk[:, :T_aux, :] for kk in loop_keys],
                            self.readout_attnres_q,
                            self.readout_attnres_recency_bias,
                        )
                        if use_ar
                        else h[:, :T_aux, :]
                    )
                    ouro_hazards.append(torch.sigmoid(self.exit_gate(h_step_p).float().squeeze(-1)))
                    h_aux = self._run_coda_prefix(h_step_p, cos, sin, v0, coda_vlayer_start)
                    ouro_step_ces.append(self._per_token_ce(h_aux, targets[:, :T_aux]))
                elif k in aux_loop_indices:
                    h_step_p = (
                        self._loop_attnres(
                            [s[:, :T_aux, :] for s in loop_states],
                            [kk[:, :T_aux, :] for kk in loop_keys],
                            self.readout_attnres_q,
                            self.readout_attnres_recency_bias,
                        )
                        if use_ar
                        else h[:, :T_aux, :]
                    )
                    h_aux = self._run_coda_prefix(h_step_p, cos, sin, v0, coda_vlayer_start)
                    aux_losses.append(self.compute_chunked_loss(h_aux, targets[:, :T_aux], chunk_size=chunk_size))

        # Final Readout AttnRes across all loop states [h_0 .. h_K]
        if use_ar:
            h = self._loop_attnres(loop_states, loop_keys, self.readout_attnres_q, self.readout_attnres_recency_bias)

        # 3. Coda blocks
        for blk in self.coda:
            kv = past_kvs[vlayer] if past_kvs is not None else None
            va = torch.sigmoid(self.v_res_logits[min(vlayer, self.v_res_logits.numel() - 1)]) if (self.cfg.use_value_residual and v0 is not None) else None
            h, nkv = self._run_block(blk, h, cos, sin, kv_cache=kv, v0=v0, v_res_alpha=va)
            if use_cache:
                new_kvs.append(nkv)
            vlayer += 1

        h = self.final_norm(h)
        out: Dict[str, Any] = {"loop_deltas": loop_deltas, "past_kvs": new_kvs}

        if targets is not None:
            main_loss = self.compute_chunked_loss(h, targets, chunk_size=chunk_size)
            total_loss = main_loss
            if ouro_step_ces:
                # Ouro stick-breaking exit distribution + entropy regularization (-beta * H(p))
                surv = torch.ones_like(ouro_hazards[0])
                probs: List[torch.Tensor] = []
                for idx_k, haz in enumerate(ouro_hazards):
                    if idx_k < len(ouro_hazards) - 1:
                        pk = surv * haz
                        surv = surv * (1.0 - haz)
                    else:
                        pk = surv
                    probs.append(pk)
                p_stack = torch.stack(probs, dim=0)         # (K, B, T_aux)
                ce_stack = torch.stack(ouro_step_ces, dim=0)
                ouro_exp_loss = (p_stack * ce_stack).sum(dim=0).mean()
                entropy = -(p_stack * torch.log(p_stack.clamp_min(1e-7))).sum(dim=0).mean()
                total_loss = main_loss + aux_loop_loss_weight * (ouro_exp_loss - ouro_entropy_beta * entropy)
            elif aux_losses:
                total_loss = main_loss + aux_loop_loss_weight * (sum(aux_losses) / len(aux_losses))
            out["loss"] = total_loss
            out["ce_loss"] = main_loss.detach()
        else:
            out["logits"] = self._project_logits(h)

        return out

    @torch.no_grad()
    def forward_cached_step(
        self,
        input_ids: torch.Tensor,
        past_kvs: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        n_loops_override: Optional[int] = None,
    ) -> Tuple[torch.Tensor, List[Tuple[torch.Tensor, torch.Tensor]]]:
        """Fast KV-cached decode step supporting dynamic test-time loop count."""
        B, T = input_ids.shape
        offset = past_kvs[0][0].shape[2] if past_kvs else 0
        cos, sin = self._get_rope(T, offset, input_ids.device)
        h = self._embed_tokens(input_ids)
        active_loops = n_loops_override if n_loops_override is not None else self.cfg.n_loops
        new_kvs: List[Tuple[torch.Tensor, torch.Tensor]] = []
        vlayer = 0
        v0: Optional[torch.Tensor] = None

        def _attn_cached(blk: ChronoBlock, x: torch.Tensor, prev_kv, a_s, m_s, _v0, _va, oa, ob, da, db, need_v0):
            x_n = blk.attn_pre_norm(x)
            att = blk.attn
            q = att.q_proj(x_n).view(B, T, att.n_heads, att.head_dim).transpose(1, 2)
            k = att.k_proj(x_n).view(B, T, att.n_kv_heads, att.head_dim).transpose(1, 2)
            v = att.v_proj(x_n).view(B, T, att.n_kv_heads, att.head_dim).transpose(1, 2)
            if att.qk_norm:
                q = att.q_norm(q)
                k = att.k_norm(k)
            q = _apply_rope(q, cos, sin)
            k = _apply_rope(k, cos, sin)
            v_raw = v if need_v0 else None
            if _v0 is not None and _va is not None:
                av = _va.to(v.dtype)
                v = (1.0 - av) * v + av * _v0
            if prev_kv is not None:
                k = torch.cat([prev_kv[0], k], dim=2)
                v = torch.cat([prev_kv[1], v], dim=2)
            k_exp = _repeat_kv(k, att.n_rep)
            v_exp = _repeat_kv(v, att.n_rep)
            is_causal = prev_kv is None and T > 1
            a_out = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=is_causal)
            a_out = a_out.transpose(1, 2)
            if att.g_proj is not None:
                gate = (2.0 * torch.sigmoid(att.g_proj(x_n))).to(a_out.dtype)
                if att.gated_attn_mode == "head":
                    a_out = (a_out * gate.unsqueeze(-1)).contiguous().view(B, T, att.n_heads * att.head_dim)
                else:
                    a_out = a_out.contiguous().view(B, T, att.n_heads * att.head_dim) * gate
            else:
                a_out = a_out.contiguous().view(B, T, att.n_heads * att.head_dim)
            y_a = att.o_proj(a_out)
            if oa is not None and ob is not None:
                y_a = y_a + F.linear(F.linear(a_out, oa), ob) * self.loop_lora_scale
            a_out = blk.attn_post_norm(y_a)
            x = x + (a_out * a_s if a_s is not None else a_out)
            m_out = blk.mlp_post_norm(blk.mlp(blk.mlp_pre_norm(x), lora_d_a=da, lora_d_b=db, lora_scale=self.loop_lora_scale))
            x = x + (m_out * m_s if m_s is not None else m_out)
            return x, (k, v), v_raw

        for blk in self.prelude:
            pkv = past_kvs[vlayer] if past_kvs is not None else None
            need_v0 = self.cfg.use_value_residual and v0 is None
            va = torch.sigmoid(self.v_res_logits[min(vlayer, self.v_res_logits.numel() - 1)]) if (self.cfg.use_value_residual and v0 is not None) else None
            h, nkv, vr = _attn_cached(blk, h, pkv, None, None, v0, va, None, None, None, None, need_v0)
            if need_v0:
                v0 = vr
            new_kvs.append(nkv)
            vlayer += 1

        h_anchor = h
        use_ar = self.cfg.n_loops > 1 and self.cfg.use_loop_attnres
        loop_states: List[torch.Tensor] = [h_anchor] if use_ar else []
        loop_keys: List[torch.Tensor] = [self.loop_attnres_key_norm(h_anchor)] if use_ar else []

        for k in range(active_loops):
            k_idx = min(k, max(self.cfg.n_loops - 1, 0))
            if self.cfg.n_loops > 1:
                if k > 0:
                    if use_ar:
                        h = self._loop_attnres(loop_states, loop_keys, self.loop_attnres_q[k_idx], self.loop_attnres_recency_bias)
                    if self.cfg.use_input_injection:
                        if self.cfg.ortho_input_injection:
                            h = self._ortho_inject(
                                h,
                                h_anchor,
                                self.loop_ortho_decay[k_idx],
                                self.loop_inj_gates[k_idx],
                                self.loop_inj_norms[k_idx],
                            )
                        else:
                            alpha = torch.sigmoid(self.loop_inj_gates[k_idx]).to(h.dtype)
                            h = self.loop_inj_norms[k_idx](h + alpha * h_anchor)
                if self.cfg.use_loop_embed:
                    h = h + self.loop_emb[k_idx].to(h.dtype)
            for l_idx, blk in enumerate(self.core):
                pkv = past_kvs[vlayer] if past_kvs is not None else None
                a_s = self.loop_attn_scales[k_idx, l_idx].to(h.dtype) if (self.cfg.n_loops > 1 and self.cfg.use_loop_embed) else None
                m_s = self.loop_mlp_scales[k_idx, l_idx].to(h.dtype) if (self.cfg.n_loops > 1 and self.cfg.use_loop_embed) else None
                if self.cfg.n_loops > 1 and self.cfg.loop_lora_rank > 0:
                    oa = self.loop_lora_o_a[k_idx, l_idx].to(h.dtype)
                    ob = self.loop_lora_o_b[k_idx, l_idx].to(h.dtype)
                    da = self.loop_lora_d_a[k_idx, l_idx].to(h.dtype)
                    db = self.loop_lora_d_b[k_idx, l_idx].to(h.dtype)
                else:
                    oa = ob = da = db = None
                need_v0 = self.cfg.use_value_residual and v0 is None
                va = torch.sigmoid(self.v_res_logits[min(vlayer, self.v_res_logits.numel() - 1)]) if (self.cfg.use_value_residual and v0 is not None) else None
                h, nkv, vr = _attn_cached(blk, h, pkv, a_s, m_s, v0, va, oa, ob, da, db, need_v0)
                if need_v0:
                    v0 = vr
                new_kvs.append(nkv)
                vlayer += 1
            if use_ar:
                loop_states.append(h)
                loop_keys.append(self.loop_attnres_key_norm(h))

        if use_ar:
            h = self._loop_attnres(loop_states, loop_keys, self.readout_attnres_q, self.readout_attnres_recency_bias)

        for blk in self.coda:
            pkv = past_kvs[vlayer] if past_kvs is not None else None
            va = torch.sigmoid(self.v_res_logits[min(vlayer, self.v_res_logits.numel() - 1)]) if (self.cfg.use_value_residual and v0 is not None) else None
            h, nkv, _ = _attn_cached(blk, h, pkv, None, None, v0, va, None, None, None, None, False)
            new_kvs.append(nkv)
            vlayer += 1

        h = self.final_norm(h[:, -1:, :])
        logits = self._project_logits(h)
        return logits[:, -1, :], new_kvs
