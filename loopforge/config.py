"""Architecture configurations, presets, and exact parameter/FLOP/VRAM estimators."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict


@dataclass
class ModelConfig:
    name: str = "chrono-330m-x3"
    vocab_size: int = 50304          # GPT-2 BPE (50257) padded to multiple of 64
    d_model: int = 1536
    n_heads: int = 12
    n_kv_heads: int = 4              # Grouped-Query Attention (3:1 or 4:1)
    d_ff: int = 4096                 # SwiGLU hidden dim (multiple of 128)
    n_prelude: int = 0               # Unique non-looped prelude blocks
    n_core: int = 10                 # Recurrent core blocks executed `n_loops` times
    n_coda: int = 0                  # Unique non-looped coda blocks
    n_loops: int = 3                 # Number of recurrent iterations through core
    max_seq_len: int = 1024
    rope_theta: float = 100000.0
    norm_eps: float = 1e-6
    tie_embeddings: bool = True
    emb_dim: int = 0                 # Optional ALBERT/MobileLLM factorized embedding bottleneck (0 = full d_model)
    qk_norm: bool = True             # Per-head RMSNorm on Q and K before RoPE
    peri_ln: bool = True             # Sandwich Pre+Post RMSNorm inside residual branches
    use_input_injection: bool = True # Gated prelude/embed highway injected each loop
    use_loop_embed: bool = True      # Learned per-loop step embedding & residual gates
    ortho_input_injection: bool = False  # OrthoInj: Q_q(Lambda * s) + gamma * q (arXiv:2610.06833)
    use_loop_attnres: bool = False       # Kimi/Moonshot Attention Residuals across loop states + readout
    gated_attn_mode: str = "none"        # Qwen NeurIPS 2025 Gated Attention: "none" | "head" | "element"
    use_value_residual: bool = False     # ResFormer v0 value residual across virtual layers
    loop_lora_rank: int = 0              # Per-loop low-rank specialization on core o_proj & down_proj
    use_exit_gate: bool = False          # Ouro per-token halting hazard gate with entropy reg
    dropout: float = 0.0
    grad_checkpointing: bool = True

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @property
    def unique_layers(self) -> int:
        return self.n_prelude + self.n_core + self.n_coda

    @property
    def effective_layers(self) -> int:
        return self.n_prelude + self.n_core * self.n_loops + self.n_coda

    def estimate_stats(self, batch_size: int = 4, seq_len: int | None = None, optimizer: str = "muon") -> Dict[str, Any]:
        T = seq_len or self.max_seq_len
        d = self.d_model
        hd = self.head_dim
        kv_d = self.n_kv_heads * hd

        # Exact per-block parameters
        attn_p = d * (self.n_heads * hd) + 2 * d * kv_d + d * d
        if self.gated_attn_mode == "head":
            attn_p += d * self.n_heads
        elif self.gated_attn_mode == "element":
            attn_p += d * (self.n_heads * hd)
        mlp_p = 3 * d * self.d_ff
        norm_p = (4 * d if self.peri_ln else 2 * d) + (2 * hd if self.qk_norm else 0)
        layer_p = attn_p + mlp_p + norm_p

        e_dim = self.emb_dim if self.emb_dim > 0 else d
        if self.emb_dim > 0:
            # Factorized vocab table (V * E) + input projection (E * d) + output projection (d * E)
            emb_p = self.vocab_size * e_dim * (1 if self.tie_embeddings else 2) + 2 * e_dim * d
        else:
            emb_p = self.vocab_size * d * (1 if self.tie_embeddings else 2)
        final_norm_p = d

        # Loop conditioning parameters (negligible size, high expressivity)
        loop_p = 0
        if self.n_loops > 1:
            if self.use_loop_embed:
                loop_p += self.n_loops * d
                loop_p += self.n_loops * self.n_core * 2  # per-loop attn/mlp residual scales
            if self.use_input_injection:
                loop_p += self.n_loops * d  # per-loop highway RMSNorm weights
                loop_p += self.n_loops      # per-loop injection gate scalars
                if self.ortho_input_injection:
                    loop_p += self.n_loops * d  # per-channel contractive carryover Lambda_k
            if self.use_loop_attnres:
                loop_p += (self.n_loops + 1) * d + d + 2  # loop + readout queries, key_norm, recency biases
            if self.loop_lora_rank > 0:
                r = self.loop_lora_rank
                # o_proj (d->d) + down_proj (d_ff->d) per (loop, core_layer)
                loop_p += self.n_loops * self.n_core * r * ((d + d) + (self.d_ff + d))
            if self.use_exit_gate:
                loop_p += d + 1
        if self.use_value_residual:
            loop_p += max(self.effective_layers, 32)

        unique_params = emb_p + self.unique_layers * layer_p + final_norm_p + loop_p
        effective_params = emb_p + self.effective_layers * layer_p + final_norm_p + loop_p
        non_emb_unique = self.unique_layers * layer_p
        non_emb_effective = self.effective_layers * layer_p

        # 6 * N_active FLOPs/token (fwd + bwd) + attention quadratic term 12 * L_eff * d * T
        lm_active = self.vocab_size * e_dim + (2 * e_dim * d if self.emb_dim > 0 else 0)
        matmul_flops_per_tok = 6 * (non_emb_effective + lm_active)
        attn_flops_per_tok = 12 * self.effective_layers * d * T
        total_flops_per_tok = matmul_flops_per_tok + attn_flops_per_tok

        # VRAM estimate (FP32 master weights + grads + Muon bf16/AdamW fp32 states + checkpointed acts)
        if optimizer == "muon":
            # 2D hidden weights: 1x bf16 momentum (2 B/p); embed+1D: AdamW fp32 (8 B/p)
            opt_bytes = non_emb_unique * 2 + (unique_params - non_emb_unique) * 8
        else:
            opt_bytes = unique_params * 8

        weight_bytes = unique_params * 4  # fp32 master
        grad_bytes = unique_params * 4    # fp32 grad
        if self.grad_checkpointing:
            # Store 1 checkpoint tensor per effective layer + 1 active block + chunked logits (~256 MB)
            act_bytes = batch_size * T * d * 2 * (self.effective_layers + 4) + 350 * 1024**2
        else:
            act_bytes = batch_size * T * d * 2 * self.effective_layers * 14 + 350 * 1024**2

        est_vram_gb = (weight_bytes + grad_bytes + opt_bytes + act_bytes) / (1024**3) + 0.9

        return {
            "name": self.name,
            "unique_params": int(unique_params),
            "unique_params_m": round(unique_params / 1e6, 2),
            "effective_params": int(effective_params),
            "effective_params_m": round(effective_params / 1e6, 2),
            "non_emb_unique_m": round(non_emb_unique / 1e6, 2),
            "non_emb_effective_m": round(non_emb_effective / 1e6, 2),
            "unique_layers": self.unique_layers,
            "effective_layers": self.effective_layers,
            "n_loops": self.n_loops,
            "gflops_per_tok": round(total_flops_per_tok / 1e9, 2),
            "est_vram_gb": round(est_vram_gb, 2),
            "weight_sharing_ratio": round(effective_params / max(unique_params, 1), 2),
        }

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ModelConfig":
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


PRESETS: Dict[str, ModelConfig] = {
    "chrono-330m-x3": ModelConfig(
        name="chrono-330m-x3",
        vocab_size=50304,
        d_model=1536,
        n_heads=12,
        n_kv_heads=4,
        d_ff=4096,
        n_prelude=0,
        n_core=10,
        n_coda=0,
        n_loops=3,
        max_seq_len=1024,
        qk_norm=True,
        peri_ln=True,
        use_input_injection=True,
        use_loop_embed=True,
        grad_checkpointing=False,
    ),
    "chrono-200m-x5": ModelConfig(
        name="chrono-200m-x5",
        vocab_size=50304,
        d_model=1536,
        n_heads=12,
        n_kv_heads=4,
        d_ff=4096,
        n_prelude=0,
        n_core=5,
        n_coda=0,
        n_loops=5,
        max_seq_len=1024,
        qk_norm=True,
        peri_ln=True,
        use_input_injection=True,
        use_loop_embed=True,
        grad_checkpointing=False,
    ),
    "dense-1b": ModelConfig(
        name="dense-1b",
        vocab_size=50304,
        d_model=2048,
        n_heads=16,
        n_kv_heads=4,
        d_ff=5632,
        n_prelude=0,
        n_core=20,
        n_coda=0,
        n_loops=1,
        max_seq_len=1024,
        qk_norm=True,
        peri_ln=True,
        use_input_injection=False,
        use_loop_embed=False,
        grad_checkpointing=True,
    ),
    "dense-100m": ModelConfig(
        name="dense-100m",
        vocab_size=50304,
        d_model=768,
        n_heads=12,
        n_kv_heads=4,
        d_ff=2048,
        n_prelude=0,
        n_core=15,
        n_coda=0,
        n_loops=1,
        emb_dim=128,
        max_seq_len=1024,
        qk_norm=True,
        peri_ln=True,
        use_input_injection=False,
        use_loop_embed=False,
        grad_checkpointing=False,
    ),
    "chrono-20m-x5": ModelConfig(
        name="chrono-20m-x5",
        vocab_size=50304,
        d_model=640,
        n_heads=10,
        n_kv_heads=2,
        d_ff=1792,
        n_prelude=0,
        n_core=3,
        n_coda=0,
        n_loops=5,
        emb_dim=128,
        max_seq_len=1024,
        qk_norm=True,
        peri_ln=True,
        use_input_injection=True,
        use_loop_embed=True,
        grad_checkpointing=False,
    ),
    "chrono-20m-x5-v2": ModelConfig(
        name="chrono-20m-x5-v2",
        vocab_size=50304,
        d_model=640,
        n_heads=10,
        n_kv_heads=2,
        d_ff=1792,
        n_prelude=0,
        n_core=3,
        n_coda=0,
        n_loops=5,
        emb_dim=128,
        max_seq_len=1024,
        qk_norm=True,
        peri_ln=True,
        use_input_injection=True,
        use_loop_embed=True,
        ortho_input_injection=True,
        use_loop_attnres=True,
        gated_attn_mode="head",
        use_value_residual=True,
        grad_checkpointing=False,
    ),
}


@dataclass
class TrainConfig:
    run_name: str = "chrono-330m-x3-arena"
    dataset_train: str = "data/fineweb_edu_train.bin"
    dataset_val: str = "data/fineweb_edu_val.bin"
    dataset_anneal: str = ""             # Optional HQ shard for final WSD decay phase
    anneal_fraction: float = 0.0         # Fraction of steps using anneal dataset
    seq_len: int = 1024
    micro_batch_size: int = 4
    grad_accum_steps: int = 8            # Effective batch = 32 * 1024 = 32,768 tokens/step
    max_steps: int = 500
    max_seconds: float = 0.0             # Optional wall-clock cap (0 = disabled)
    optimizer: str = "muon"              # "muon" (Hybrid Muon+AdamW) or "adamw"
    muon_lr: float = 0.003               # Peak LR for 2D hidden matrices (Moonlight RMS-scaled)
    adam_lr: float = 0.002               # Peak LR for embeddings / norms / 1D loop gates
    min_lr_ratio: float = 0.05
    weight_decay: float = 0.05
    warmup_steps: int = 40
    schedule: str = "wsd"                # "wsd" (warmup-stable-decay) or "cosine"
    decay_fraction: float = 0.25         # Final fraction for WSD linear/cosine decay
    grad_clip: float = 1.0
    eval_interval: int = 50
    eval_batches: int = 24
    save_interval: int = 250
    log_interval: int = 5
    seed: int = 42
    bf16: bool = True
    bf16_weights: bool = True            # Native BF16 params + Split-FP32 Kahan optimizer (~1.5x faster)
    use_fp8: bool = True                 # Dynamic FP8 (E4M3 fwd / E5M2 bwd) on CC >= 8.9 (RTX 4090+)
    fp8_fast_accum: bool = True          # Fast accumulation in _scaled_mm (411 TFLOPS on RTX 4090)
    fp8_backend: str = "auto"            # "auto" | "cublaslt" | "triton"
    fast_muon: bool = True               # Compiled Hybrid 3xFP8+2xBF16 NS5 + fused Split-FP32 Kahan update
    use_compile: bool = True             # Block + lm_head torch.compile Triton fusion
    compile_mode: str = "max-autotune-no-cudagraphs"  # Beats slow Windows cuBLAS via Triton 128x128x64 GEMMs
    chunked_ce_size: int = 4096          # Token chunk size for memory-efficient cross-entropy
    aux_loop_loss_weight: float = 0.0    # Optional intermediate loop supervision (0 = pure final CE)
    aux_loop_tokens: int = 256           # Causal prefix tokens for fast intermediate deep supervision
    train_loop_min: int = 0              # Elastic-depth min K during training (0 = fixed cfg.n_loops)
    train_loop_max: int = 0              # Elastic-depth max K during training (0 = fixed cfg.n_loops)
    ouro_entropy_beta: float = 0.01      # Ouro exit-gate entropy regularization weight
    train_chunk_offset: int = 0          # Starting chunk cursor into shuffled train permutation
    graft_zero_init: bool = False        # Identity-initialize newly grafted v2.2 modules on resume
    out_dir: str = "runs"

    @property
    def tokens_per_step(self) -> int:
        return self.micro_batch_size * self.grad_accum_steps * self.seq_len

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TrainConfig":
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)
