"""Muon (Newton-Schulz Orthogonalized Momentum) + Hybrid AdamW Optimizer & WSD/Cosine Scheduler."""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Tuple

import torch
from torch.optim import Optimizer

from .config import TrainConfig


@torch.no_grad()
def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Quintic Newton-Schulz orthogonalization in bfloat16 (Jordan et al., 2024)."""
    assert G.ndim == 2
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.bfloat16()
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X


class Muon(Optimizer):
    """Memory-efficient Muon optimizer for 2D hidden weight matrices.

    Stores a single bfloat16 momentum buffer per matrix (2 bytes/param vs 8 bytes/param for AdamW)
    and applies Moonlight/Kimi-K2 RMS-aligned scaling `0.2 * sqrt(max(m, n))`.
    """

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 0.015,
        momentum: float = 0.95,
        nesterov: bool = True,
        weight_decay: float = 0.05,
        ns_steps: int = 5,
    ):
        defaults = dict(
            lr=lr,
            momentum=momentum,
            nesterov=nesterov,
            weight_decay=weight_decay,
            ns_steps=ns_steps,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            beta = group["momentum"]
            nesterov = group["nesterov"]
            wd = group["weight_decay"]
            ns_steps = group["ns_steps"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                if "buf" not in state:
                    state["buf"] = torch.zeros_like(p, dtype=torch.bfloat16)
                buf = state["buf"]
                # EMA momentum update in bf16
                buf.mul_(beta).add_(g.bfloat16(), alpha=1.0 - beta)
                if nesterov:
                    u = g.bfloat16().lerp(buf, beta)
                else:
                    u = buf
                orth = zeropower_via_newtonschulz5(u, steps=ns_steps)
                # Moonlight RMS-aligned scaling so LR transfers seamlessly across widths
                rms_scale = 0.2 * math.sqrt(max(p.shape[0], p.shape[1]))
                if wd > 0.0:
                    p.mul_(1.0 - lr * wd)
                p.add_(orth.to(p.dtype), alpha=-lr * rms_scale)
        return loss


class HybridOptimizer:
    """Combines Muon (2D hidden matrices) and fused AdamW (embeddings, norms, 1D loop gates)."""

    def __init__(self, optimizers: List[Optimizer], base_lrs: List[List[float]]):
        self.optimizers = optimizers
        self.base_lrs = base_lrs

    def zero_grad(self, set_to_none: bool = True) -> None:
        for opt in self.optimizers:
            opt.zero_grad(set_to_none=set_to_none)

    def step(self) -> None:
        for opt in self.optimizers:
            opt.step()

    def set_lr_multiplier(self, mult: float) -> Tuple[float, float]:
        lrs = []
        for opt, b_lrs in zip(self.optimizers, self.base_lrs):
            for pg, blr in zip(opt.param_groups, b_lrs):
                pg["lr"] = blr * mult
            lrs.append(opt.param_groups[0]["lr"])
        return (lrs[0], lrs[-1]) if len(lrs) >= 2 else (lrs[0], lrs[0])

    def state_dict(self) -> Dict[str, object]:
        return {"optimizers": [o.state_dict() for o in self.optimizers]}

    def load_state_dict(self, sd: Dict[str, object]) -> None:
        for o, osd in zip(self.optimizers, sd["optimizers"]):
            o.load_state_dict(osd)


def build_optimizer(model: torch.nn.Module, tcfg: TrainConfig) -> HybridOptimizer:
    muon_params = []
    adam_decay = []
    adam_nodecay = []

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_emb_or_head = ("wte" in name) or ("lm_head" in name)
        if tcfg.optimizer == "muon" and p.ndim == 2 and not is_emb_or_head:
            muon_params.append(p)
        elif p.ndim >= 2:
            adam_decay.append(p)
        else:
            adam_nodecay.append(p)

    optimizers: List[Optimizer] = []
    base_lrs: List[List[float]] = []

    if muon_params:
        opt_muon = Muon(
            muon_params,
            lr=tcfg.muon_lr,
            momentum=0.95,
            nesterov=True,
            weight_decay=tcfg.weight_decay,
            ns_steps=5,
        )
        optimizers.append(opt_muon)
        base_lrs.append([tcfg.muon_lr])

    adam_groups = []
    adam_lrs = []
    if adam_decay:
        adam_groups.append({"params": adam_decay, "lr": tcfg.adam_lr, "weight_decay": tcfg.weight_decay})
        adam_lrs.append(tcfg.adam_lr)
    if adam_nodecay:
        # 1D norms & loop gates get zero weight decay
        adam_groups.append({"params": adam_nodecay, "lr": tcfg.adam_lr, "weight_decay": 0.0})
        adam_lrs.append(tcfg.adam_lr)

    if adam_groups:
        use_fused = torch.cuda.is_available()
        opt_adam = torch.optim.AdamW(adam_groups, betas=(0.9, 0.95), eps=1e-8, fused=use_fused)
        optimizers.append(opt_adam)
        base_lrs.append(adam_lrs)

    return HybridOptimizer(optimizers, base_lrs)


def get_lr_multiplier(step: int, max_steps: int, warmup_steps: int, schedule: str, decay_fraction: float, min_lr_ratio: float) -> float:
    if step < warmup_steps:
        return (step + 1) / max(warmup_steps, 1)
    if max_steps <= warmup_steps:
        return 1.0

    if schedule == "wsd":
        decay_steps = max(1, int(max_steps * decay_fraction))
        decay_start = max(warmup_steps, max_steps - decay_steps)
        if step < decay_start:
            return 1.0
        prog = min(1.0, (step - decay_start) / max(decay_steps, 1))
        # Smooth 1-sqrt / cosine cooldown to min_lr_ratio
        return min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * prog))

    # Standard cosine decay
    prog = min(1.0, (step - warmup_steps) / max(max_steps - warmup_steps, 1))
    return min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * prog))
