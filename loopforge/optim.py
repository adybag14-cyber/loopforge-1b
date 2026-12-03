"""Muon (Newton-Schulz Orthogonalized Momentum) + Hybrid AdamW with Split-FP32 BF16 Master Precision & WSD Scheduler."""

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

    Supports both FP32 parameters and native BF16 parameters with Split-FP32 Kahan residual
    compensation (`p_bf16 + rem_bf16`, 15-bit effective mantissa = 256x higher precision than raw BF16,
    preventing weight-update underflow during cosine cooldown at only 2 bytes/param!).
    """

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 0.003,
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
                    if p.dtype == torch.bfloat16:
                        state["rem"] = torch.zeros_like(p, dtype=torch.bfloat16)
                buf = state["buf"]
                g_bf16 = g if g.dtype == torch.bfloat16 else g.bfloat16()
                buf.mul_(beta).add_(g_bf16, alpha=1.0 - beta)
                u = g_bf16.lerp(buf, beta) if nesterov else buf
                orth = zeropower_via_newtonschulz5(u, steps=ns_steps)
                rms_scale = 0.2 * math.sqrt(max(p.shape[0], p.shape[1]))

                if p.dtype == torch.bfloat16:
                    rem = state["rem"]
                    w_fp32 = p.float().add_(rem.float())
                    if wd > 0.0:
                        w_fp32.mul_(1.0 - lr * wd)
                    w_fp32.add_(orth.float(), alpha=-lr * rms_scale)
                    p.copy_(w_fp32.bfloat16())
                    rem.copy_(w_fp32.sub_(p.float()).bfloat16())
                else:
                    if wd > 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(orth.to(p.dtype), alpha=-lr * rms_scale)
        return loss


class SplitFP32AdamW(Optimizer):
    """Decoupled AdamW with Split-FP32 Kahan residual compensation for native BF16 params."""

    def __init__(
        self,
        params,
        lr: float = 0.002,
        betas: Tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.05,
    ):
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            wd = group["weight_decay"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad.float()
                state = self.state[p]
                if "step" not in state:
                    state["step"] = 0
                    state["m"] = torch.zeros_like(p, dtype=torch.float32)
                    state["v"] = torch.zeros_like(p, dtype=torch.float32)
                    if p.dtype == torch.bfloat16:
                        state["rem"] = torch.zeros_like(p, dtype=torch.bfloat16)

                state["step"] += 1
                t = state["step"]
                m = state["m"]
                v = state["v"]
                m.mul_(beta1).add_(g, alpha=1.0 - beta1)
                v.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
                bc1 = 1.0 - beta1 ** t
                bc2 = 1.0 - beta2 ** t
                step_size = lr / bc1
                denom = (v.sqrt() / math.sqrt(bc2)).add_(eps)

                if p.dtype == torch.bfloat16:
                    rem = state["rem"]
                    w_fp32 = p.float().add_(rem.float())
                    if wd > 0.0:
                        w_fp32.mul_(1.0 - lr * wd)
                    w_fp32.addcdiv_(m, denom, value=-step_size)
                    p.copy_(w_fp32.bfloat16())
                    rem.copy_(w_fp32.sub_(p.float()).bfloat16())
                else:
                    if wd > 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.addcdiv_(m, denom, value=-step_size)
        return loss


class HybridOptimizer:
    """Combines Muon (2D hidden matrices) and AdamW (embeddings, norms, 1D loop gates)."""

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
    has_bf16 = False

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.dtype == torch.bfloat16:
            has_bf16 = True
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
        adam_groups.append({"params": adam_nodecay, "lr": tcfg.adam_lr, "weight_decay": 0.0})
        adam_lrs.append(tcfg.adam_lr)

    if adam_groups:
        if has_bf16:
            opt_adam = SplitFP32AdamW(adam_groups, betas=(0.9, 0.95), eps=1e-8)
        else:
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
        return min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * prog))

    prog = min(1.0, (step - warmup_steps) / max(max_steps - warmup_steps, 1))
    return min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * prog))
