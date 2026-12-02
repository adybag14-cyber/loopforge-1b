"""CPU unit tests for LoopForge-1B architecture, test-time loop scaling, KV cache parity, and Muon optimizer."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from loopforge.config import PRESETS, ModelConfig, TrainConfig
from loopforge.model import ChronoLoopTransformer
from loopforge.optim import build_optimizer, get_lr_multiplier, zeropower_via_newtonschulz5


def test_preset_parameter_budgets():
    s330 = PRESETS["chrono-330m-x3"].estimate_stats()
    s200 = PRESETS["chrono-200m-x5"].estimate_stats()
    s1b = PRESETS["dense-1b"].estimate_stats()
    assert 320.0 <= s330["unique_params_m"] <= 340.0, s330
    assert s330["effective_layers"] == 30 and s330["n_loops"] == 3
    assert 195.0 <= s200["unique_params_m"] <= 210.0, s200
    assert s200["effective_layers"] == 25 and s200["n_loops"] == 5
    assert 995.0 <= s1b["unique_params_m"] <= 1015.0, s1b
    assert s1b["effective_layers"] == 20 and s1b["n_loops"] == 1


def test_looped_forward_and_test_time_scaling():
    cfg = ModelConfig(
        name="tiny-loop",
        vocab_size=256,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        n_prelude=1,
        n_core=2,
        n_coda=1,
        n_loops=3,
        max_seq_len=64,
        grad_checkpointing=False,
    )
    model = ChronoLoopTransformer(cfg)
    x = torch.randint(0, 256, (2, 16))
    y = torch.randint(0, 256, (2, 16))
    out = model(x, targets=y, return_loop_metrics=True, aux_loop_loss_weight=0.1)
    assert out["loss"].isfinite()
    assert len(out["loop_deltas"]) == 3
    out["loss"].backward()

    # Test-time compute scaling beyond trained K=3 -> K=5
    model.eval()
    with torch.no_grad():
        logits_k3 = model(x, n_loops_override=3)["logits"]
        logits_k5 = model(x, n_loops_override=5)["logits"]
    assert logits_k3.shape == (2, 16, 256)
    assert logits_k5.shape == (2, 16, 256)
    assert not torch.allclose(logits_k3, logits_k5)


def test_kv_cache_exact_parity():
    cfg = ModelConfig(
        name="tiny-kv",
        vocab_size=128,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        n_prelude=0,
        n_core=2,
        n_coda=0,
        n_loops=3,
        max_seq_len=64,
        grad_checkpointing=False,
    )
    model = ChronoLoopTransformer(cfg).eval()
    seq = torch.randint(0, 128, (1, 10))
    with torch.no_grad():
        full_logits = model(seq)["logits"][:, -1, :]
        _, kvs = model.forward_cached_step(seq[:, :-1], past_kvs=None)
        step_logits, _ = model.forward_cached_step(seq[:, -1:], past_kvs=kvs)
    max_diff = (full_logits - step_logits).abs().max().item()
    assert max_diff < 1e-4, f"KV cache mismatch: {max_diff}"


def test_muon_newton_schulz_and_wsd():
    G = torch.randn(32, 64)
    X = zeropower_via_newtonschulz5(G, steps=5).float()
    gram = X @ X.T
    # Singular values should concentrate tightly around ~1
    diag_mean = gram.diag().mean().item()
    assert 0.5 < diag_mean < 1.3, f"Unexpected NS diag mean: {diag_mean}"

    assert get_lr_multiplier(0, 100, 10, "wsd", 0.25, 0.05) == 0.1
    assert get_lr_multiplier(50, 100, 10, "wsd", 0.25, 0.05) == 1.0
    assert abs(get_lr_multiplier(100, 100, 10, "wsd", 0.25, 0.05) - 0.05) < 1e-6


if __name__ == "__main__":
    test_preset_parameter_budgets()
    test_looped_forward_and_test_time_scaling()
    test_kv_cache_exact_parity()
    test_muon_newton_schulz_and_wsd()
    print("ALL LOOPFORGE-1B UNIT TESTS PASSED!")
