"""CPU unit tests for LoopForge-1B architecture, test-time loop scaling, KV cache parity, and Muon optimizer."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from loopforge.config import PRESETS, ModelConfig, TrainConfig
from loopforge.fp8 import DynamicFP8Linear
from loopforge.model import ChronoLoopTransformer
from loopforge.optim import build_optimizer, get_lr_multiplier, zeropower_via_newtonschulz5


def test_preset_parameter_budgets():
    s330 = PRESETS["chrono-330m-x3"].estimate_stats()
    s200 = PRESETS["chrono-200m-x5"].estimate_stats()
    s1b = PRESETS["dense-1b"].estimate_stats()
    s100 = PRESETS["dense-100m"].estimate_stats()
    s20 = PRESETS["chrono-20m-x5"].estimate_stats()
    assert 320.0 <= s330["unique_params_m"] <= 340.0, s330
    assert s330["effective_layers"] == 30 and s330["n_loops"] == 3
    assert 195.0 <= s200["unique_params_m"] <= 210.0, s200
    assert s200["effective_layers"] == 25 and s200["n_loops"] == 5
    assert 995.0 <= s1b["unique_params_m"] <= 1015.0, s1b
    assert s1b["effective_layers"] == 20 and s1b["n_loops"] == 1
    assert 98.0 <= s100["unique_params_m"] <= 103.0, s100
    assert s100["effective_layers"] == 15 and s100["n_loops"] == 1
    assert 19.0 <= s20["unique_params_m"] <= 21.0, s20
    assert s20["effective_layers"] == 15 and s20["n_loops"] == 5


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


def test_fp8_linear_state_dict_parity_and_fast_muon_cpu():
    # Verify DynamicFP8Linear preserves exact nn.Linear state_dict keys and CPU fallback works seamlessly
    lin = torch.nn.Linear(64, 128, bias=False)
    fp8_lin = DynamicFP8Linear(lin, fast_accum=True, backend="auto")
    assert set(lin.state_dict().keys()) == set(fp8_lin.state_dict().keys())
    x = torch.randn(2, 16, 64)
    assert torch.allclose(lin(x), fp8_lin(x), atol=1e-5)

    # Verify TrainConfig full-stack defaults + fast_muon CPU fallback
    cfg = ModelConfig(
        name="tiny-fp8-test",
        vocab_size=128,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        n_prelude=0,
        n_core=1,
        n_coda=0,
        n_loops=1,
        max_seq_len=32,
        grad_checkpointing=False,
    )
    model = ChronoLoopTransformer(cfg)
    tcfg = TrainConfig(use_fp8=True, fast_muon=True, compile_mode="max-autotune-no-cudagraphs")
    opt = build_optimizer(model, tcfg)
    inp = torch.randint(0, 128, (2, 16))
    tgt = torch.randint(0, 128, (2, 16))
    loss = model(inp, targets=tgt)["loss"]
    loss.backward()
    opt.step()
    assert loss.isfinite()


def test_factorized_embedding_and_kv_parity():
    cfg = ModelConfig(
        name="tiny-factorized-loop",
        vocab_size=256,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        n_prelude=0,
        n_core=2,
        n_coda=0,
        n_loops=5,
        emb_dim=32,
        max_seq_len=64,
        grad_checkpointing=False,
    )
    model = ChronoLoopTransformer(cfg)
    est = cfg.estimate_stats()
    act = model.count_parameters()
    assert abs(est["unique_params"] - act["unique_params"]) <= 64, (est, act)
    x = torch.randint(0, 256, (2, 16))
    y = torch.randint(0, 256, (2, 16))
    out = model(x, targets=y, return_loop_metrics=True)
    assert out["loss"].isfinite()
    assert len(out["loop_deltas"]) == 5
    out["loss"].backward()

    model.eval()
    seq = torch.randint(0, 256, (1, 10))
    with torch.no_grad():
        full_logits = model(seq)["logits"][:, -1, :]
        _, kvs = model.forward_cached_step(seq[:, :-1], past_kvs=None)
        step_logits, _ = model.forward_cached_step(seq[:, -1:], past_kvs=kvs)
    max_diff = (full_logits - step_logits).abs().max().item()
    assert max_diff < 1e-4, f"Factorized KV cache mismatch: {max_diff}"


def test_v22_ortho_attnres_gated_lora_ouro_and_kv_parity():
    for gmode in ("head", "element"):
        cfg = ModelConfig(
            name=f"tiny-v22-{gmode}",
            vocab_size=256,
            d_model=64,
            n_heads=4,
            n_kv_heads=2,
            d_ff=128,
            n_prelude=1,
            n_core=2,
            n_coda=1,
            n_loops=4,
            emb_dim=32,
            max_seq_len=64,
            ortho_input_injection=True,
            use_loop_attnres=True,
            gated_attn_mode=gmode,
            use_value_residual=True,
            loop_lora_rank=8,
            use_exit_gate=True,
            grad_checkpointing=False,
        )
        model = ChronoLoopTransformer(cfg)
        est = cfg.estimate_stats()
        act = model.count_parameters()
        assert abs(est["unique_params"] - act["unique_params"]) <= 64, (est, act)

        x = torch.randint(0, 256, (2, 16))
        y = torch.randint(0, 256, (2, 16))
        out = model(x, targets=y, return_loop_metrics=True, aux_loop_loss_weight=0.25, aux_loop_tokens=8)
        assert out["loss"].isfinite()
        assert len(out["loop_deltas"]) == 4
        out["loss"].backward()

        # Verify every active v2.2 parameter received finite gradients
        for name, p in model.named_parameters():
            if name == "loop_inj_norms.0.weight":
                continue
            assert p.grad is not None, f"Missing grad on {name}"
            assert torch.isfinite(p.grad).all(), f"Non-finite grad on {name}"
        assert model.loop_ortho_decay.grad[1:].abs().sum().item() > 0
        assert model.loop_attnres_q.grad[1:].abs().sum().item() > 0
        assert model.readout_attnres_q.grad.abs().sum().item() > 0
        assert model.loop_lora_o_b.grad.abs().sum().item() > 0
        assert model.loop_lora_d_b.grad.abs().sum().item() > 0
        assert model.exit_gate.weight.grad.abs().sum().item() > 0
        assert model.v_res_logits.grad[1:cfg.effective_layers].abs().sum().item() > 0

        # Non-trivial random LoRA B & gates to stress KV-cache parity at trained & extrapolated K
        with torch.no_grad():
            model.loop_lora_o_b.normal_(0, 0.05)
            model.loop_lora_d_b.normal_(0, 0.05)
            model.loop_attnres_q.normal_(0, 0.2)
            model.readout_attnres_q.normal_(0, 0.2)
            for blk in list(model.prelude) + list(model.core) + list(model.coda):
                blk.attn.g_proj.weight.normal_(0, 0.1)

        model.eval()
        seq = torch.randint(0, 256, (1, 10))
        for k_test in (4, 6):
            with torch.no_grad():
                full_logits = model(seq, n_loops_override=k_test)["logits"][:, -1, :]
                _, kvs = model.forward_cached_step(seq[:, :-1], past_kvs=None, n_loops_override=k_test)
                step_logits, _ = model.forward_cached_step(seq[:, -1:], past_kvs=kvs, n_loops_override=k_test)
            max_diff = (full_logits - step_logits).abs().max().item()
            assert max_diff < 1e-4, f"v2.2 ({gmode}, K={k_test}) KV cache mismatch: {max_diff}"


def test_v22_zero_init_graft_parity():
    base_cfg = ModelConfig(
        name="tiny-v21-base",
        vocab_size=256,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        n_prelude=0,
        n_core=2,
        n_coda=0,
        n_loops=5,
        emb_dim=32,
        max_seq_len=64,
        grad_checkpointing=False,
    )
    graft_cfg = ModelConfig(
        name="tiny-v22-graft",
        vocab_size=256,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        n_prelude=0,
        n_core=2,
        n_coda=0,
        n_loops=5,
        emb_dim=32,
        max_seq_len=64,
        use_loop_attnres=True,
        gated_attn_mode="head",
        use_value_residual=True,
        loop_lora_rank=8,
        grad_checkpointing=False,
    )
    base_m = ChronoLoopTransformer(base_cfg).eval()
    graft_m = ChronoLoopTransformer(graft_cfg).eval()
    sd = base_m.state_dict()
    graft_m.load_state_dict(sd, strict=False)
    graft_m.apply_graft_zero_init(set(sd.keys()))
    seq = torch.randint(0, 256, (2, 12))
    with torch.no_grad():
        l1 = base_m(seq)["logits"]
        l2 = graft_m(seq)["logits"]
    diff = (l1 - l2).abs().max().item()
    assert diff < 0.05, f"Zero-init graft diverged from base model: max logit diff={diff}"


if __name__ == "__main__":
    test_preset_parameter_budgets()
    test_looped_forward_and_test_time_scaling()
    test_kv_cache_exact_parity()
    test_muon_newton_schulz_and_wsd()
    test_fp8_linear_state_dict_parity_and_fast_muon_cpu()
    test_factorized_embedding_and_kv_parity()
    test_v22_ortho_attnres_gated_lora_ouro_and_kv_parity()
    test_v22_zero_init_graft_parity()
    print("ALL LOOPFORGE-1B UNIT TESTS PASSED!")
