"""RTX 4090 Triton vs cuBLAS GEMM & 3-GEMM Linear Kernel Benchmark on 100M Dense & 20M×5 Looped shapes."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import torch
import triton
import triton.language as tl

ROOT = Path(__file__).resolve().parent.parent


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 64, "GROUP_M": 8}, num_stages=3, num_warps=4),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 64, "GROUP_M": 8}, num_stages=4, num_warps=8),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 64, "BLOCK_K": 64, "GROUP_M": 8}, num_stages=4, num_warps=4),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 64, "GROUP_M": 8}, num_stages=4, num_warps=4),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 64, "GROUP_M": 8}, num_stages=4, num_warps=4),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 256, "BLOCK_K": 64, "GROUP_M": 8}, num_stages=3, num_warps=8),
        triton.Config({"BLOCK_M": 256, "BLOCK_N": 128, "BLOCK_K": 64, "GROUP_M": 8}, num_stages=3, num_warps=8),
    ],
    key=["M", "N", "K"],
)
@triton.jit
def triton_fp8_gemm_auto(
    a_ptr, b_ptr, c_ptr,
    sa_ptr, sb_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, GROUP_M: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + (pid % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_am = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_bn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    a_ptrs = a_ptr + (offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = b_ptr + (offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        k_mask = (k * BLOCK_K + offs_k) < K
        a = tl.load(a_ptrs, mask=(offs_am[:, None] < M) & k_mask[None, :], other=0.0)
        b = tl.load(b_ptrs, mask=k_mask[:, None] & (offs_bn[None, :] < N), other=0.0)
        acc = tl.dot(a, b, acc, out_dtype=tl.float32)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk
    scale = tl.load(sa_ptr) * tl.load(sb_ptr)
    c = (acc * scale).to(tl.bfloat16)
    c_ptrs = c_ptr + offs_am[:, None] * stride_cm + offs_bn[None, :] * stride_cn
    tl.store(c_ptrs, c, mask=(offs_am[:, None] < M) & (offs_bn[None, :] < N))


@triton.jit
def triton_fp8_splitk_kernel(
    a_ptr, b_ptr, c_fp32_ptr,
    sa_ptr, sb_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, SPLIT_K: tl.constexpr,
):
    pid_mn = tl.program_id(0)
    pid_k = tl.program_id(1)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    pid_m = pid_mn // num_pid_n
    pid_n = pid_mn % num_pid_n

    offs_am = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_bn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    k_tiles_total = tl.cdiv(K, BLOCK_K)
    k_tiles_per_split = tl.cdiv(k_tiles_total, SPLIT_K)
    k_start = pid_k * k_tiles_per_split
    k_end = min(k_start + k_tiles_per_split, k_tiles_total)

    a_ptrs = a_ptr + (offs_am[:, None] * stride_am + (k_start * BLOCK_K + offs_k[None, :]) * stride_ak)
    b_ptrs = b_ptr + ((k_start * BLOCK_K + offs_k[:, None]) * stride_bk + offs_bn[None, :] * stride_bn)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for kt in range(k_start, k_end):
        k_mask = (kt * BLOCK_K + offs_k) < K
        a = tl.load(a_ptrs, mask=(offs_am[:, None] < M) & k_mask[None, :], other=0.0)
        b = tl.load(b_ptrs, mask=k_mask[:, None] & (offs_bn[None, :] < N), other=0.0)
        acc = tl.dot(a, b, acc, out_dtype=tl.float32)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk
    scale = tl.load(sa_ptr) * tl.load(sb_ptr)
    acc = acc * scale
    c_ptrs = c_fp32_ptr + offs_am[:, None] * stride_cm + offs_bn[None, :] * stride_cn
    tl.atomic_add(c_ptrs, acc, mask=(offs_am[:, None] < M) & (offs_bn[None, :] < N))


def triton_fp8_call(a_q, b_q, sa, sb):
    M, K = a_q.shape
    _, N = b_q.shape
    out = torch.empty((M, N), device=a_q.device, dtype=torch.bfloat16)
    grid = lambda META: (triton.cdiv(M, META["BLOCK_M"]) * triton.cdiv(N, META["BLOCK_N"]),)
    triton_fp8_gemm_auto[grid](
        a_q, b_q, out, sa, sb, M, N, K,
        a_q.stride(0), a_q.stride(1), b_q.stride(0), b_q.stride(1), out.stride(0), out.stride(1)
    )
    return out


def triton_fp8_splitk_call(a_q, b_q, sa, sb, split_k=8):
    M, K = a_q.shape
    _, N = b_q.shape
    acc = torch.zeros((M, N), device=a_q.device, dtype=torch.float32)
    BM, BN, BK = 128, 128, 64
    grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN), split_k)
    triton_fp8_splitk_kernel[grid](
        a_q, b_q, acc, sa, sb, M, N, K,
        a_q.stride(0), a_q.stride(1), b_q.stride(0), b_q.stride(1), acc.stride(0), acc.stride(1),
        BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK, SPLIT_K=split_k, num_stages=3, num_warps=4
    )
    return acc.to(torch.bfloat16)


def bench(fn, warmup=15, iters=60):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters


def main():
    print("Device:", torch.cuda.get_device_name(0), "CC:", torch.cuda.get_device_capability(0))
    print("Torch:", torch.__version__, "Triton:", triton.__version__)

    shapes = [
        ("100M FFN fwd (32768x2048x768)",   32768, 2048,   768, False),
        ("100M FFN dW  (2048x768x32768)",    2048,  768, 32768, True),
        ("100M QKV fwd (32768x768x768)",    32768,  768,   768, False),
        ("100M QKV dW  (768x768x32768)",      768,  768, 32768, True),
        ("20M  FFN fwd (32768x1664x512)",   32768, 1664,   512, False),
        ("20M  FFN dW  (1664x512x32768)",    1664,  512, 32768, True),
        ("20M  FFN640f (32768x1792x640)",   32768, 1792,   640, False),
        ("20M  FFN640dW(1792x640x32768)",    1792,  640, 32768, True),
        ("LM head E128 (32768x50304x128)",  32768, 50304,  128, False),
        ("LM head E768 (16384x50304x768)",  16384, 50304,  768, False),
    ]

    hdr = f"{'Shape':32s} | {'cuBLAS BF16':>11s} | {'Triton BF16':>11s} | {'cuBLASLt8s':>10s} | {'cuBLASLt8f':>10s} | {'Triton FP8':>10s} | {'Triton8SK':>10s} | {'Best/cuB':>8s}"
    print("\n" + hdr)
    print("-" * len(hdr))
    results = []

    for label, M, N, K, try_sk in shapes:
        flops = 2.0 * M * N * K
        A = torch.randn((M, K), device="cuda", dtype=torch.bfloat16) * 0.1
        B = torch.randn((N, K), device="cuda", dtype=torch.bfloat16) * 0.1
        Bt = B.t()

        t_cublas = bench(lambda: torch.matmul(A, Bt))
        tf_cublas = flops / (t_cublas * 1e9)

        def _mm(x, y):
            return torch.matmul(x, y)
        mm_bf16 = torch.compile(_mm, mode="max-autotune-no-cudagraphs")
        t_tbf16 = bench(lambda: mm_bf16(A, Bt), warmup=10, iters=50)
        tf_tbf16 = flops / (t_tbf16 * 1e9)

        sa = torch.tensor(1.0 / 448.0, device="cuda", dtype=torch.float32)
        sb = torch.tensor(1.0 / 448.0, device="cuda", dtype=torch.float32)
        Aq = A.to(torch.float8_e4m3fn)
        Bq_col = B.to(torch.float8_e4m3fn).t()

        t_fp8s = bench(lambda: torch._scaled_mm(Aq, Bq_col, scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16, use_fast_accum=False))
        tf_fp8s = flops / (t_fp8s * 1e9)

        t_fp8f = bench(lambda: torch._scaled_mm(Aq, Bq_col, scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16, use_fast_accum=True))
        tf_fp8f = flops / (t_fp8f * 1e9)

        t_tfp8 = bench(lambda: triton_fp8_call(Aq, Bq_col, sa, sb), warmup=10, iters=50)
        tf_tfp8 = flops / (t_tfp8 * 1e9)

        if try_sk:
            t_sk = bench(lambda: triton_fp8_splitk_call(Aq, Bq_col, sa, sb, split_k=8), warmup=10, iters=50)
            tf_sk = flops / (t_sk * 1e9)
            sk_str = f"{tf_sk:7.1f} TF"
        else:
            tf_sk = 0.0
            sk_str = "       -  "

        best_tf = max(tf_tbf16, tf_fp8s, tf_fp8f, tf_tfp8, tf_sk)
        print(f"{label:32s} | {tf_cublas:8.1f} TF | {tf_tbf16:8.1f} TF | {tf_fp8s:7.1f} TF | {tf_fp8f:7.1f} TF | {tf_tfp8:7.1f} TF | {sk_str} | {best_tf/tf_cublas:7.2f}x", flush=True)
        results.append({
            "shape": label, "M": M, "N": N, "K": K,
            "cublas_bf16_tflops": round(tf_cublas, 1),
            "triton_bf16_tflops": round(tf_tbf16, 1),
            "cublaslt_fp8_strict_tflops": round(tf_fp8s, 1),
            "cublaslt_fp8_fast_tflops": round(tf_fp8f, 1),
            "triton_fp8_tflops": round(tf_tfp8, 1),
            "triton_fp8_splitk_tflops": round(tf_sk, 1) if try_sk else None,
            "best_speedup_vs_cublas": round(best_tf / tf_cublas, 2),
        })

    out_p = ROOT / "benchmarks" / "triton_100m_gemm.json"
    out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved GEMM shootout -> {out_p}")


if __name__ == "__main__":
    main()
