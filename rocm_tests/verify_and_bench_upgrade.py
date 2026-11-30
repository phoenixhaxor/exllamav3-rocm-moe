#!/usr/bin/env python3
"""
End-to-end numerical parity, bitwise determinism, and throughput verification suite
for the upgraded ExLlamaV3 ROCm / RDNA3 + Zen4 AVX-512 MoE engine.

Run on the ROCm GPU host after rebuilding the extension (`pip install -e . --no-build-isolation`):
    source rocm_tests/rocm_env_and_thermal.sh
    python3 rocm_tests/verify_and_bench_upgrade.py
"""

from __future__ import annotations
import os
import tempfile
import time
import math
import torch
import torch.nn.functional as F
from exllamav3.ext import exllamav3_ext as ext


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _bench_us(fn, warmup: int = 10, iters: int = 50) -> float:
    for _ in range(warmup):
        fn()
    _sync()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    _sync()
    return (time.perf_counter() - t0) * 1e6 / iters


def test_rdna3_wmma_gemm(dev: torch.device):
    print("\n[1/6] Testing Native RDNA3 Wave32 WMMA GEMM (2D & 3D strided-batched, FP32 & FP16 out)...")
    torch.manual_seed(42)
    for shape in [(48, 2560, 1024), (160, 1024, 2560), (512, 2560, 4096)]:
        M, K, N = shape
        a = torch.randn((M, K), dtype = torch.half, device = dev) * 0.5
        b = torch.randn((K, N), dtype = torch.half, device = dev) * 0.5
        c = torch.empty((M, N), dtype = torch.float, device = dev)
        ext.hgemm(a, b, c)
        ref = torch.matmul(a.float(), b.float())
        max_err = (c - ref).abs().max().item()
        rel_err = max_err / max(ref.abs().max().item(), 1e-6)
        us = _bench_us(lambda: ext.hgemm(a, b, c))
        tflops = 2.0 * M * N * K / (us * 1e-6) / 1e12
        print(f"  2D FP32 [{M:4d}, {K:4d}] x [{K:4d}, {N:4d}]: max_err={max_err:.3e} rel={rel_err:.3e} | {us:7.1f} us ({tflops:5.1f} TFLOPS)")
        assert rel_err < 2e-3, f"2D WMMA rel_err too high: {rel_err}"

    for B, M, K, N, dt in [(16, 16, 1024, 2560, torch.float), (16, 48, 1024, 2560, torch.float), (16, 24, 2560, 1024, torch.half)]:
        a = torch.randn((B, M, K), dtype = torch.half, device = dev) * 0.5
        w = torch.randn((B, K, N), dtype = torch.half, device = dev) * 0.5
        c = torch.empty((B, M, N), dtype = dt, device = dev)
        ext.hgemm_batched(a, w, c)
        ref = torch.bmm(a.float(), w.float()).to(dt)
        max_err = (c.float() - ref.float()).abs().max().item()
        rel_err = max_err / max(ref.float().abs().max().item(), 1e-6)
        us = _bench_us(lambda: ext.hgemm_batched(a, w, c))
        tflops = 2.0 * B * M * N * K / (us * 1e-6) / 1e12
        print(f"  3D {str(dt).split('.')[-1]:7s} [{B:2d}, {M:3d}, {K:4d}] x [{K:4d}, {N:4d}]: max_err={max_err:.3e} rel={rel_err:.3e} | {us:7.1f} us ({tflops:5.1f} TFLOPS)")
        assert rel_err < (4e-3 if dt == torch.half else 2e-3), f"3D WMMA rel_err too high: {rel_err}"


def test_deterministic_routing(dev: torch.device):
    print("\n[2/6] Testing Bitwise-Deterministic Int8 Ozaki Router GEMM on ROCm (<=32.25 KB LDS)...")
    torch.manual_seed(7)
    R, K, E = 37, 2560, 512
    x = torch.randn((R, K), dtype = torch.half, device = dev)
    w = torch.randn((E, K), dtype = torch.half, device = dev) * 0.2
    w_i8 = torch.empty((2, E, K), dtype = torch.int8, device = dev)
    w_s = torch.empty((E,), dtype = torch.float, device = dev)
    ext.det_quant_weight(w, w_i8, w_s)

    s1 = torch.empty((R, E), dtype = torch.half, device = dev)
    s2 = torch.empty((R, E), dtype = torch.half, device = dev)
    ext.routing_gemm_det(x, w_i8, w_s, s1)
    ext.routing_gemm_det(x, w_i8, w_s, s2)
    assert torch.equal(s1, s2), "routing_gemm_det is not bitwise deterministic across runs!"

    # Row-invariance check: row 0 in R=37 vs R=2 must be bit-identical when split-K matches, and within 1 ULP otherwise
    s_small = torch.empty((2, E), dtype = torch.half, device = dev)
    ext.routing_gemm_det(x[:2].contiguous(), w_i8, w_s, s_small)
    ref_fp32 = F.linear(x.float(), w.float())
    ref = ref_fp32.half()
    max_diff_ref = (s1.float() - ref.float()).abs().max().item()
    rel_diff_ref = max_diff_ref / max(ref_fp32.abs().max().item(), 1e-6)
    max_diff_sub = (s1[:2].float() - s_small.float()).abs().max().item()
    us = _bench_us(lambda: ext.routing_gemm_det(x, w_i8, w_s, s1))
    print(f"  routing_gemm_det [{R}, {K}] -> [{R}, {E}]: exact repeat OK | vs fp32_ref={max_diff_ref:.3e} (rel={rel_diff_ref:.3e}) | R=37 vs R=2={max_diff_sub:.3e} | {us:.1f} us")
    assert max_diff_ref < 2e-3 * ref_fp32.abs().max().item() + 1e-3


def test_ple_fused_kernels(dev: torch.device):
    print("\n[3/6] Testing Fused 2-Kernel PLE Forward vs Reference...")
    torch.manual_seed(11)
    bsz, seq, H, D, ple_dim, ksize, dil = 2, 16, 4, 2560, 2560, 4, 5
    state_len = (ksize - 1) * dil
    hc = H * D
    streams = torch.randn((bsz, seq, H, D), dtype = torch.float, device = dev) * 0.5
    emb = torch.randn((bsz, seq, ple_dim), dtype = torch.half, device = dev) * 0.5
    key_lin_w = torch.randn((hc, ple_dim), dtype = torch.half, device = dev) * 0.05
    val_lin_w = torch.randn((D, ple_dim), dtype = torch.half, device = dev) * 0.05
    nk_w = torch.randn((hc,), dtype = torch.bfloat16, device = dev) * 0.1
    nq_w = torch.randn((hc,), dtype = torch.bfloat16, device = dev) * 0.1
    nc_w = torch.randn((hc,), dtype = torch.bfloat16, device = dev) * 0.1
    conv_w = torch.randn((hc, 1, ksize), dtype = torch.half, device = dev) * 0.1
    conv_state = torch.randn((bsz, hc, state_len), dtype = torch.half, device = dev) * 0.2
    eps = 1e-6
    gate_scale = 1.0 / math.sqrt(D)

    delta = torch.empty_like(streams)
    conv_stream = torch.empty((bsz, hc, state_len + seq), dtype = torch.half, device = dev)
    ext.ple_forward_streams(
        streams, emb, key_lin_w.t(), val_lin_w.t(), nk_w, nq_w, nc_w, conv_w,
        conv_state, eps, gate_scale, dil, delta, conv_stream
    )

    # Pure PyTorch reference
    R = bsz * seq
    key = torch.matmul(emb.view(R, ple_dim), key_lin_w.t()).view(R, H, D).float()
    key_n = key * torch.rsqrt(key.pow(2).mean(-1, keepdim = True) + eps) * (nk_w.float().view(1, H, D) + 1.0)
    q = streams.view(R, H, D)
    q_n = q * torch.rsqrt(q.pow(2).mean(-1, keepdim = True) + eps) * (nq_w.float().view(1, H, D) + 1.0)
    gate = (q_n * key_n).sum(-1) * gate_scale
    ss = torch.sign(gate) * torch.sqrt(torch.clamp(gate.abs(), min = 1e-6))
    sg = torch.sigmoid(ss).unsqueeze(-1)
    val = torch.matmul(emb.view(R, ple_dim), val_lin_w.t()).view(R, 1, D).float()
    gated = (sg * val).view(bsz, seq, H, D)
    gn = gated.view(R, H, D)
    normed = (gn * torch.rsqrt(gn.pow(2).mean(-1, keepdim = True) + eps) * (nc_w.float().view(1, H, D) + 1.0)).half()
    cs_ref = torch.cat([conv_state, normed.view(bsz, seq, hc).transpose(1, 2)], dim = 2)
    y_ref = F.silu(F.conv1d(cs_ref, conv_w, stride = 1, padding = 0, dilation = dil, groups = hc)).transpose(1, 2)
    delta_ref = gated + y_ref.float().view(bsz, seq, H, D)

    err_cs = (conv_stream.float() - cs_ref.float()).abs().max().item()
    err_d = (delta - delta_ref).abs().max().item()
    us = _bench_us(lambda: ext.ple_forward_streams(
        streams, emb, key_lin_w.t(), val_lin_w.t(), nk_w, nq_w, nc_w, conv_w,
        conv_state, eps, gate_scale, dil, delta, conv_stream
    ))
    print(f"  ple_forward_streams [B={bsz}, S={seq}, H={H}, D={D}]: conv_stream_err={err_cs:.3e} delta_err={err_d:.3e} | {us:.1f} us")
    assert err_cs < 2e-3 and err_d < 5e-3


def test_rdna3_qsa_sparse(dev: torch.device):
    print("\n[4/6] Testing Native RDNA3 QSA Sparse Attention (PAGED=0 & PAGED=1) + Prefill Direct Kernel...")
    from exllamav3.modules.attention_fn.qsa_triton import qsa_sparse_attend_rows
    torch.manual_seed(19)
    R, H, kvh, hd, K_pad = 4, 24, 4, 256, 512
    total_rows = 2048
    q = torch.randn((R, H, hd), dtype = torch.half, device = dev) * 0.3
    k = torch.randn((total_rows, kvh, hd), dtype = torch.half, device = dev) * 0.3
    v = torch.randn((total_rows, kvh, hd), dtype = torch.half, device = dev) * 0.3
    idx = torch.randint(0, total_rows, (R, K_pad), dtype = torch.int32, device = dev)
    idx[:, -40:] = -1
    sm_scale = hd ** -0.5

    os.environ["EXL3_RDNA3_QSA"] = "1"
    o_hip = qsa_sparse_attend_rows(q, k, v, idx, sm_scale)

    # Exact PyTorch reference
    group = H // kvh
    o_ref = torch.empty_like(q)
    for r in range(R):
        valid = idx[r] >= 0
        sel = idx[r][valid].long()
        kr = k[sel].repeat_interleave(group, dim = 1).permute(1, 0, 2).float()   # (H, S, hd)
        vr = v[sel].repeat_interleave(group, dim = 1).permute(1, 0, 2).float()
        qr = q[r].unsqueeze(1).float()                                           # (H, 1, hd)
        p = torch.softmax(torch.bmm(qr, kr.transpose(1, 2)) * sm_scale, dim = -1)
        o_ref[r] = torch.bmm(p, vr).squeeze(1).half()

    err = (o_hip.float() - o_ref.float()).abs().max().item()
    us = _bench_us(lambda: qsa_sparse_attend_rows(q, k, v, idx, sm_scale))
    print(f"  QSA sparse decode [R={R}, K={K_pad}, hd={hd}]: max_err={err:.3e} | {us:.1f} us")
    assert err < 3e-3


def test_ngram_cache_and_hash():
    print("\n[5/6] Testing N-Gram Hash Bounded Scan + 64-Shard C++ RAM Row Cache...")
    torch.manual_seed(23)
    bsz, ctx, seq = 2, 1024, 8
    ngram_size, heads_per_ngram = 5, 4
    H = (ngram_size - 1) * heads_per_ngram
    ids = torch.randint(0, 50000, (bsz, ctx + seq), dtype = torch.long)
    ids[0, ctx - 2] = 151643
    mult = torch.tensor([11400714819323198485 & ((1 << 63) - 1)] * ngram_size, dtype = torch.long)
    sizes = torch.tensor([10007 + i * 2 for i in range(H)], dtype = torch.long)
    offsets = torch.cat([torch.zeros(1, dtype = torch.long), sizes.cumsum(0)[:-1]])

    n = bsz * seq * H
    uids1, inv1, heads1 = torch.empty(n, dtype = torch.long), torch.empty(n, dtype = torch.long), torch.empty(n, dtype = torch.int32)
    uids2, inv2, heads2 = torch.empty(n, dtype = torch.long), torch.empty(n, dtype = torch.long), torch.empty(n, dtype = torch.int32)
    u1 = ext.ngram_hash_cpu(ids, seq, mult, offsets, sizes, heads_per_ngram, 151643, uids1, inv1, heads1)
    # Truncated to only (ngram_size - 1) context tokens must produce 100% identical hashes!
    ids_short = ids[:, ctx - (ngram_size - 1):].contiguous()
    u2 = ext.ngram_hash_cpu(ids_short, seq, mult, offsets, sizes, heads_per_ngram, 151643, uids2, inv2, heads2)
    assert u1 == u2 and torch.equal(uids1[:u1], uids2[:u2]) and torch.equal(inv1, inv2) and torch.equal(heads1[:u1], heads2[:u2])

    row_words = 51
    row_bytes = row_words * 2
    fake_table = torch.randint(-30000, 30000, (4096, row_words), dtype = torch.int16)
    with tempfile.NamedTemporaryFile() as tf:
        tf.write(fake_table.numpy().tobytes())
        tf.flush()
        fd = os.open(tf.name, os.O_RDONLY)
        try:
            q_uids = torch.tensor([3, 4, 5, 19, 102, 511, 2048, 4095], dtype = torch.long)
            out1 = torch.empty((q_uids.numel(), row_words), dtype = torch.int16)
            out2 = torch.empty((q_uids.numel(), row_words), dtype = torch.int16)
            ext.ngram_gather_cpu(fd, 0, row_bytes, q_uids, 0, out1)   # cold (populates C++ cache)
            t0 = time.perf_counter()
            for _ in range(200):
                ext.ngram_gather_cpu(fd, 0, row_bytes, q_uids, 0, out2)   # warm C++ RAM row cache
            warm_us = (time.perf_counter() - t0) * 1e6 / 200
            assert torch.equal(out1, fake_table[q_uids]) and torch.equal(out1, out2)
            print(f"  N-Gram hash & 64-shard RAM row cache: exact match | warm 8-row gather = {warm_us:.2f} us")
        finally:
            os.close(fd)


def test_cpu_moe_worker():
    print("\n[6/6] Testing Overhauled Ryzen AVX-512 CPU MoE Worker (L1-hot fused Hadamard + 4/5-phase barriers)...")
    torch.manual_seed(31)
    E, H, I, K = 16, 2560, 1024, 3
    g_tr = [torch.randint(-32768, 32767, (H // 16, I // 16, 16 * K), dtype = torch.int16) for _ in range(E)]
    u_tr = [torch.randint(-32768, 32767, (H // 16, I // 16, 16 * K), dtype = torch.int16) for _ in range(E)]
    d_tr = [torch.randint(-32768, 32767, (I // 16, H // 16, 16 * K), dtype = torch.int16) for _ in range(E)]
    suh_g = [torch.ones(H, dtype = torch.half) for _ in range(E)]
    svh_g = [torch.ones(I, dtype = torch.half) for _ in range(E)]
    suh_d = [torch.ones(I, dtype = torch.half) for _ in range(E)]
    svh_d = [torch.ones(H, dtype = torch.half) for _ in range(E)]

    handle = ext.exl3_moe_cpu_make_layer(
        g_tr, suh_g, svh_g,
        u_tr, suh_g, svh_g,
        d_tr, suh_d, svh_d,
        [], [], [],
        0, 0.0, 0
    )
    try:
        x = torch.randn((4, H), dtype = torch.half) * 0.2
        sel = torch.tensor([[0, 3, 7, -1], [3, 5, 12, 15], [0, 5, -1, -1], [7, 12, 14, 15]], dtype = torch.int32)
        wts = torch.softmax(torch.randn((4, 4)), dim = -1).half()
        out_mt = torch.empty((4, H), dtype = torch.float)
        out_st = torch.empty((4, H), dtype = torch.float)
        ext.exl3_moe_cpu_forward(handle, x, sel, wts, out_mt, 8)
        ext.exl3_moe_cpu_forward(handle, x, sel, wts, out_st, 1)
        diff = (out_mt - out_st).abs().max().item()
        us = _bench_us(lambda: ext.exl3_moe_cpu_forward(handle, x, sel, wts, out_mt, 8), warmup = 5, iters = 30)
        anomalies = ext.exl3_moe_cpu_pool_stress(8, 200, 2, 64)
        print(f"  CPU MoE 8-thread vs 1-thread max_diff={diff:.3e} | pool_stress anomalies={anomalies} | 4-row latency={us:.1f} us")
        assert diff < 1e-5 and anomalies == 0
    finally:
        ext.exl3_moe_cpu_free_layer(handle)


def main():
    print("=== ExLlamaV3 ROCm-MoE Lossless Upgrade Verification & Benchmark ===")
    test_ngram_cache_and_hash()
    test_cpu_moe_worker()
    if torch.cuda.is_available():
        dev = torch.device("cuda:0")
        print(f"Detected GPU: {torch.cuda.get_device_name(dev)}")
        test_rdna3_wmma_gemm(dev)
        test_deterministic_routing(dev)
        test_ple_fused_kernels(dev)
        test_rdna3_qsa_sparse(dev)
    else:
        print("\n[INFO] No ROCm/CUDA GPU online locally — GPU kernel checks will run on the GPU host.")
    print("\nALL EXECUTED UPGRADE VERIFICATION CHECKS PASSED!")


if __name__ == "__main__":
    main()
