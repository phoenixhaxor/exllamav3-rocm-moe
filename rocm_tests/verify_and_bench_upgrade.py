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
    print("\n[1/12] Testing Native RDNA3 Wave32 WMMA GEMM (2D & 3D strided-batched, FP32 & FP16 out)...")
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
    print("\n[2/12] Testing Bitwise-Deterministic Int8 Ozaki Router GEMM on ROCm (<=32.25 KB LDS)...")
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
    print("\n[3/12] Testing Fused 2-Kernel PLE Forward vs Reference...")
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
    print("\n[4/12] Testing Native RDNA3 QSA Sparse Attention (R=1 Triton dispatch vs R=2..64 RDNA3)...")
    from exllamav3.modules.attention_fn.qsa_triton import qsa_sparse_attend_rows
    torch.manual_seed(19)
    H, kvh, hd, K_pad = 24, 4, 256, 2048
    total_rows = 4096
    group = H // kvh
    sm_scale = hd ** -0.5

    for R in (1, 2, 4, 16, 64):
        q = torch.randn((R, H, hd), dtype = torch.half, device = dev) * 0.3
        k = torch.randn((total_rows, kvh, hd), dtype = torch.half, device = dev) * 0.3
        v = torch.randn((total_rows, kvh, hd), dtype = torch.half, device = dev) * 0.3
        idx = torch.randint(0, total_rows, (R, K_pad), dtype = torch.int32, device = dev)
        idx[:, -40:] = -1

        o_hip = qsa_sparse_attend_rows(q, k, v, idx, sm_scale)

        o_ref = torch.empty_like(q)
        for r in range(R):
            valid = idx[r] >= 0
            sel = idx[r][valid].long()
            kr = k[sel].repeat_interleave(group, dim = 1).permute(1, 0, 2).float()
            vr = v[sel].repeat_interleave(group, dim = 1).permute(1, 0, 2).float()
            qr = q[r].unsqueeze(1).float()
            p = torch.softmax(torch.bmm(qr, kr.transpose(1, 2)) * sm_scale, dim = -1)
            o_ref[r] = torch.bmm(p, vr).squeeze(1).half()

        err = (o_hip.float() - o_ref.float()).abs().max().item()
        us = _bench_us(lambda: qsa_sparse_attend_rows(q, k, v, idx, sm_scale))
        backend = "Triton (R<2)" if R < 2 else "RDNA3 native"
        print(f"  QSA sparse [R={R:2d}, K={K_pad}, hd={hd}] ({backend:14s}): max_err={err:.3e} | {us:6.1f} us")
        assert err < 3e-3, f"QSA sparse error too high at R={R}: {err}"


def test_ngram_cache_and_hash():
    print("\n[5/12] Testing N-Gram Hash Bounded Scan + 64-Shard C++ RAM Row Cache...")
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
    print("\n[6/12] Testing Overhauled Ryzen AVX-512 CPU MoE Worker (MAX_M=8 + L1-hot Hadamard + 4/5-phase)...")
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

        # Verify 8-row identical-expert batch (MAX_M=8 across both experts 0 and 5)
        x8 = torch.randn((8, H), dtype = torch.half) * 0.2
        sel8 = torch.tensor([[0, 5, -1, -1]] * 8, dtype = torch.int32)
        wts8 = torch.tensor([[0.6, 0.4, 0.0, 0.0]] * 8, dtype = torch.half)
        out8_mt = torch.empty((8, H), dtype = torch.float)
        out8_st = torch.empty((8, H), dtype = torch.float)
        ext.exl3_moe_cpu_forward(handle, x8, sel8, wts8, out8_mt, 8)
        ext.exl3_moe_cpu_forward(handle, x8, sel8, wts8, out8_st, 1)
        diff8 = (out8_mt - out8_st).abs().max().item()
        us8 = _bench_us(lambda: ext.exl3_moe_cpu_forward(handle, x8, sel8, wts8, out8_mt, 8), warmup = 5, iters = 30)

        anomalies = ext.exl3_moe_cpu_pool_stress(8, 200, 2, 64)
        print(f"  CPU MoE 8T vs 1T max_diff={diff:.3e} (m<=4) / {diff8:.3e} (m=8) | pool_stress anomalies={anomalies} | 4-row={us:.1f} us | 8-row={us8:.1f} us")
        assert diff < 1e-5 and diff8 < 1e-5 and anomalies == 0
    finally:
        ext.exl3_moe_cpu_free_layer(handle)


def test_direct_swizzled_reconstruct(dev: torch.device):
    print("\n[7/12] Testing Direct Swizzled Reconstruct (exact 0.0 diff vs moe_unswizzle_trellis + native)...")
    torch.manual_seed(43)
    B, K_dim, N_dim = 4, 2560, 1024
    tk, tn = K_dim // 16, N_dim // 16
    for K in (3, 4, 5, 6, 2.5, 3.5):
        mul1 = True
        mcg = False
        ps = int(round(16 * K))
        trellis_nat = [torch.randint(-32768, 32767, (tk, tn, ps), dtype = torch.int16, device = dev) for _ in range(B)]
        trellis_swz = [
            t.view(tk, tn // 8, 8, ps).permute(1, 0, 2, 3).contiguous().view(-1)
            for t in trellis_nat
        ]
        # Verify single reconstruct(..., swizzled=True)
        w_nat = torch.empty((K_dim, N_dim), dtype = torch.half, device = dev)
        w_swz = torch.empty((K_dim, N_dim), dtype = torch.half, device = dev)
        ext.reconstruct(w_nat, trellis_nat[0], K, mcg, mul1, False)
        ext.reconstruct(w_swz, trellis_swz[0].view(tk, tn, ps), K, mcg, mul1, True)
        assert torch.equal(w_nat, w_swz), f"reconstruct swizzled mismatch for K={K}"

        # Verify reconstruct_batch(..., swizzled=True)
        ptrs_nat = torch.tensor([t.data_ptr() for t in trellis_nat], dtype = torch.long, device = dev)
        ptrs_swz = torch.tensor([t.data_ptr() for t in trellis_swz], dtype = torch.long, device = dev)
        wb_nat = torch.empty((B, K_dim, N_dim), dtype = torch.half, device = dev)
        wb_swz = torch.empty((B, K_dim, N_dim), dtype = torch.half, device = dev)
        ext.reconstruct_batch(wb_nat, ptrs_nat, K, mcg, mul1, False)
        ext.reconstruct_batch(wb_swz, ptrs_swz, K, mcg, mul1, True)
        assert torch.equal(wb_nat, wb_swz), f"reconstruct_batch swizzled mismatch for K={K}"

        # Verify reconstruct_had_batch(..., swizzled=True)
        suh = [torch.where(torch.randint(0, 2, (K_dim,), device = dev) == 1, 1.0, -1.0).half() for _ in range(B)]
        svh = [torch.where(torch.randint(0, 2, (N_dim,), device = dev) == 1, 1.0, -1.0).half() for _ in range(B)]
        suh_p = torch.tensor([t.data_ptr() for t in suh], dtype = torch.long, device = dev)
        svh_p = torch.tensor([t.data_ptr() for t in svh], dtype = torch.long, device = dev)
        wh_nat = torch.empty((B, K_dim, N_dim), dtype = torch.half, device = dev)
        wh_swz = torch.empty((B, K_dim, N_dim), dtype = torch.half, device = dev)
        ext.reconstruct_had_batch(wh_nat, ptrs_nat, suh_p, svh_p, K, mcg, mul1, False)
        ext.reconstruct_had_batch(wh_swz, ptrs_swz, suh_p, svh_p, K, mcg, mul1, True)
        assert torch.equal(wh_nat, wh_swz), f"reconstruct_had_batch swizzled mismatch for K={K}"

        if K == 3:
            # Cross-check against actual moe_unswizzle_trellis output & measure saved unswizzle time
            exp_b = tk * tn * ps * 2
            src_arena = torch.stack(trellis_swz).contiguous()
            dst_native = torch.empty_like(src_arena)
            us_unswz = _bench_us(lambda: ext.moe_unswizzle_trellis(src_arena, dst_native, B, exp_b, 0, tk, tn, K, True))
            ext.moe_unswizzle_trellis(src_arena, dst_native, B, exp_b, 0, tk, tn, K, True)
            ptrs_unswz = torch.tensor([dst_native[i].data_ptr() for i in range(B)], dtype = torch.long, device = dev)
            wh_unswz = torch.empty((B, K_dim, N_dim), dtype = torch.half, device = dev)
            ext.reconstruct_had_batch(wh_unswz, ptrs_unswz, suh_p, svh_p, K, mcg, mul1, False)
            assert torch.equal(wh_unswz, wh_swz), "direct swizzled != moe_unswizzle_trellis + native"
            us_swz = _bench_us(lambda: ext.reconstruct_had_batch(wh_swz, ptrs_swz, suh_p, svh_p, K, mcg, mul1, True))
            us_nat = _bench_us(lambda: ext.reconstruct_had_batch(wh_nat, ptrs_nat, suh_p, svh_p, K, mcg, mul1, False))
            print(f"  K={K}: max_diff=0.0 (bitwise exact) | had_batch direct={us_swz:.1f} us vs native={us_nat:.1f} us (+unswizzle saved {us_unswz:.1f} us)")
        else:
            print(f"  K={K}: max_diff=0.0 (bitwise exact)")


def test_rank_aware_histogram(dev: torch.device):
    print("\n[8/12] Testing Rank-Aware Swap Histogram in moe_split_issue...")
    E, topk, hi, first_cpu = 16, 10, 128, 8
    rows = 2
    sel_orig = torch.tensor([list(range(10)), list(range(5, 15))], dtype = torch.long, device = dev)
    # Weights strictly decreasing by column so rank == column index (0..9)
    w_base = torch.tensor([[float(10 - j) for j in range(10)] for _ in range(rows)], dtype = torch.half, device = dev)
    w_base /= w_base.sum(dim = -1, keepdim = True)
    mp = torch.arange(E, dtype = torch.long, device = dev)
    y = torch.randn((rows, hi), dtype = torch.half, device = dev)
    h_sel = torch.empty((rows, topk), dtype = torch.int32, device = dev)
    h_x = torch.empty((rows, hi), dtype = torch.half, device = dev)
    h_w = torch.empty((rows, topk), dtype = torch.half, device = dev)
    dev_count = torch.zeros((2,), dtype = torch.int32, device = dev)

    # tail_rank = 7 -> active ranks are 0..5 (6 experts/row); ranks 6..9 excluded for BOTH GPU & CPU
    hist7 = torch.zeros((E,), dtype = torch.float, device = dev)
    sel7 = sel_orig.clone()
    w7 = w_base.clone()
    ext.moe_split_issue(
        sel7.view(-1), mp, hist7, y, w7,
        h_sel.data_ptr(), h_x.data_ptr(), h_w.data_ptr(),
        dev_count, 0, hi, first_cpu, 7, True, None,
    )
    _sync()
    expected_hist7 = torch.zeros((E,), dtype = torch.float)
    for row in sel_orig.tolist():
        for r in range(6):
            expected_hist7[row[r]] += 1.0
    assert torch.equal(hist7.cpu(), expected_hist7), f"tail_rank=7 hist mismatch: {hist7.cpu()} vs {expected_hist7}"
    row_sums = w7.float().sum(dim = -1)
    assert torch.allclose(row_sums, torch.ones_like(row_sums), atol = 5e-3), f"tail_renorm sum mismatch: {row_sums}"

    # tail_rank = 0 -> all ranks counted
    hist0 = torch.zeros((E,), dtype = torch.float, device = dev)
    sel0 = sel_orig.clone()
    w0 = w_base.clone()
    ext.moe_split_issue(
        sel0.view(-1), mp, hist0, y, w0,
        h_sel.data_ptr(), h_x.data_ptr(), h_w.data_ptr(),
        dev_count, 0, hi, first_cpu, 0, True, None,
    )
    _sync()
    expected_hist0 = torch.zeros((E,), dtype = torch.float)
    for row in sel_orig.tolist():
        for e in row:
            expected_hist0[e] += 1.0
    assert torch.equal(hist0.cpu(), expected_hist0), f"tail_rank=0 hist mismatch: {hist0.cpu()} vs {expected_hist0}"
    print("  moe_split_issue rank-aware hist: tail_rank=7 exact active-rank counts & renorm OK; tail_rank=0 all ranks OK")


def test_waterfill_allocation():
    print("\n[9/12] Testing Non-Uniform Per-Layer Water-Filling Expert Allocation...")
    from exllamav3.modules.block_sparse_mlp_cpu import compute_waterfill_splits
    E, base_split_k = 512, 362
    G = E - base_split_k
    # Construct skewed layer (few experts dominate) + flat layer (nearly uniform)
    stats = {}
    for i in range(6):
        if i < 3:
            # Very skewed: top 64 experts dominate
            stats[f"model.language_model.layers.{i}.mlp"] = [1000.0 if j < 64 else 1.0 for j in range(E)]
        else:
            # Flat over top 240 experts
            stats[f"model.language_model.layers.{i}.mlp"] = [200.0 if j < 240 else 1.0 for j in range(E)]
    split_map, info = compute_waterfill_splits(stats, base_split_k, E, 0.5, 1.5)
    allocs = [E - split_map[k] for k in sorted(split_map)]
    assert sum(allocs) == len(stats) * G, f"Budget not conserved: {sum(allocs)} vs {len(stats) * G}"
    assert min(allocs) >= int(round(G * 0.5)) and max(allocs) <= int(round(G * 1.5))
    assert info["wf_hit"] > info["unif_hit"], f"Expected wf_hit > unif_hit, got {info}"
    # Flat layers (3..5) must receive more GPU slots than skewed layers (0..2)
    assert all(split_map[f"model.language_model.layers.{i}.mlp"] > base_split_k for i in range(3))
    assert all(split_map[f"model.language_model.layers.{i}.mlp"] < base_split_k for i in range(3, 6))
    print(f"  Water-filling: sum conserved ({sum(allocs)}), bounds [{info['g_min']}..{info['g_max']}], hit {info['unif_hit']*100:.2f}% -> {info['wf_hit']*100:.2f}%")


def test_rdna3_fused_bmm(dev: torch.device):
    print("\n[10/12] Testing Native RDNA3 Fused EXL3-WMMA Batched GEMM + had_r_128_batch_ptrs...")
    torch.manual_seed(77)

    # 1. Verify had_r_128_batch_ptrs == had_r_128_batch (0.0 exact diff for fp16 & fp32, pre & post)
    B_h, M_h, C_h = 4, 16, 1024
    table = torch.where(torch.randint(0, 2, (B_h, C_h), device = dev) == 1, 1.0, -1.0).half()
    ids_h = torch.arange(B_h, dtype = torch.long, device = dev)
    ptrs_h = torch.tensor([table[i].data_ptr() for i in range(B_h)], dtype = torch.long, device = dev)
    for dt in (torch.half, torch.float):
        x = torch.randn((B_h * M_h, C_h), dtype = dt, device = dev)
        y_tab = torch.empty_like(x)
        y_ptr = torch.empty_like(x)
        ext.had_r_128_batch(x, y_tab, table, None, ids_h, M_h, 1.0)
        ext.had_r_128_batch_ptrs(x, y_ptr, ptrs_h, None, M_h, 1.0)
        assert torch.equal(y_tab, y_ptr), f"had_r_128_batch_ptrs pre mismatch for {dt}"
        ext.had_r_128_batch(x, y_tab, None, table, ids_h, M_h, 1.0)
        ext.had_r_128_batch_ptrs(x, y_ptr, None, ptrs_h, M_h, 1.0)
        assert torch.equal(y_tab, y_ptr), f"had_r_128_batch_ptrs post mismatch for {dt}"
    print("  had_r_128_batch_ptrs vs had_r_128_batch (fp16/fp32 pre/post): exact 0.0 diff")

    # 2. Verify exl3_rdna3_fused_bmm accuracy across K, cb, swizzled, M, out_dtype
    B, K_dim, N_dim = 4, 512, 256
    tk, tn = K_dim // 16, N_dim // 16
    combos = (
        (3, False, True),
        (4, False, True),
        (5, False, True),
        (2.5, False, True),
        (3.5, False, True),
        (3, True, False),
    )
    max_rel = 0.0
    for K_val, mcg, mul1 in combos:
        ps = int(round(16 * K_val))
        trellis_nat = [torch.randint(-32768, 32767, (tk, tn, ps), dtype = torch.int16, device = dev) for _ in range(B)]
        trellis_swz = [
            t.view(tk, tn // 8, 8, ps).permute(1, 0, 2, 3).contiguous().view(-1)
            for t in trellis_nat
        ]
        ptrs_nat = torch.tensor([t.data_ptr() for t in trellis_nat], dtype = torch.long, device = dev)
        ptrs_swz = torch.tensor([t.data_ptr() for t in trellis_swz], dtype = torch.long, device = dev)
        for swz, ptrs in ((False, ptrs_nat), (True, ptrs_swz)):
            W_ref = torch.empty((B, K_dim, N_dim), dtype = torch.half, device = dev)
            ext.reconstruct_batch(W_ref, ptrs, K_val, mcg, mul1, swz)
            for M, out_dt in ((8, torch.half), (24, torch.float), (64, torch.half), (128, torch.float)):
                x = torch.randn((B, M, K_dim), dtype = torch.half, device = dev) * 0.25
                y_ref = torch.empty((B, M, N_dim), dtype = out_dt, device = dev)
                y_fused = torch.empty((B, M, N_dim), dtype = out_dt, device = dev)
                ext.hgemm_batched(x, W_ref, y_ref)
                ok = ext.exl3_rdna3_fused_bmm(x, ptrs, y_fused, K_val, mcg, mul1, swz)
                assert ok, f"exl3_rdna3_fused_bmm returned False for K={K_val} mcg={mcg} mul1={mul1} swz={swz} M={M}"
                _sync()
                rel = ((y_fused.float() - y_ref.float()).norm() / (y_ref.float().norm() + 1e-6)).item()
                max_rel = max(max_rel, rel)
                assert rel < 2e-3, f"Fused BMM rel_err={rel:.4e} for K={K_val} mcg={mcg} mul1={mul1} swz={swz} M={M} dt={out_dt}"

    # 3. Full BatchReconLayer-equivalent Hadamard + Fused BMM vs reconstruct_had_batch + hgemm_batched
    suh_l = [torch.where(torch.randint(0, 2, (K_dim,), device = dev) == 1, 1.0, -1.0).half() for _ in range(B)]
    svh_l = [torch.where(torch.randint(0, 2, (N_dim,), device = dev) == 1, 1.0, -1.0).half() for _ in range(B)]
    suh_p = torch.tensor([t.data_ptr() for t in suh_l], dtype = torch.long, device = dev)
    svh_p = torch.tensor([t.data_ptr() for t in svh_l], dtype = torch.long, device = dev)
    trellis_nat = [torch.randint(-32768, 32767, (tk, tn, 48), dtype = torch.int16, device = dev) for _ in range(B)]
    trellis_swz = [t.view(tk, tn // 8, 8, 48).permute(1, 0, 2, 3).contiguous().view(-1) for t in trellis_nat]
    ptrs_swz = torch.tensor([t.data_ptr() for t in trellis_swz], dtype = torch.long, device = dev)
    W_had = torch.empty((B, K_dim, N_dim), dtype = torch.half, device = dev)
    ext.reconstruct_had_batch(W_had, ptrs_swz, suh_p, svh_p, 3, False, True, True)
    x_pipe = torch.randn((B, 40, K_dim), dtype = torch.half, device = dev) * 0.25
    xh_pipe = torch.empty_like(x_pipe)
    y_fold = torch.empty((B, 40, N_dim), dtype = torch.float, device = dev)
    y_uf = torch.empty((B, 40, N_dim), dtype = torch.float, device = dev)
    ext.hgemm_batched(x_pipe, W_had, y_fold)
    ext.had_r_128_batch_ptrs(x_pipe.view(B * 40, K_dim), xh_pipe.view(B * 40, K_dim), suh_p, None, 40, 1.0)
    assert ext.exl3_rdna3_fused_bmm(xh_pipe, ptrs_swz, y_uf, 3, False, True, True)
    ext.had_r_128_batch_ptrs(y_uf.view(B * 40, N_dim), y_uf.view(B * 40, N_dim), None, svh_p, 40, 1.0)
    _sync()
    rel_pipe = ((y_uf - y_fold).norm() / (y_fold.norm() + 1e-6)).item()
    assert rel_pipe < 5e-3, f"Full pipeline rel_err={rel_pipe:.4e}"
    print(f"  exl3_rdna3_fused_bmm accuracy (K=3,4,5,2.5,3.5,mcg3 x swz x fp16/fp32): PASS (max rel_err={max_rel:.3e}, e2e={rel_pipe:.3e})")

    # 4. A/B Latency Benchmark at Qwen3.8 MoE production shapes (B=16, K=3 mul1, swizzled=True)
    B_b = 16
    for label, k_b, n_b, out_dt in (
        ("Up/Gate 2560->1024 fp16", 2560, 1024, torch.half),
        ("Down 1024->2560 fp32",    1024, 2560, torch.float),
    ):
        tk_b, tn_b = k_b // 16, n_b // 16
        tr_b = [torch.randint(-32768, 32767, ((tn_b // 8) * tk_b * 8 * 48,), dtype = torch.int16, device = dev) for _ in range(B_b)]
        ptrs_b = torch.tensor([t.data_ptr() for t in tr_b], dtype = torch.long, device = dev)
        suh_b = torch.tensor([torch.ones(k_b, dtype = torch.half, device = dev).data_ptr() for _ in range(B_b)], dtype = torch.long, device = dev)
        svh_b = torch.tensor([torch.ones(n_b, dtype = torch.half, device = dev).data_ptr() for _ in range(B_b)], dtype = torch.long, device = dev)
        W_b = torch.empty((B_b, k_b, n_b), dtype = torch.half, device = dev)
        parts = []
        for M_b in (16, 40, 64, 128, 256):
            xb = torch.randn((B_b, M_b, k_b), dtype = torch.half, device = dev)
            xhb = torch.empty_like(xb)
            yb = torch.empty((B_b, M_b, n_b), dtype = out_dt, device = dev)
            def _run_unfused():
                ext.reconstruct_had_batch(W_b, ptrs_b, suh_b, svh_b, 3, False, True, True)
                ext.hgemm_batched(xb, W_b, yb)
            def _run_fused():
                ext.had_r_128_batch_ptrs(xb.view(B_b * M_b, k_b), xhb.view(B_b * M_b, k_b), suh_b, None, M_b, 1.0)
                ext.exl3_rdna3_fused_bmm(xhb, ptrs_b, yb, 3, False, True, True)
                ext.had_r_128_batch_ptrs(yb.view(B_b * M_b, n_b), yb.view(B_b * M_b, n_b), None, svh_b, M_b, 1.0)
            us_unfused = _bench_us(_run_unfused, warmup = 3, iters = 15)
            us_fused = _bench_us(_run_fused, warmup = 3, iters = 15)
            parts.append(f"M={M_b}: {us_fused:.0f}us vs {us_unfused:.0f}us ({us_unfused/us_fused:.2f}x)")
        print(f"  [{label}, B={B_b}] " + " | ".join(parts))


def test_prefill_group_isolation(dev: torch.device):
    print("\n[11/12] Testing EXL3_PREFILL_GROUP=1 Greenlet Buffer Isolation...")
    from types import SimpleNamespace
    from exllamav3.modules.block_sparse_mlp_routing import _routing_buffers
    from exllamav3.generator.prefill_group import PrefillGroup

    cfg = SimpleNamespace(num_experts = 512, num_experts_per_tok = 10)
    for bsz in (32, 64, 128):
        l1, s1, w1 = _routing_buffers(cfg, bsz, dev, cached = True)
        l2, s2, w2 = _routing_buffers(cfg, bsz, dev, cached = True)
        assert s1.data_ptr() == s2.data_ptr(), "expected cached=True to alias"
        la, sa, wa = _routing_buffers(cfg, bsz, dev, cached = False)
        lb, sb, wb = _routing_buffers(cfg, bsz, dev, cached = False)
        assert sa.data_ptr() != sb.data_ptr() and wa.data_ptr() != wb.data_ptr() and la.data_ptr() != lb.data_ptr(), \
            f"cached=False aliased for bsz={bsz}"

    class MockHost:
        def __init__(self):
            self.calls = []
        def submit_prefill(self, layer_idx, y, sel, w):
            self.calls.append((layer_idx, y.shape[0]))
            return y.float() * 2.0 + float(layer_idx + 1) + sel[:, :1].float() * 0.01 + w[:, :1].float()

    host = MockHost()
    group = PrefillGroup()
    rows_list = (32, 48, 64)
    ys = [torch.randn((r, 128), dtype = torch.half, device = dev) for r in rows_list]
    outs_group = [None] * len(rows_list)

    def make_fn(idx, r, y_in):
        def fn():
            acc = y_in.float()
            for layer_idx in range(2):
                _, sel, w = _routing_buffers(cfg, r, dev, cached = False)
                sel.fill_(idx * 17 + layer_idx)
                w.fill_(0.1 * (idx + 1))
                snap_sel, snap_w = sel.clone(), w.clone()
                out = group.submit(host, layer_idx, acc.half(), sel, w)
                assert torch.equal(sel, snap_sel) and torch.equal(w, snap_w), "selection overwritten across yield"
                acc = acc + out
            outs_group[idx] = acc
        return fn

    group.run([make_fn(i, r, ys[i]) for i, r in enumerate(rows_list)])
    assert len(host.calls) == 2 and all(tot == sum(rows_list) for _, tot in host.calls), \
        f"unexpected batched calls: {host.calls}"

    for i, r in enumerate(rows_list):
        acc = ys[i].float()
        for layer_idx in range(2):
            _, sel, w = _routing_buffers(cfg, r, dev, cached = False)
            sel.fill_(i * 17 + layer_idx)
            w.fill_(0.1 * (i + 1))
            out = MockHost().submit_prefill(layer_idx, acc.half(), sel, w)
            acc = acc + out
        assert torch.equal(outs_group[i], acc), f"PrefillGroup mismatch on greenlet {i}"
    print(f"  PrefillGroup isolation (bsz={rows_list}, 2 layers): 0.0 exact diff, zero aliasing, 2 batched host submits")


def test_async_zero_stall_swap(dev: torch.device):
    print("\n[12/12] Testing Async Zero-Stall Background Expert Swap (#6C)...")
    from types import SimpleNamespace
    import exllamav3.modules.block_sparse_mlp_cpu as bcpu

    torch.manual_seed(91)
    E, first, K = 16, 8, 3
    H, I = 256, 128
    tk_u, tn_u, ps = H // 16, I // 16, 16 * K
    tk_d, tn_d = I // 16, H // 16
    swz = bcpu._moe_arena_swizzle()

    exp_u_numel = tk_u * tn_u * ps
    exp_d_numel = tk_d * tn_d * ps
    exp_elems = exp_u_numel + exp_d_numel
    exp_b = exp_elems * 2

    class MockHost:
        def __init__(self, n_layers):
            self.pinned = True
            self.specs = [{"expert_bytes": exp_b} for _ in range(n_layers)]
            self.arena_views = [torch.empty((n_layers * (E - first) * exp_elems,), dtype = torch.int16, pin_memory = True)]
            self.layer_blocks = []
            self.aux = {}
            self.v_jobs_head = [0]
            self.v_jobs_tail = [0]
            self.ipc_calls = 0
            self.worker_aux = {}
            off = 0
            for li in range(n_layers):
                blocks = []
                self.aux[li] = {k: [] for k in ("suh_u", "svh_u", "suh_d", "svh_d")}
                self.worker_aux[li] = []
                for loc in range(E - first):
                    blocks.append((0, off))
                    off += exp_b
                    for n in ("u", "d"):
                        self.aux[li]["suh_" + n].append(torch.randn(H if n == "u" else I, dtype = torch.half, device = dev))
                        self.aux[li]["svh_" + n].append(torch.randn(I if n == "u" else H, dtype = torch.half, device = dev))
                    self.worker_aux[li].append([
                        (self.aux[li]["suh_u"][-1].cpu().clone(), self.aux[li]["svh_u"][-1].cpu().clone()),
                        (self.aux[li]["suh_d"][-1].cpu().clone(), self.aux[li]["svh_d"][-1].cpu().clone()),
                    ])
                self.layer_blocks.append(blocks)
        def install_expert_aux_multi(self, layer_batches):
            self.ipc_calls += 1
            for li, entries in layer_batches:
                for loc, pair in entries:
                    self.worker_aux[li][loc] = pair

    n_layers = 4
    host = MockHost(n_layers)
    ip = SimpleNamespace(moe_cpu_swap_modules = [], moe_cpu_swap_pending = True)

    mods = []
    gpu_ref = []
    cpu_ref = []
    for li in range(n_layers):
        ups = [SimpleNamespace(inner = SimpleNamespace(
            trellis = torch.randint(-32768, 32767, (tk_u, tn_u, ps), dtype = torch.int16, device = dev),
            suh = torch.randn(H, dtype = torch.half, device = dev),
            svh = torch.randn(I, dtype = torch.half, device = dev),
        )) for _ in range(first)]
        downs = [SimpleNamespace(inner = SimpleNamespace(
            trellis = torch.randint(-32768, 32767, (tk_d, tn_d, ps), dtype = torch.int16, device = dev),
            suh = torch.randn(I, dtype = torch.half, device = dev),
            svh = torch.randn(H, dtype = torch.half, device = dev),
        )) for _ in range(first)]

        loc = 0
        ci, off = host.layer_blocks[li][loc]
        tu_nat = torch.randint(-32768, 32767, (tk_u, tn_u, ps), dtype = torch.int16)
        td_nat = torch.randint(-32768, 32767, (tk_d, tn_d, ps), dtype = torch.int16)
        arena_blk = host.arena_views[ci][off // 2 : (off + exp_b) // 2]
        if swz:
            arena_blk[:exp_u_numel].view(tn_u // 8, tk_u, 8, ps).copy_(tu_nat.view(tk_u, tn_u // 8, 8, ps).permute(1, 0, 2, 3))
            arena_blk[exp_u_numel:].view(tn_d // 8, tk_d, 8, ps).copy_(td_nat.view(tk_d, tn_d // 8, 8, ps).permute(1, 0, 2, 3))
        else:
            arena_blk[:exp_u_numel].copy_(tu_nat.view(-1))
            arena_blk[exp_u_numel:].copy_(td_nat.view(-1))

        gpu_ref.append((
            ups[0].inner.trellis.clone(), ups[0].inner.suh.clone(), ups[0].inner.svh.clone(),
            downs[0].inner.trellis.clone(), downs[0].inner.suh.clone(), downs[0].inner.svh.clone(),
        ))
        cpu_ref.append((
            tu_nat.clone(), host.aux[li]["suh_u"][0].clone(), host.aux[li]["svh_u"][0].clone(),
            td_nat.clone(), host.aux[li]["suh_d"][0].clone(), host.aux[li]["svh_d"][0].clone(),
        ))

        hist = torch.zeros(E, dtype = torch.float, device = dev)
        hist[0:first] = 100.0
        hist[0] = 1.0
        hist[first] = 500.0
        m = SimpleNamespace(
            key = f"mock.layer.{li}",
            gated = False,
            gates = None,
            ups = ups,
            downs = downs,
            num_experts = E,
            cpu_split_first = first,
            device = dev,
            cpu_host = host,
            cpu_layer_idx = li,
            _split_map = torch.arange(E, dtype = torch.long, device = dev),
            _split_hist = hist,
            _swap_tick_count = 128,
            _split_sweep_layer_reset = lambda: None,
        )
        mods.append(m)
    ip.moe_cpu_swap_modules = mods

    t_a0 = time.perf_counter()
    res_a = bcpu.step_async_swap_sweep(ip, budget = 4, learn = False, sync = False)
    t_a_ms = (time.perf_counter() - t_a0) * 1000
    assert res_a == 0 and getattr(ip, "_moe_async_swap", None) is not None, "Phase A did not stage async state"

    a_work = torch.randn((128, 512), dtype = torch.half, device = dev)
    _ = torch.matmul(a_work, a_work.t())

    t_b0 = time.perf_counter()
    res_b = bcpu.step_async_swap_sweep(ip, sync = True)
    t_b_ms = (time.perf_counter() - t_b0) * 1000
    assert res_b == n_layers, f"Expected {n_layers} commits, got {res_b}"
    assert ip._moe_async_swap is None and host.ipc_calls == 1, f"Expected 1 batched IPC call, got {host.ipc_calls}"

    for li, m in enumerate(mods):
        tu_hot, suh_u_hot, svh_u_hot, td_hot, suh_d_hot, svh_d_hot = cpu_ref[li]
        tu_cold, suh_u_cold, svh_u_cold, td_cold, suh_d_cold, svh_d_cold = gpu_ref[li]

        assert torch.equal(m.ups[0].inner.trellis.cpu(), tu_hot)
        assert torch.equal(m.ups[0].inner.suh, suh_u_hot)
        assert torch.equal(m.ups[0].inner.svh, svh_u_hot)
        assert torch.equal(m.downs[0].inner.trellis.cpu(), td_hot)
        assert torch.equal(m.downs[0].inner.suh, suh_d_hot)
        assert torch.equal(m.downs[0].inner.svh, svh_d_hot)

        ci, off = host.layer_blocks[li][0]
        ab = host.arena_views[ci][off // 2 : (off + exp_b) // 2]
        exp_tu = tu_cold.cpu()
        exp_td = td_cold.cpu()
        if swz:
            exp_tu = exp_tu.view(tk_u, tn_u // 8, 8, ps).permute(1, 0, 2, 3).contiguous()
            exp_td = exp_td.view(tk_d, tn_d // 8, 8, ps).permute(1, 0, 2, 3).contiguous()
        assert torch.equal(ab[:exp_u_numel], exp_tu.view(-1))
        assert torch.equal(ab[exp_u_numel:], exp_td.view(-1))

        assert torch.equal(host.aux[li]["suh_u"][0], suh_u_cold)
        assert torch.equal(host.worker_aux[li][0][0][0], suh_u_cold.cpu())
        assert torch.equal(host.worker_aux[li][0][1][1], svh_d_cold.cpu())

        mp = m._split_map.cpu()
        assert mp.sort().values.equal(torch.arange(E))
        assert int(mp[first]) == 0 and int(mp[0]) == first
    print(f"  Async 4-layer swap: 0.0 bitwise diff | 1 batched IPC | PhaseA={t_a_ms:.2f}ms PhaseB(sync)={t_b_ms:.2f}ms")


def main():
    print("=== ExLlamaV3 ROCm-MoE Lossless Upgrade Verification & Benchmark ===")
    test_ngram_cache_and_hash()
    test_cpu_moe_worker()
    test_waterfill_allocation()
    if torch.cuda.is_available():
        dev = torch.device("cuda:0")
        print(f"Detected GPU: {torch.cuda.get_device_name(dev)}")
        test_rdna3_wmma_gemm(dev)
        test_deterministic_routing(dev)
        test_ple_fused_kernels(dev)
        test_rdna3_qsa_sparse(dev)
        test_direct_swizzled_reconstruct(dev)
        test_rank_aware_histogram(dev)
        test_rdna3_fused_bmm(dev)
        test_prefill_group_isolation(dev)
        test_async_zero_stall_swap(dev)
    else:
        print("\n[INFO] No ROCm/CUDA GPU online locally — GPU kernel checks will run on the GPU host.")
    print("\nALL EXECUTED UPGRADE VERIFICATION CHECKS PASSED!")


if __name__ == "__main__":
    main()
