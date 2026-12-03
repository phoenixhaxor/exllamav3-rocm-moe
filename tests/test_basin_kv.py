from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from exllamav3.cache.basin import (
    BasinKVConfig,
    BasinIndexer,
    BasinPlanes,
    CacheLayer_basin_quant,
    basin_kv_config,
    basin_kv_enabled,
    dequantize_quest_int8,
    propagate_successor_scores,
    quantize_quest_int8,
)
from exllamav3.cache.quant import CacheLayer_quant
from exllamav3.constants import PAGE_SIZE
from exllamav3.modules.attn import Attention


class _MockBasinLayer(BasinPlanes):
    """Lightweight CPU test double carrying BasinPlanes without GPU/ext allocation."""

    def __init__(self, max_num_tokens: int, num_kv_heads: int, head_dim: int, cfg: BasinKVConfig):
        attn = SimpleNamespace(num_kv_heads=num_kv_heads, head_dim=head_dim)
        self._init_basin_planes(attn, max_num_tokens, cfg)
        self.alloc_planes(torch.device("cpu"))


def _build_full_block_table(bsz: int, max_tokens: int, seed: int = 0) -> torch.Tensor:
    num_pages = max_tokens // PAGE_SIZE
    gen = torch.Generator().manual_seed(seed)
    rows = []
    # Keep distinct page ranges per sequence or shuffled full permutations when bsz == 1
    total_pages = num_pages * bsz
    perm = torch.randperm(total_pages, generator=gen, dtype=torch.int32)
    for b in range(bsz):
        rows.append(perm[b * num_pages : (b + 1) * num_pages])
    return torch.stack(rows, dim=0)


def test_quest_int8_conservative_bounds():
    torch.manual_seed(42)
    # Mix normal scale, tiny near-zero values, and large BF16-scale outliers
    k_raw = torch.randn(32, 2, 256, dtype=torch.float32)
    k_raw[0] *= 1e4
    k_raw[1] *= 1e-5
    k_raw[2, 0, :64] = 500.0
    k_raw[2, 1, 64:] = -1234.5

    k_min = torch.minimum(k_raw, k_raw - torch.rand_like(k_raw).abs() * 3.0)
    k_max = torch.maximum(k_raw, k_raw + torch.rand_like(k_raw).abs() * 3.0)

    q_mn, s_mn, q_mx, s_mx = quantize_quest_int8(k_min, k_max)
    dq_mn = dequantize_quest_int8(q_mn, s_mn)
    dq_mx = dequantize_quest_int8(q_mx, s_mx)

    assert q_mn.dtype == torch.int8 and q_mx.dtype == torch.int8
    assert s_mn.dtype == torch.float32 and s_mx.dtype == torch.float32
    assert torch.isfinite(dq_mn).all() and torch.isfinite(dq_mx).all()
    assert (dq_mn <= k_min + 1e-4).all()
    assert (dq_mx >= k_max - 1e-4).all()


def test_update_planes_incremental_vs_bulk():
    torch.manual_seed(7)
    cfg = BasinKVConfig(enabled=True, block_size=16, budget_tokens=1024, sink_tokens=32, local_tokens=128)
    total_tokens = 300
    max_tokens = 512  # 2 pages of 256
    h_kv, hd = 2, 64

    k = torch.randn(1, total_tokens, h_kv, hd, dtype=torch.float16)
    bt = _build_full_block_table(1, max_tokens, seed=11)

    layer_bulk = _MockBasinLayer(max_tokens, h_kv, hd, cfg)
    layer_inc = _MockBasinLayer(max_tokens, h_kv, hd, cfg)
    layer_mtp = _MockBasinLayer(max_tokens, h_kv, hd, cfg)

    # Pre-poison stale values across all blocks in layer_inc to verify offset-0 overwrites
    layer_inc.k_min_q.fill_(120)
    layer_inc.k_min_s.fill_(100.0)
    layer_inc.k_max_q.fill_(-120)
    layer_inc.k_max_s.fill_(100.0)

    layer_bulk.indexer.update_planes(layer_bulk, k, bt, torch.tensor([0], dtype=torch.int32))

    # 1 token at a time
    for t in range(total_tokens):
        layer_inc.indexer.update_planes(layer_inc, k[:, t : t + 1], bt, torch.tensor([t], dtype=torch.int32))

    # MTP-style mixed chunks (prefill 260, then verify chunks of 4)
    layer_mtp.indexer.update_planes(layer_mtp, k[:, :260], bt, torch.tensor([0], dtype=torch.int32))
    pos = 260
    while pos < total_tokens:
        step = min(4, total_tokens - pos)
        layer_mtp.indexer.update_planes(layer_mtp, k[:, pos : pos + step], bt, torch.tensor([pos], dtype=torch.int32))
        pos += step

    n_blks = (total_tokens + cfg.block_size - 1) // cfg.block_size
    for blk in range(n_blks):
        t0 = blk * cfg.block_size
        t1 = min(total_tokens, t0 + cfg.block_size)
        true_min = k[0, t0:t1].float().amin(dim=0)
        true_max = k[0, t0:t1].float().amax(dim=0)

        p = int(bt[0, (blk * cfg.block_size) // PAGE_SIZE].item())
        bip = blk % layer_bulk.basin_bpp
        for lyr in (layer_bulk, layer_inc, layer_mtp):
            dq_min = dequantize_quest_int8(lyr.k_min_q[p, bip], lyr.k_min_s[p, bip])
            dq_max = dequantize_quest_int8(lyr.k_max_q[p, bip], lyr.k_max_s[p, bip])
            assert (dq_min <= true_min + 1e-4).all()
            assert (dq_max >= true_max - 1e-4).all()


def test_copy_page_preserves_planes():
    torch.manual_seed(9)
    cfg = BasinKVConfig(enabled=True, block_size=16)
    src = _MockBasinLayer(512, 2, 64, cfg)
    dst = _MockBasinLayer(512, 2, 64, cfg)
    k = torch.randn(1, 200, 2, 64, dtype=torch.float16)
    bt = torch.tensor([[0, 1]], dtype=torch.int32)
    src.indexer.update_planes(src, k, bt, torch.tensor([0], dtype=torch.int32))

    dst.copy_basin_page(src, from_page=0, to_page=1, num_tokens=200)
    nb = (200 + 15) // 16
    assert torch.equal(dst.k_min_q[1, :nb], src.k_min_q[0, :nb])
    assert torch.equal(dst.k_min_s[1, :nb], src.k_min_s[0, :nb])
    assert torch.equal(dst.k_max_q[1, :nb], src.k_max_q[0, :nb])
    assert torch.equal(dst.k_max_s[1, :nb], src.k_max_s[0, :nb])


def test_partial_rope_alpha_025_needle_recall():
    """Verify Shrunk-Box Quest alpha=0.25 suppresses NoPE box slack vs alpha=1.0 on D=256."""
    torch.manual_seed(123)
    h_q, h_kv, hd = 24, 2, 256
    rope_dims = 64
    seq_len = 8192  # 512 blocks of 16 tokens
    max_tokens = seq_len + 256
    needle_pos = 3205  # inside block 200
    needle_blk = needle_pos // 16

    # Distractors have small RoPE alignment, 0 NoPE midpoint, and varying NoPE radii in [1.0, 4.0]
    k = torch.zeros(1, seq_len, h_kv, hd, dtype=torch.float16)
    k[..., :rope_dims] = torch.randn(1, seq_len, h_kv, rope_dims) * 0.05
    blk_radii = torch.linspace(1.0, 4.0, seq_len // 16).repeat_interleave(16).view(1, seq_len, 1, 1)
    signs = torch.where((torch.arange(seq_len) % 2) == 0, 1.0, -1.0).view(1, seq_len, 1, 1)
    k[..., rope_dims:] = (blk_radii * signs).half()

    # Needle block: strong RoPE match (dot ~ 160 via midpoint/radius) + tiny NoPE radius (0.0)
    # With q_nope=0.5: distractor max |q|*rad = 384 -> at alpha=1.0 many beat needle (~144),
    # while at alpha=0.25 max distractor shrinks to 96 so needle ranks #1!
    q_signal = F.normalize(torch.randn(h_kv, rope_dims), dim=-1) * 10.0
    k[0, needle_blk * 16 : (needle_blk + 1) * 16, :, rope_dims:] = 0.5
    k[0, needle_blk * 16 : (needle_blk + 1) * 16, :, :rope_dims] = (q_signal * 1.0).half()

    q = torch.zeros(1, 1, h_q, hd, dtype=torch.float16)
    g = h_q // h_kv
    for kh in range(h_kv):
        q[0, 0, kh * g : (kh + 1) * g, :rope_dims] = q_signal[kh].half()
        q[0, 0, kh * g : (kh + 1) * g, rope_dims:] = 0.5

    bt = _build_full_block_table(1, max_tokens, seed=21)
    cfg_025 = BasinKVConfig(enabled=True, block_size=16, budget_tokens=1024, sink_tokens=64, local_tokens=256, alpha=0.25, cofetch=False)
    cfg_100 = BasinKVConfig(enabled=True, block_size=16, budget_tokens=1024, sink_tokens=64, local_tokens=256, alpha=1.0, cofetch=False)

    lyr_025 = _MockBasinLayer(max_tokens, h_kv, hd, cfg_025)
    lyr_100 = _MockBasinLayer(max_tokens, h_kv, hd, cfg_100)
    lyr_025.indexer.update_planes(lyr_025, k, bt, torch.tensor([0], dtype=torch.int32))
    lyr_100.indexer.update_planes(lyr_100, k, bt, torch.tensor([0], dtype=torch.int32))

    idx_025 = lyr_025.indexer.select_indices_paged(lyr_025, q, bt, torch.tensor([seq_len - 1], dtype=torch.int32))
    idx_100 = lyr_100.indexer.select_indices_paged(lyr_100, q, bt, torch.tensor([seq_len - 1], dtype=torch.int32))

    assert (idx_025[0] == needle_pos).any(), "alpha=0.25 must retrieve the planted needle block"
    assert not (idx_100[0] == needle_pos).any(), "unshrunk alpha=1.0 expected to lose needle under high NoPE slack"


def test_successor_cofetch_1hop_strict():
    scores = torch.tensor([1.0, 10.0, 0.2, 0.5, float("-inf"), 3.0], dtype=torch.float32)
    out = propagate_successor_scores(scores)

    # Block 1 (10.0) lifts block 2 strictly below 10.0 so block 1 keeps priority.
    assert out[1] == 10.0
    assert out[2] < out[1] and out[2] > 9.99999
    # Strictly 1-hop: block 3 uses original block 2 score (0.2), so block 3 stays 0.5.
    assert out[3] == 0.5
    # Masked block 4 must remain -inf and must not promote block 5.
    assert out[4] == float("-inf")
    assert out[5] == 3.0


def test_select_indices_causality_disjoint_and_mtp_verify():
    torch.manual_seed(99)
    bsz, seq = 3, 4
    seqlens = [100, 4100, 12000]
    max_seq_alloc = 12288  # multiple of PAGE_SIZE=256
    h_q, h_kv, hd = 24, 2, 256

    cfg = BasinKVConfig(enabled=True, block_size=16, budget_tokens=4096, sink_tokens=64, local_tokens=512, alpha=0.25)
    layer = _MockBasinLayer(max_seq_alloc * bsz, h_kv, hd, cfg)
    bt = _build_full_block_table(bsz, max_seq_alloc, seed=5)

    for b, sl in enumerate(seqlens):
        k_b = torch.randn(1, sl + seq, h_kv, hd, dtype=torch.float16)
        layer.indexer.update_planes(layer, k_b, bt[b : b + 1], torch.tensor([0], dtype=torch.int32))

    q = torch.randn(bsz, seq, h_q, hd, dtype=torch.float16)
    seqlens_t = torch.tensor(seqlens, dtype=torch.int32)
    indices = layer.indexer.select_indices_paged(layer, q, bt, seqlens_t)

    assert indices.shape == (bsz * seq, layer.indexer.k_pad)
    assert layer.indexer.k_pad % 32 == 0
    assert indices.dtype == torch.int32

    unique_4tok_blocks = 0
    for b, sl in enumerate(seqlens):
        seq_blocks = set()
        for t in range(seq):
            row = indices[b * seq + t]
            valid = row[row >= 0].tolist()
            # Causality + no duplicates
            assert all(0 <= pos <= sl + t for pos in valid)
            assert len(valid) == len(set(valid))

            if sl + seq <= cfg.budget_tokens:
                assert valid == list(range(sl + t + 1))
            else:
                valid_set = set(valid)
                # Sink and local windows always retained
                assert set(range(cfg.sink_tokens)).issubset(valid_set)
                end_pos = sl + seq
                local_start = ((end_pos + 15) // 16 - layer.indexer.local_blocks) * 16
                assert set(range(local_start, sl + t + 1)).issubset(valid_set)
            for pos in valid:
                seq_blocks.add(pos // 4)
        unique_4tok_blocks += len(seq_blocks)

    # Confirm 5-slot (or 3-slot) KVStream slot budget holds for shared-block batching
    assert unique_4tok_blocks <= bsz * (layer.indexer.k_pad // 4 + 2)


def test_sparse_vs_dense_attention_output_quality():
    """Compare FP32 SDPA over BasinKV-selected tokens vs full dense SDPA on 16K Qwen3.8 shape."""
    torch.manual_seed(2026)
    h_q, h_kv, hd = 8, 2, 256
    seq_len = 16384
    max_tokens = seq_len + 256
    needle_pos = 7321

    k = torch.randn(1, seq_len, h_kv, hd, dtype=torch.float16) * 0.2
    v = torch.randn(1, seq_len, h_kv, hd, dtype=torch.float16) * 0.2
    q = torch.randn(1, 1, h_q, hd, dtype=torch.float16) * 0.2

    # Strong semantic retrieval needle shared by query heads (logit ~= 256/16 = 16 >> log(16384))
    q_dir = F.normalize(torch.randn(64), dim=0)
    q[0, 0, :, :64] = (q_dir * 8.0).half()
    k[0, needle_pos, :, :64] = (q_dir * 32.0).half()
    v[0, needle_pos] = 2.0

    cfg = BasinKVConfig(enabled=True, block_size=16, budget_tokens=2048, sink_tokens=64, local_tokens=512, alpha=0.25)
    layer = _MockBasinLayer(max_tokens, h_kv, hd, cfg)
    bt = _build_full_block_table(1, max_tokens, seed=77)
    layer.indexer.update_planes(layer, k, bt, torch.tensor([0], dtype=torch.int32))

    indices = layer.indexer.select_indices_paged(layer, q, bt, torch.tensor([seq_len - 1], dtype=torch.int32))
    valid_pos = indices[0][indices[0] >= 0].long()
    assert (valid_pos == needle_pos).any()

    sm_scale = hd ** -0.5
    g = h_q // h_kv
    q_f = q[0, 0].float().view(h_kv, g, hd)

    k_dense = k[0].float().permute(1, 0, 2)  # (H_kv, N, D)
    v_dense = v[0].float().permute(1, 0, 2)
    attn_dense = torch.bmm(q_f, k_dense.transpose(1, 2)) * sm_scale
    out_dense = torch.bmm(torch.softmax(attn_dense, dim=-1), v_dense)

    k_sp = k_dense[:, valid_pos, :]
    v_sp = v_dense[:, valid_pos, :]
    attn_sp = torch.bmm(q_f, k_sp.transpose(1, 2)) * sm_scale
    out_sp = torch.bmm(torch.softmax(attn_sp, dim=-1), v_sp)

    cos = F.cosine_similarity(out_sp.flatten(), out_dense.flatten(), dim=0).item()
    assert cos > 0.99


def test_opt_in_disabled_by_default_and_sizing(monkeypatch):
    monkeypatch.delenv("EXL3_BASIN_KV", raising=False)
    assert not basin_kv_enabled()

    dummy_attn = SimpleNamespace(
        qsa_indexer=None,
        sliding_window=-1,
        num_kv_heads=2,
        head_dim=256,
    )
    cls_off, _ = Attention.cache_layer_type(dummy_attn, CacheLayer_quant, {})
    assert cls_off is CacheLayer_quant

    monkeypatch.setenv("EXL3_BASIN_KV", "1")
    monkeypatch.setenv("EXL3_BASIN_KV_STREAM", "1")
    assert basin_kv_enabled()
    cls_on, _ = Attention.cache_layer_type(dummy_attn, CacheLayer_quant, {})
    assert cls_on is CacheLayer_basin_quant

    # Verify storage_size / overhead_size report pre-alloc VRAM savings for autosplit.
    layer_res = CacheLayer_quant(None, dummy_attn, 0, 524288, 8, 8)
    layer_basin = CacheLayer_basin_quant(None, dummy_attn, 0, 524288, 8, 8)
    assert layer_basin.storage_size() < layer_res.storage_size() * 0.2
    assert layer_basin.overhead_size() >= layer_res.storage_size()

    # Dynamic config respects monkeypatched env values cleanly
    monkeypatch.setenv("EXL3_BASIN_KV_ALPHA", "0.5")
    assert basin_kv_config().alpha == pytest.approx(0.5)


def test_kv_stream_stage_compact_dedup_and_remap(monkeypatch):
    """Verify KVStream.stage_compact deduplicates pages, slices DMA runs, and remaps block_table."""
    import exllamav3.cache.kv_stream as kv_stream_mod

    num_pages = 32
    bpp_tok = PAGE_SIZE
    h_dim = 4
    host_qk = torch.arange(num_pages * bpp_tok * h_dim, dtype=torch.int32).view(num_pages, bpp_tok, h_dim)
    host_qv = host_qk + 100000
    host_sk = torch.ones((num_pages, bpp_tok, 2), dtype=torch.half)
    host_sv = host_sk * 2.0

    fake_layer = SimpleNamespace(
        qshape_k=host_qk.shape,
        qshape_v=host_qv.shape,
        qshape_s=host_sk.shape,
        qk=host_qk,
        qv=host_qv,
        sk=host_sk,
        sv=host_sv,
    )

    def _mock_kv_stage_runs(runs, src, dst):
        assert runs.device.type == "cpu" and runs.dtype == torch.int32 and runs.is_contiguous()
        for r_idx in range(runs.shape[0]):
            p0 = int(runs[r_idx, 0].item())
            p1 = int(runs[r_idx, 1].item())
            for s_t, d_t in zip(src, dst):
                d_t[p0:p1].copy_(s_t[p0:p1])

    monkeypatch.setattr(kv_stream_mod.ext, "kv_stage_runs", _mock_kv_stage_runs, raising=False)
    monkeypatch.setenv("EXL3_KV_STREAM_COMPACT_STAGE", "1")
    monkeypatch.setenv("EXL3_KV_STREAM_STAGE_CAP_PAGES", "8")
    kv_stream_mod._compact_staging.clear()

    # Construct KVStream on CPU bypassing __init__'s CUDA-device-index assumptions for staging helper test
    kvs = kv_stream_mod.KVStream.__new__(kv_stream_mod.KVStream)
    kvs.layer = fake_layer
    kvs.device = torch.device("cpu")
    kvs.compact_stage = True
    kvs._stage_key = (0, host_qk.shape[1:], host_qv.shape[1:], host_sk.shape[1:])

    # Shared prefix page 5, gap, contiguous run [10, 11], and page 20 across bsz=2
    block_table = torch.tensor([
        [5, 10, 11, 0, 0],
        [5, 20,  0, 0, 0],
    ], dtype=torch.int32)
    cache_seqlens_cpu = torch.tensor([600, 300], dtype=torch.int32)  # seq 0 needs 3 pages (5,10,11); seq 1 needs 2 pages (5,20)

    (st_qk, st_qv, st_sk, st_sv), bt_compact = kvs.stage_compact(block_table, cache_seqlens_cpu, seq=1)

    # Unique active pages: {5, 10, 11, 20} -> exactly 4 compact pages!
    assert st_qk.shape[0] == 4
    assert bt_compact.shape == block_table.shape
    for b, n_act in ((0, 3), (1, 2)):
        for pg in range(n_act):
            orig_p = int(block_table[b, pg].item())
            comp_p = int(bt_compact[b, pg].item())
            assert torch.equal(st_qk[comp_p], host_qk[orig_p])
            assert torch.equal(st_qv[comp_p], host_qv[orig_p])
            assert torch.equal(st_sk[comp_p], host_sk[orig_p])
            assert torch.equal(st_sv[comp_p], host_sv[orig_p])
