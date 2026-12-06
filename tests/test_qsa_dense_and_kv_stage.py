"""Unit and GPU tests for tight dense QSA index padding and cached-plan KVStream.stage_compact."""
import os
import sys
from types import SimpleNamespace
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from exllamav3.constants import PAGE_SIZE
from exllamav3.modules.qsa_indexer import QSAIndexer
from exllamav3.cache.kv_stream import KVStream
from exllamav3.cache.quant import CacheLayer_quant


def test_qsa_dense_tight_kpad_and_params_cache(monkeypatch):
    """QSAIndexer.sparse_attend(dense=True) uses tight K_pad, fits KVStream slots at bsz=15, and caches indices."""
    import exllamav3.modules.attention_fn.qsa_triton as qt_mod

    idxr = QSAIndexer(
        None, "qsa", hidden_size=256, n_heads=4, kv_heads=1,
        head_dim=64, token_budget=2048, compress_ratio=4, rms_norm_eps=1e-6,
    )
    assert idxr.k_pad() >= 2048

    kvs = KVStream.__new__(KVStream)
    kvs.n_slots = 6200
    kvs.verify = False
    kvs.compact_stage = True
    # Full self.k_pad() (2048+) overflows 6200*4 slots at bsz=15, while tight k_pad=32 fits cleanly
    assert not kvs.slot_fits(15, idxr.k_pad())
    assert kvs.slot_fits(15, 32)

    seen_indices = []
    fake_rows = torch.zeros((15, 32), dtype=torch.int32)
    kvs.resolve = lambda ind, bt, seq: seen_indices.append(ind) or fake_rows
    kvs.s_qk = torch.zeros((6200 * 4, 16), dtype=torch.int32)
    kvs.s_qv = torch.zeros((6200 * 4, 16), dtype=torch.int32)
    kvs.s_sk = torch.zeros((6200 * 4, 4), dtype=torch.half)
    kvs.s_sv = torch.zeros((6200 * 4, 4), dtype=torch.half)

    monkeypatch.setattr(
        qt_mod, "qsa_sparse_attend_rows",
        lambda q_rows, k, v, rows, sm_scale, **kw: torch.zeros_like(q_rows),
    )

    fake_layer = SimpleNamespace(
        kv_stream=kvs,
        get_qkv=lambda: (None, None, None, None, 8, 8),
    )
    fake_attn = SimpleNamespace(num_q_heads=16, num_kv_heads=2, head_dim=128, sm_scale=128 ** -0.5)
    q = torch.zeros((15, 1, 16, 128), dtype=torch.half)
    q_idx = torch.zeros((15, 1, 4, 64), dtype=torch.half)
    bt = torch.zeros((15, 2), dtype=torch.int32)
    seqlens_cpu = torch.full((15,), 29, dtype=torch.int32)

    params = {}
    idxr.sparse_attend(fake_layer, fake_attn, q, q_idx, bt, seqlens_cpu, dense=True, params=params)
    idxr.sparse_attend(fake_layer, fake_attn, q, q_idx, bt, seqlens_cpu, dense=True, params=params)

    assert len(seen_indices) == 2
    assert seen_indices[0].shape == (15, 32)
    # Tight index tensor cached in params across layers of the same forward pass
    assert seen_indices[0] is seen_indices[1]
    assert seen_indices[0][0, :30].tolist() == list(range(30))
    assert (seen_indices[0][:, 30:] == -1).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
def test_gpu_qsa_dense_tight_kpad_matches_full_kpad():
    """Real qsa_sparse_attend_rows output with tight k_pad=32 matches full self.k_pad() at short context."""
    from exllamav3.modules.attention_fn.qsa_triton import qsa_sparse_attend_rows

    dev = torch.device("cuda:0")
    torch.manual_seed(42)
    bsz, seq, qh, kvh, hd = 15, 1, 16, 2, 128
    idxr = QSAIndexer(
        None, "qsa", hidden_size=256, n_heads=4, kv_heads=1,
        head_dim=128, token_budget=2048, compress_ratio=4, rms_norm_eps=1e-6,
    )

    k = torch.randn((PAGE_SIZE * bsz, kvh, hd), dtype=torch.half, device=dev)
    v = torch.randn((PAGE_SIZE * bsz, kvh, hd), dtype=torch.half, device=dev)
    q = torch.randn((bsz, seq, qh, hd), dtype=torch.half, device=dev)
    q_idx = torch.zeros((bsz, seq, 4, 128), dtype=torch.half, device=dev)
    bt = torch.arange(bsz, dtype=torch.int32, device=dev).view(bsz, 1)
    seqlens_cpu = torch.full((bsz,), 28, dtype=torch.int32)

    # Test via non-quantized stub CacheLayer so CacheLayer_quant branch isn't required
    fake_layer = SimpleNamespace(k=k.view(bsz, PAGE_SIZE, kvh, hd), v=v.view(bsz, PAGE_SIZE, kvh, hd))
    fake_attn = SimpleNamespace(num_q_heads=qh, num_kv_heads=kvh, head_dim=hd, sm_scale=hd ** -0.5)

    out_tight = idxr.sparse_attend(fake_layer, fake_attn, q, q_idx, bt, seqlens_cpu, dense=True, params={})

    # Reference with full k_pad()
    pos = seqlens_cpu.to(device=dev, dtype=torch.int32).view(bsz, 1) + torch.arange(seq, device=dev, dtype=torch.int32).view(1, seq)
    ar = torch.arange(idxr.k_pad(), device=dev, dtype=torch.int32).view(1, -1)
    full_idx = torch.where(ar <= pos.view(-1, 1), ar, -1).contiguous()
    bt_rows = bt.expand(bsz, 1).contiguous()
    out_full = qsa_sparse_attend_rows(
        q.reshape(bsz * seq, qh, hd), k, v, full_idx, fake_attn.sm_scale,
        block_table=bt_rows, page_size=PAGE_SIZE, n_kv_heads=kvh,
    ).view_as(out_tight)

    assert (out_tight.float() - out_full.float()).abs().max().item() < 1e-3


def test_kv_stream_stage_compact_cached_plan_matches_uncached(monkeypatch):
    """KVStream.stage_compact with block_table_cpu and params plan cache avoids sync and matches uncached."""
    import exllamav3.cache.kv_stream as kv_stream_mod

    num_pages = 32
    bpp_tok = PAGE_SIZE
    h_dim = 4
    host_qk = torch.arange(num_pages * bpp_tok * h_dim, dtype=torch.int32).view(num_pages, bpp_tok, h_dim)
    host_qv = host_qk + 50000
    host_sk = torch.ones((num_pages, bpp_tok, 2), dtype=torch.half)
    host_sv = host_sk * 3.0

    fake_layer = SimpleNamespace(
        qshape_k=host_qk.shape, qshape_v=host_qv.shape, qshape_s=host_sk.shape,
        qk=host_qk, qv=host_qv, sk=host_sk, sv=host_sv,
    )

    dma_calls = []
    def _mock_kv_stage_runs(runs, src, dst):
        dma_calls.append(tuple(runs.view(-1).tolist()))
        for r_idx in range(runs.shape[0]):
            p0, p1 = int(runs[r_idx, 0].item()), int(runs[r_idx, 1].item())
            for s_t, d_t in zip(src, dst):
                d_t[p0:p1].copy_(s_t[p0:p1])

    monkeypatch.setattr(kv_stream_mod.ext, "kv_stage_runs", _mock_kv_stage_runs, raising=False)
    monkeypatch.setenv("EXL3_KV_STREAM_STAGE_CAP_PAGES", "16")
    kv_stream_mod._compact_staging.clear()

    kvs = kv_stream_mod.KVStream.__new__(kv_stream_mod.KVStream)
    kvs.layer = fake_layer
    kvs.device = torch.device("cpu")
    kvs.compact_stage = True
    kvs._stage_key = (0, host_qk.shape[1:], host_qv.shape[1:], host_sk.shape[1:])

    bt_cpu = torch.tensor([[3, 7, 8, 0], [3, 19, 0, 0]], dtype=torch.int32)
    bt_gpu_proxy = SimpleNamespace(shape=bt_cpu.shape, dtype=bt_cpu.dtype, device=torch.device("cpu"))
    # Using real tensor but ensuring .cpu() is not needed when block_table_cpu is passed:
    seqlens_cpu = torch.tensor([600, 300], dtype=torch.int32)

    (u_qk, u_qv, u_sk, u_sv), u_bt = kvs.stage_compact(bt_cpu, seqlens_cpu, seq=1)
    u_copy = (u_qk.clone(), u_qv.clone(), u_sk.clone(), u_sv.clone(), u_bt.clone())

    params = {}
    (c1_qk, c1_qv, c1_sk, c1_sv), c1_bt = kvs.stage_compact(
        bt_cpu, seqlens_cpu, seq=1, block_table_cpu=bt_cpu, params=params,
    )
    assert "_kv_stage_compact_plan" in params
    (c2_qk, c2_qv, c2_sk, c2_sv), c2_bt = kvs.stage_compact(
        bt_cpu, seqlens_cpu, seq=1, block_table_cpu=bt_cpu, params=params,
    )

    for a, b in zip((c1_qk, c1_qv, c1_sk, c1_sv, c1_bt), u_copy):
        assert torch.equal(a, b)
    for a, b in zip((c2_qk, c2_qv, c2_sk, c2_sv, c2_bt), u_copy):
        assert torch.equal(a, b)
    assert c1_bt is c2_bt


def test_qsa_stream_chunked_resolve_small_seq(monkeypatch):
    """When R > n_slots / (k_pad // 4 + 2) but seq fits, sparse_attend chunks resolve across batch rows."""
    import exllamav3.modules.attention_fn.qsa_triton as qt_mod

    idxr = QSAIndexer(
        None, "qsa", hidden_size=256, n_heads=4, kv_heads=1,
        head_dim=64, token_budget=2048, compress_ratio=4, rms_norm_eps=1e-6,
    )
    bsz, seq, qh, hd, k_pad = 7, 5, 16, 128, 1536
    # slot_max_rows(1536) = 6200 // (384 + 2) = 16 -> chunk_b = 16 // 5 = 3
    kvs = KVStream.__new__(KVStream)
    kvs.n_slots = 6200
    kvs.verify = False
    kvs.compact_stage = True
    assert not kvs.slot_fits(bsz * seq, k_pad)
    assert kvs.slot_max_rows(k_pad) == 16

    resolve_calls = []
    def _mock_resolve(ind, bt, sq):
        resolve_calls.append((ind.shape[0], bt.shape[0], sq))
        return ind + 100

    stage_called = []
    kvs.resolve = _mock_resolve
    kvs.stage_compact = lambda *a, **kw: stage_called.append(True)
    kvs.s_qk = torch.zeros((16, 4), dtype=torch.int32)
    kvs.s_qv = torch.zeros((16, 4), dtype=torch.int32)
    kvs.s_sk = torch.zeros((16, 1), dtype=torch.half)
    kvs.s_sv = torch.zeros((16, 1), dtype=torch.half)

    q = torch.arange(bsz * seq * qh * hd, dtype=torch.float32).view(bsz, seq, qh, hd).half()
    indices = torch.arange(bsz * seq * k_pad, dtype=torch.int32).view(bsz * seq, k_pad)
    monkeypatch.setattr(idxr, "select_indices_paged", lambda *a, **kw: indices)
    monkeypatch.setattr(
        qt_mod, "qsa_sparse_attend_rows",
        lambda q_rows, k, v, rows, sm_scale, **kw: q_rows + (rows[:, :1, None].half() - 100) * 0.0,
    )

    fake_layer = SimpleNamespace(kv_stream=kvs, get_qkv=lambda: (None, None, None, None, 8, 8))
    fake_attn = SimpleNamespace(num_q_heads=qh, num_kv_heads=2, head_dim=hd, sm_scale=hd ** -0.5)
    bt = torch.zeros((bsz, 8), dtype=torch.int32)
    seqlens_cpu = torch.full((bsz,), 4096, dtype=torch.int32)

    out = idxr.sparse_attend(fake_layer, fake_attn, q, torch.zeros((bsz, seq, 4, 64), dtype=torch.half), bt, seqlens_cpu, dense=False, params={})
    assert resolve_calls == [(15, 3, 5), (15, 3, 5), (5, 1, 5)]
    assert not stage_called
    assert torch.equal(out, q)


def test_qsa_stream_stage_compact_multi_seq_chunking(monkeypatch):
    """Multi-sequence prefill chunks stage_compact by page budget with collision-free plan keys."""
    import exllamav3.cache.kv_stream as kv_stream_mod
    import exllamav3.modules.attention_fn.qsa_triton as qt_mod

    monkeypatch.setenv("EXL3_KV_STREAM_STAGE_MAX_PAGES", "6")
    idxr = QSAIndexer(
        None, "qsa", hidden_size=256, n_heads=4, kv_heads=1,
        head_dim=64, token_budget=2048, compress_ratio=4, rms_norm_eps=1e-6,
    )
    bsz, seq, qh, hd = 4, 32, 16, 128
    # seq_pages with seq=32 & seqlens=[769, 513, 257, 769] -> [4, 3, 2, 4] pages
    # Expected groups under max_pages=6: [0:1] (4p), [1:3] (5p), [3:4] (4p)
    kvs = KVStream.__new__(KVStream)
    kvs.n_slots = 6200
    kvs.verify = False
    kvs.compact_stage = True
    kvs.layer = SimpleNamespace(qshape_k=(32, PAGE_SIZE, 16), qshape_v=(32, PAGE_SIZE, 16), qshape_s=(32, PAGE_SIZE, 4))

    stage_calls = []
    def _mock_stage_compact(sub_bt, sub_sl, sq, block_table_cpu=None, params=None, cache_key=None):
        stage_calls.append((sub_bt.shape[0], sub_sl.tolist(), cache_key))
        if params is not None:
            pc = params.setdefault("_kv_stage_compact_plan", {})
            pc[(cache_key, sq, 32, torch.device("cpu"))] = True
        npages = int((-(-(sub_sl.int() + sq)) + PAGE_SIZE - 1).div(PAGE_SIZE, rounding_mode="floor").sum().item())
        st = (
            torch.zeros((npages, PAGE_SIZE, 16), dtype=torch.int32),
            torch.zeros((npages, PAGE_SIZE, 16), dtype=torch.int32),
            torch.zeros((npages, PAGE_SIZE, 4), dtype=torch.half),
            torch.zeros((npages, PAGE_SIZE, 4), dtype=torch.half),
        )
        return st, sub_bt

    kvs.stage_compact = _mock_stage_compact
    monkeypatch.setattr(
        qt_mod, "qsa_sparse_attend_rows",
        lambda q_rows, k, v, rows, sm_scale, **kw: q_rows.clone(),
    )

    fake_layer = SimpleNamespace(kv_stream=kvs, get_qkv=lambda: (None, None, None, None, 8, 8))
    fake_attn = SimpleNamespace(num_q_heads=qh, num_kv_heads=2, head_dim=hd, sm_scale=hd ** -0.5)
    q = torch.randn((bsz, seq, qh, hd), dtype=torch.half)
    q_idx = torch.zeros((bsz, seq, 4, 64), dtype=torch.half)
    bt = torch.arange(bsz * 8, dtype=torch.int32).view(bsz, 8)
    seqlens_cpu = torch.tensor([769, 513, 257, 769], dtype=torch.int32)

    params = {"block_table": bt}
    out = idxr.sparse_attend(fake_layer, fake_attn, q, q_idx, bt, seqlens_cpu, dense=True, params=params)
    assert torch.equal(out, q)
    assert [c[0] for c in stage_calls] == [1, 2, 1]
    assert [c[1] for c in stage_calls] == [[769], [513, 257], [769]]
    # Verify 3 distinct plan keys were recorded cleanly with no collision
    assert len(params["_kv_stage_compact_plan"]) == 3


def test_qsa_stream_single_seq_over_budget_falls_back_to_chunked_resolve(monkeypatch):
    """Single sequence exceeding stage_max_pages falls back to sliced kvs.resolve(bt[b:b+1], sub_r)."""
    import exllamav3.modules.attention_fn.qsa_triton as qt_mod

    monkeypatch.setenv("EXL3_KV_STREAM_STAGE_MAX_PAGES", "2")
    idxr = QSAIndexer(
        None, "qsa", hidden_size=256, n_heads=4, kv_heads=1,
        head_dim=64, token_budget=2048, compress_ratio=4, rms_norm_eps=1e-6,
    )
    bsz, seq, qh, hd = 1, 35, 16, 128
    # dense=True with seqlens=1024+35=1059 -> k_pad=1088 -> slot_max_rows(1088) = 6200 // (272 + 2) = 22
    kvs = KVStream.__new__(KVStream)
    kvs.n_slots = 6200
    kvs.verify = False
    kvs.compact_stage = True
    kvs.s_qk = torch.zeros((16, 4), dtype=torch.int32)
    kvs.s_qv = torch.zeros((16, 4), dtype=torch.int32)
    kvs.s_sk = torch.zeros((16, 1), dtype=torch.half)
    kvs.s_sv = torch.zeros((16, 1), dtype=torch.half)

    resolve_calls = []
    stage_called = []
    kvs.resolve = lambda ind, bt, sq: resolve_calls.append((ind.shape[0], bt.shape[0], sq)) or ind
    kvs.stage_compact = lambda *a, **kw: stage_called.append(True)
    monkeypatch.setattr(
        qt_mod, "qsa_sparse_attend_rows",
        lambda q_rows, k, v, rows, sm_scale, **kw: q_rows.clone(),
    )

    fake_layer = SimpleNamespace(kv_stream=kvs, get_qkv=lambda: (None, None, None, None, 8, 8))
    fake_attn = SimpleNamespace(num_q_heads=qh, num_kv_heads=2, head_dim=hd, sm_scale=hd ** -0.5)
    q = torch.randn((bsz, seq, qh, hd), dtype=torch.half)
    q_idx = torch.zeros((bsz, seq, 4, 64), dtype=torch.half)
    bt = torch.arange(8, dtype=torch.int32).view(1, 8)
    seqlens_cpu = torch.tensor([1024], dtype=torch.int32)

    out = idxr.sparse_attend(fake_layer, fake_attn, q, q_idx, bt, seqlens_cpu, dense=True, params={})
    assert torch.equal(out, q)
    assert not stage_called
    assert resolve_calls == [(22, 1, 22), (13, 1, 13)]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
def test_gpu_kv_stream_chunked_paths_bit_exact(monkeypatch):
    """Bit-exact parity between host Q8 reference and all 3 chunked KVStream paths on real ROCm GPU."""
    from exllamav3.ext import exllamav3_ext as ext
    from exllamav3.modules.attention_fn.qsa_triton import qsa_sparse_attend_rows

    dev = torch.device("cuda:0")
    di = dev.index or 0
    torch.manual_seed(123)

    qh, kvh, hd = 16, 2, 256
    num_pages = 32
    max_num_tokens = num_pages * PAGE_SIZE
    fake_attn = SimpleNamespace(num_q_heads=qh, num_kv_heads=kvh, head_dim=hd, sm_scale=hd ** -0.5)
    idxr = QSAIndexer(
        None, "qsa", hidden_size=256, n_heads=4, kv_heads=1,
        head_dim=64, token_budget=2048, compress_ratio=4, rms_norm_eps=1e-6,
    )

    layer = CacheLayer_quant(None, fake_attn, 0, max_num_tokens, k_bits=8, v_bits=8)
    layer.device = dev
    layer.qk = ext.kv_host_alloc(list(layer.qshape_k), torch.int, di)
    layer.qv = ext.kv_host_alloc(list(layer.qshape_v), torch.int, di)
    layer.sk = ext.kv_host_alloc(list(layer.qshape_s), torch.half, di)
    layer.sv = ext.kv_host_alloc(list(layer.qshape_s), torch.half, di)
    layer.kv_stream = KVStream(layer, dev, n_slots=6200)
    layer.kv_stream.compact_stage = True

    # Populate all 32 pages with quantized random K/V data
    bt_fill = torch.arange(num_pages, dtype=torch.int32, device=dev).view(1, num_pages)
    k_fill = torch.randn((1, max_num_tokens, kvh, hd), dtype=torch.half, device=dev)
    v_fill = torch.randn((1, max_num_tokens, kvh, hd), dtype=torch.half, device=dev)
    layer.update_kv_direct(torch.zeros((1,), dtype=torch.int32, device=dev), bt_fill, k_fill, v_fill, max_num_tokens)
    torch.cuda.synchronize()

    qk, sk, qv, sv, kb, vb = layer.get_qkv()

    def _ref_sparse(q_tensor, indices_tensor, bt_gpu):
        bsz, seq = q_tensor.shape[:2]
        R = bsz * seq
        q_rows = q_tensor.reshape(R, qh, hd).contiguous()
        bt_rows = bt_gpu.int().unsqueeze(1).expand(bsz, seq, -1).reshape(R, -1).contiguous()
        return qsa_sparse_attend_rows(
            q_rows, qk, qv, indices_tensor, fake_attn.sm_scale,
            block_table=bt_rows, page_size=PAGE_SIZE, qc=(sk, sv, kb, vb), n_kv_heads=kvh,
        ).view(bsz, seq, qh, hd)

    # Case A: bsz=7, seq=5 (chunked kvs.resolve for R=35 > slot_max_rows=16)
    bsz_a, seq_a, k_pad_a = 7, 5, 1536
    q_a = torch.randn((bsz_a, seq_a, qh, hd), dtype=torch.half, device=dev)
    bt_a_cpu = torch.tensor([
        [0, 1, 2, 3, 4, 5, 6, 7],
        [8, 9, 10, 11, 12, 13, 14, 15],
        [16, 17, 18, 19, 20, 21, 22, 23],
        [24, 25, 26, 27, 28, 29, 30, 31],
        [1, 3, 5, 7, 9, 11, 13, 15],
        [2, 4, 6, 8, 10, 12, 14, 16],
        [0, 5, 10, 15, 20, 25, 30, 31],
    ], dtype=torch.int32)
    bt_a = bt_a_cpu.to(dev)
    sl_a_cpu = torch.full((bsz_a,), 7 * PAGE_SIZE, dtype=torch.int32)
    ind_a = torch.full((bsz_a * seq_a, k_pad_a), -1, dtype=torch.int32, device=dev)
    pos_sample = torch.randint(0, 7 * PAGE_SIZE, (bsz_a * seq_a, 512), dtype=torch.int32, device=dev)
    ind_a[:, :512] = pos_sample
    monkeypatch.setattr(idxr, "select_indices_paged", lambda *a, **kw: ind_a)
    o_a = idxr.sparse_attend(layer, fake_attn, q_a, torch.zeros((bsz_a, seq_a, 4, 64), dtype=torch.half, device=dev), bt_a, sl_a_cpu, dense=False, params={"block_table": bt_a_cpu})
    o_a_ref = _ref_sparse(q_a, ind_a, bt_a)
    assert (o_a.float() - o_a_ref.float()).abs().max().item() <= 1e-3
    # Same-R comparison removes split-K count difference and confirms bit-exact KVStream resolve parity
    for b0, b1 in ((0, 3), (3, 6), (6, 7)):
        r0, r1 = b0 * seq_a, b1 * seq_a
        o_a_chunk_ref = _ref_sparse(q_a[b0:b1], ind_a[r0:r1], bt_a[b0:b1])
        assert torch.equal(o_a[b0:b1], o_a_chunk_ref)

    # Case B: bsz=4, seq=32 with EXL3_KV_STREAM_STAGE_MAX_PAGES=4 (multi-seq stage_compact chunking)
    monkeypatch.setenv("EXL3_KV_STREAM_STAGE_MAX_PAGES", "4")
    bsz_b, seq_b = 4, 32
    q_b = torch.randn((bsz_b, seq_b, qh, hd), dtype=torch.half, device=dev)
    bt_b_cpu = torch.tensor([
        [0, 1, 2, 0],
        [3, 4, 0, 0],
        [5, 6, 7, 0],
        [8, 9, 0, 0],
    ], dtype=torch.int32)
    bt_b = bt_b_cpu.to(dev)
    sl_b_cpu = torch.tensor([2 * PAGE_SIZE, 1 * PAGE_SIZE, 2 * PAGE_SIZE, 1 * PAGE_SIZE], dtype=torch.int32)
    ind_b = torch.randint(0, 2 * PAGE_SIZE, (bsz_b * seq_b, 1536), dtype=torch.int32, device=dev)
    # Keep within valid range for seqs with only 2 pages (512 tokens)
    ind_b[seq_b : 2 * seq_b] %= (1 * PAGE_SIZE + seq_b)
    ind_b[3 * seq_b : 4 * seq_b] %= (1 * PAGE_SIZE + seq_b)
    monkeypatch.setattr(idxr, "select_indices_paged", lambda *a, **kw: ind_b)
    o_b = idxr.sparse_attend(layer, fake_attn, q_b, torch.zeros((bsz_b, seq_b, 4, 64), dtype=torch.half, device=dev), bt_b, sl_b_cpu, dense=False, params={"block_table": bt_b_cpu})
    o_b_ref = _ref_sparse(q_b, ind_b, bt_b)
    assert torch.equal(o_b, o_b_ref), f"Case B mismatch max_diff={(o_b.float() - o_b_ref.float()).abs().max().item()}"

    # Case C: bsz=1, seq=40 with EXL3_KV_STREAM_STAGE_MAX_PAGES=1 (single seq over budget -> sliced kvs.resolve)
    monkeypatch.setenv("EXL3_KV_STREAM_STAGE_MAX_PAGES", "1")
    bsz_c, seq_c = 1, 40
    q_c = torch.randn((bsz_c, seq_c, qh, hd), dtype=torch.half, device=dev)
    bt_c_cpu = torch.tensor([[10, 11, 12, 13]], dtype=torch.int32)
    bt_c = bt_c_cpu.to(dev)
    sl_c_cpu = torch.tensor([3 * PAGE_SIZE], dtype=torch.int32)
    params_c = {"block_table": bt_c_cpu}
    o_c = idxr.sparse_attend(layer, fake_attn, q_c, torch.zeros((bsz_c, seq_c, 4, 64), dtype=torch.half, device=dev), bt_c, sl_c_cpu, dense=True, params=params_c)
    max_end_c = int(sl_c_cpu.max().item()) + seq_c
    k_pad_c = min(idxr.k_pad(), max(32, ((max_end_c + 31) // 32) * 32))
    pos_c = sl_c_cpu.to(device=dev, dtype=torch.int32).view(bsz_c, 1) + torch.arange(seq_c, device=dev, dtype=torch.int32).view(1, seq_c)
    ar_c = torch.arange(k_pad_c, device=dev, dtype=torch.int32).view(1, -1)
    ind_c_ref = torch.where(ar_c <= pos_c.view(-1, 1), ar_c, -1).contiguous()
    o_c_ref = _ref_sparse(q_c, ind_c_ref, bt_c)
    assert (o_c.float() - o_c_ref.float()).abs().max().item() <= 1e-3
    # Same-R check per sliced window (slot_max_rows(832) = 29)
    for s0, s1 in ((0, 29), (29, 40)):
        o_c_chunk_ref = _ref_sparse(q_c[:, s0:s1], ind_c_ref[s0:s1], bt_c)
        assert torch.equal(o_c[:, s0:s1], o_c_chunk_ref)

    layer.free()

