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
