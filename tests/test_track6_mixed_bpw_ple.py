"""CPU-only unit tests for Track #6 (PLE override + Mixed-BPW CPU MoE + trans-quant helpers)."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _write_synthetic_ngram_safetensors(
    path: Path,
    prefix: str,
    K: int,
    rows_per_shard: int,
    num_shards: int,
    num_heads: int = 4,
    seed: int = 0,
):
    from exllamav3.modules.quant.exl3_lib.ngram_codec import ROW_DIM, pack_rows

    total_rows = rows_per_shard * num_shards
    per_head = total_rows // num_heads
    assert per_head * num_heads == total_rows

    g = torch.Generator().manual_seed(seed + K * 17)
    states = torch.randint(0, 65536, (total_rows, ROW_DIM), dtype = torch.int32, generator = g)
    scales = (torch.rand(total_rows, generator = g) * 0.2 + 0.05).to(torch.float16)
    packed = pack_rows(states, scales, K)  # (total_rows, 1 + 10*K) int16

    head_offsets = torch.arange(0, total_rows, per_head, dtype = torch.int64)
    head_vocab_sizes = torch.full((num_heads,), per_head, dtype = torch.int64)
    layer_multipliers = torch.tensor([1, 131, 65537], dtype = torch.int64)
    head_bias = (torch.randn(num_heads, ROW_DIM, generator = g) * 0.02).to(torch.float16)

    tensors = {
        f"{prefix}.head_offsets": head_offsets,
        f"{prefix}.head_vocab_sizes": head_vocab_sizes,
        f"{prefix}.layer_multipliers": layer_multipliers,
        f"{prefix}.head_bias": head_bias,
    }
    for s in range(num_shards):
        lo = s * rows_per_shard
        hi = lo + rows_per_shard
        tensors[f"{prefix}.shard_{s}.trellis"] = packed[lo:hi].contiguous()

    save_file(
        tensors,
        str(path),
        metadata = {
            "format": "exl3_ngram_trellis",
            "version": "1",
            "K": str(K),
            "codebook": "mul1",
            "row_dim": str(ROW_DIM),
            "rows": str(total_rows),
            "shard_rows": str(rows_per_shard),
        },
    )
    return packed, head_offsets, head_bias


def test_ngram_env_override_and_unload(tmp_path: Path, monkeypatch):
    from exllamav3.loader.safetensors import SafetensorsCollection
    from exllamav3.modules.ngram_embedding import NGramEmbedding
    from exllamav3.modules.quant.exl3_lib.ngram_codec import ROW_DIM, dequant_rows, mul1_codebook

    prefix = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"
    base_dir = tmp_path / "base_model"
    base_dir.mkdir()
    base_file = base_dir / "ngram_embedding.safetensors"
    sidecar_file = tmp_path / "ngram_k3.safetensors"

    _write_synthetic_ngram_safetensors(base_file, prefix, K = 5, rows_per_shard = 8, num_shards = 2, seed = 1)
    packed_k3, offs_k3, bias_k3 = _write_synthetic_ngram_safetensors(
        sidecar_file, prefix, K = 3, rows_per_shard = 8, num_shards = 2, seed = 2
    )

    base_stc = SafetensorsCollection(str(base_dir))
    cfg = SimpleNamespace(
        directory = str(base_dir),
        stc = base_stc,
        infer_params = SimpleNamespace(ngram_stream_from_disk = True),
    )

    try:
        mod = NGramEmbedding(
            config = cfg,
            key = prefix,
            ngram_size = 3,
            heads_per_ngram = 2,
            ple_embed_dim = 4 * ROW_DIM,
            eos_token_id = 0,
            stream_from_disk = True,
        )

        # Without env: loads K=5 from base_dir
        monkeypatch.delenv("EXL3_NGRAM_FILE", raising = False)
        mod.load(torch.device("cpu"))
        assert mod.K == 5
        assert mod._override_stc is None
        mod.unload()

        # With EXL3_NGRAM_FILE: loads K=3 sidecar without touching base_file
        monkeypatch.setenv("EXL3_NGRAM_FILE", str(sidecar_file))
        mod.load(torch.device("cpu"))
        assert mod.K == 3
        assert mod._override_stc is not None
        assert mod.handles[0].filename == str(sidecar_file)

        # Reference forward must match explicit K=3 decode of sidecar rows
        x = torch.tensor([[0, 0, 5, 9, 12]], dtype = torch.long)  # ctx=2, out_len=3
        out = mod.forward_reference(x, {})
        assert out.shape == (1, 3, 4 * ROW_DIM)

        ids = mod.compute_ngram_ids(x, 3).reshape(-1)
        heads = (torch.searchsorted(offs_k3, ids, right = True) - 1).clamp(0, 3)
        expected = dequant_rows(packed_k3[ids], 3, mul1_codebook("cpu"), bias_k3[heads]).half()
        expected = expected.view(1, 3, 4 * ROW_DIM)
        assert torch.allclose(out, expected, atol = 1e-3, rtol = 1e-3)

        mod.unload()
        assert mod._override_stc is None

        # Missing override path must fail loudly
        monkeypatch.setenv("EXL3_NGRAM_FILE", str(tmp_path / "does_not_exist.safetensors"))
        with pytest.raises(FileNotFoundError):
            mod.load(torch.device("cpu"))
    finally:
        base_stc.close()


def _swz_trellis(t: torch.Tensor, swz: int) -> torch.Tensor:
    if not swz or t.shape[2] // 16 == 8:
        return t
    tk, tn, ps = t.shape
    return t.view(tk, tn // 8, 8, ps).permute(1, 0, 2, 3).contiguous().view(tk, tn, ps)


@pytest.mark.parametrize("swz", [0, 1])
def test_mixed_k_cpu_moe_kernel_parity(swz: int):
    """C++ CPU MoE kernel must handle K=3 and K=2 experts in the same layer identically to pure layers."""
    from exllamav3.ext import exllamav3_ext as ext

    hid, inter = 256, 128
    g = torch.Generator().manual_seed(42 + swz)

    def make_expert(K: int):
        def mk_proj(k, n):
            raw = torch.randint(-32768, 32767, (k // 16, n // 16, 16 * K), dtype = torch.int16, generator = g)
            suh = ((torch.randint(0, 2, (k,), generator = g).float() * 2 - 1) * 0.02).half()
            svh = ((torch.randint(0, 2, (n,), generator = g).float() * 2 - 1) * 0.02).half()
            return _swz_trellis(raw, swz), suh, svh

        return mk_proj(hid, inter), mk_proj(hid, inter), mk_proj(inter, hid)

    experts = [make_expert(3), make_expert(3), make_expert(2), make_expert(2)]

    def build_layer(elist):
        gt, gs, gv = [e[0][0] for e in elist], [e[0][1] for e in elist], [e[0][2] for e in elist]
        ut, us, uv = [e[1][0] for e in elist], [e[1][1] for e in elist], [e[1][2] for e in elist]
        dt, ds, dv = [e[2][0] for e in elist], [e[2][1] for e in elist], [e[2][2] for e in elist]
        return ext.exl3_moe_cpu_make_layer(gt, gs, gv, ut, us, uv, dt, ds, dv, [], [], [], 0, 0.0, swz)

    h_mix = build_layer(experts)
    h_k3 = build_layer(experts[:2])
    h_k2 = build_layer(experts[2:])

    try:
        x = torch.randn(2, hid).half()

        # Pure K=3 selection
        out_mix = torch.zeros(2, hid, dtype = torch.float32)
        out_ref = torch.zeros(2, hid, dtype = torch.float32)
        sel = torch.tensor([[0, 1], [1, 0]], dtype = torch.int32)
        w = torch.tensor([[0.6, 0.4], [0.3, 0.7]], dtype = torch.half)
        ext.exl3_moe_cpu_forward(h_mix, x, sel, w, out_mix, 4)
        ext.exl3_moe_cpu_forward(h_k3, x, sel, w, out_ref, 4)
        assert torch.allclose(out_mix, out_ref, atol = 1e-5, rtol = 1e-5)

        # Mixed K=3 + K=2 selection in one batch: sum of K=3 part + K=2 part
        sel_mix = torch.tensor([[0, 2], [3, 1]], dtype = torch.int32)
        w_mix = torch.tensor([[0.55, 0.45], [0.25, 0.75]], dtype = torch.half)
        out_both = torch.zeros(2, hid, dtype = torch.float32)
        ext.exl3_moe_cpu_forward(h_mix, x, sel_mix, w_mix, out_both, 4)

        out_p3 = torch.zeros(2, hid, dtype = torch.float32)
        out_p2 = torch.zeros(2, hid, dtype = torch.float32)
        # Evaluate only K=3 picks on h_k3, and only K=2 picks (remapped 2->0, 3->1) on h_k2
        ext.exl3_moe_cpu_forward(
            h_k3, x, torch.tensor([[0, -1], [-1, 1]], dtype = torch.int32), w_mix, out_p3, 4
        )
        ext.exl3_moe_cpu_forward(
            h_k2, x, torch.tensor([[-1, 0], [1, -1]], dtype = torch.int32), w_mix, out_p2, 4
        )
        assert torch.allclose(out_both, out_p3 + out_p2, atol = 1e-5, rtol = 1e-5)
    finally:
        ext.exl3_moe_cpu_free_layer(h_mix)
        ext.exl3_moe_cpu_free_layer(h_k3)
        ext.exl3_moe_cpu_free_layer(h_k2)


def test_host_mixed_bpw_stream_and_swap_guards():
    from exllamav3.model.moe_cpu_host import MoeCpuHost
    from exllamav3.modules.block_sparse_mlp_cpu import _plan_swap_candidates

    host = MoeCpuHost.__new__(MoeCpuHost)
    # 2 GPU experts + 4 CPU experts (local 0,1 at K=3; local 2,3 at K=2)
    exp_b_k3 = 1843200
    exp_b_k2 = 1228800
    host.specs = [{
        "expert_bytes": exp_b_k3,
        "proj_dims": {"g": (2560, 640, 3), "u": (2560, 640, 3), "d": (640, 2560, 3)},
    }]
    host.pinned = True
    host.wslot_size = 32 << 20
    host.layer_blocks = [[(0, 0), (0, exp_b_k3), (0, 2 * exp_b_k3), (0, 2 * exp_b_k3 + exp_b_k2)]]
    host.layer_expert_bytes = [[exp_b_k3, exp_b_k3, exp_b_k2, exp_b_k2]]
    host.layer_expert_k = [[(3, 3, 3), (3, 3, 3), (2, 2, 2), (2, 2, 2)]]

    assert host.expert_bytes_of(0, 0) == exp_b_k3
    assert host.expert_bytes_of(0, 2) == exp_b_k2
    assert host.expert_k_of(0, 2) == (2, 2, 2)
    assert host.is_stream_compatible(0, 0) is True
    assert host.is_stream_compatible(0, 1) is True
    assert host.is_stream_compatible(0, 2) is False
    assert host.is_stream_compatible(0, 3) is False
    assert host.is_prefill_streamable(0, 0) is True
    assert host.is_prefill_streamable(0, 2) is True
    assert host.is_prefill_streamable(0, 3) is True
    host.pinned = False
    assert host.is_prefill_streamable(0, 2) is False
    host.pinned = True

    # Fake split module matching _plan_swap_candidates attributes
    def mk_slot():
        return SimpleNamespace(
            inner = SimpleNamespace(
                trellis = torch.empty((160, 40, 48), dtype = torch.int16)
            )
        )

    mod = SimpleNamespace(
        device = None,
        gated = True,
        num_experts = 6,
        cpu_split_first = 2,
        cpu_host = host,
        cpu_layer_idx = 0,
        gates = [mk_slot(), mk_slot()],
        ups = [mk_slot(), mk_slot()],
        downs = [mk_slot(), mk_slot()],
        _split_map = torch.tensor([0, 1, 2, 3, 4, 5], dtype = torch.long),
        # Router 4 (local=2, K=2) is hottest (1000) and MUST be skipped; router 3 (local=1, K=3, hit=900) swaps
        _split_hist = torch.tensor([1.0, 2.0, 5.0, 900.0, 1000.0, 50.0], dtype = torch.float),
    )

    _, pairs = _plan_swap_candidates([mod], budget = 2)
    assert len(pairs) == 1
    _, r_cold, r_hot, slot, local = pairs[0]
    assert (r_cold, r_hot, slot, local) == (1, 3, 1, 1)


def test_parse_overlay_paths_and_requant_helpers(tmp_path: Path):
    from exllamav3.model.moe_cpu_host import parse_moe_cpu_overlay_paths
    from tools.requant_cold_experts import (
        detect_expert_projections,
        matrix_from_tiles,
        select_cold_experts,
        tiles_from_matrix,
    )

    p1 = tmp_path / "ov1"
    p2 = tmp_path / "ov2.safetensors"
    p1.mkdir()
    p2.write_bytes(b"")

    assert parse_moe_cpu_overlay_paths("") == []
    assert parse_moe_cpu_overlay_paths(f" {p1} , {p2} ") == [str(p1), str(p2)]
    with pytest.raises(FileNotFoundError):
        parse_moe_cpu_overlay_paths(str(tmp_path / "missing.safetensors"))

    stats = {
        "model.language_model.layers.0.mlp": [100, 10, 50, 5, 1, 200],
        "model.language_model.layers.1.mlp": [1, 2, 3, 4, 5, 6],
        "mtp.layers.0.mlp": [1, 2, 3, 4, 5, 6],
    }
    plan = select_cold_experts(stats, cold_n = 2, protect_top = 3, layer_range = (0, 2))
    assert len(plan) == 2
    assert plan[0][0].endswith(".layers.0.mlp")
    assert plan[0][2] == [3, 4]  # coldest 2 outside top 3 (5, 0, 2)
    assert plan[1][2] == [0, 1]

    # Exact tile reshape permutation roundtrip (matches fallback_quant convention)
    k, n = 64, 128
    mat = torch.randn(k, n, dtype = torch.float)
    perm_a = [0] * 256
    for t in range(32):
        r0 = (t % 4) * 2
        c0 = t // 4
        for dr, rr in enumerate((r0, r0 + 1, r0 + 8, r0 + 9)):
            perm_a[t * 8 + dr] = rr * 16 + c0
            perm_a[t * 8 + 4 + dr] = rr * 16 + (c0 + 8)
    perm = torch.tensor(perm_a, dtype = torch.int64)
    perm_i = torch.argsort(perm)

    tiles, tk, tn = tiles_from_matrix(mat, perm)
    fake_idx = torch.arange(tiles.numel(), dtype = torch.int16).view_as(tiles)
    mat_back, enc = matrix_from_tiles(tiles, fake_idx, tk, tn, perm_i)
    assert enc.shape == (tk, tn, 256)
    assert torch.equal(mat, mat_back)

    # Check detect_expert_projections on experts.{e}.{proj} layout
    from exllamav3.loader.safetensors import SafetensorsCollection
    mdir = tmp_path / "dummy_moe"
    mdir.mkdir()
    save_file({
        "model.language_model.layers.0.mlp.experts.7.gate_proj.trellis": torch.zeros((2, 2, 48), dtype = torch.int16),
        "model.language_model.layers.0.mlp.experts.7.up_proj.trellis": torch.zeros((2, 2, 48), dtype = torch.int16),
        "model.language_model.layers.0.mlp.experts.7.down_proj.trellis": torch.zeros((2, 2, 48), dtype = torch.int16),
    }, str(mdir / "part.safetensors"))
    stc = SafetensorsCollection(str(mdir))
    try:
        gated, projs, kfn = detect_expert_projections(stc, "model.language_model.layers.0.mlp", 7)
        assert gated is True
        assert projs == ["gate_proj", "up_proj", "down_proj"]
        assert kfn("up_proj", 7) == "model.language_model.layers.0.mlp.experts.7.up_proj"
    finally:
        stc.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "CUDA/ROCm required")
def test_batch_recon_mixed_k2_swizzled_parity():
    import torch.nn.functional as F
    from exllamav3.modules.moe_batch_recon import BatchReconLayer
    from exllamav3.modules.quant import LinearEXL3

    dev = torch.device("cuda:0")
    dim, inter, K = 256, 128, 2
    g = torch.Generator(device = "cpu").manual_seed(42)

    def rand_sign(n):
        s = torch.randint(0, 2, (n,), generator = g, dtype = torch.int32)
        return (1.0 - s.to(torch.float16) * 2.0).to(dev)

    def swizzle(t):
        tk, tn, ts = t.shape
        return t.view(tk, tn // 8, 8, ts).permute(1, 0, 2, 3).contiguous()

    mul1 = torch.tensor(0x83DCD12D, dtype = torch.uint32).view(torch.int32).to(dev)
    experts = []
    suh_g, svh_g, suh_u, svh_u, suh_d, svh_d = [], [], [], [], [], []
    ptrs_g, ptrs_u, ptrs_d = [], [], []
    keep_alive = []

    for _ in range(2):
        tg = torch.randint(-32768, 32768, (dim // 16, inter // 16, 16 * K), generator = g, dtype = torch.int16).to(dev)
        tu = torch.randint(-32768, 32768, (dim // 16, inter // 16, 16 * K), generator = g, dtype = torch.int16).to(dev)
        td = torch.randint(-32768, 32768, (inter // 16, dim // 16, 16 * K), generator = g, dtype = torch.int16).to(dev)
        sg_in, sg_out = rand_sign(dim), rand_sign(inter)
        su_in, su_out = rand_sign(dim), rand_sign(inter)
        sd_in, sd_out = rand_sign(inter), rand_sign(dim)
        suh_g.append(sg_in); svh_g.append(sg_out)
        suh_u.append(su_in); svh_u.append(su_out)
        suh_d.append(sd_in); svh_d.append(sd_out)

        sw_g, sw_u, sw_d = swizzle(tg), swizzle(tu), swizzle(td)
        keep_alive.extend([sw_g, sw_u, sw_d])
        ptrs_g.append(sw_g.data_ptr())
        ptrs_u.append(sw_u.data_ptr())
        ptrs_d.append(sw_d.data_ptr())

        lg = LinearEXL3(None, dim, inter, suh = sg_in, svh = sg_out, trellis = tg, mul1 = mul1)
        lu = LinearEXL3(None, dim, inter, suh = su_in, svh = su_out, trellis = tu, mul1 = mul1)
        ld = LinearEXL3(None, inter, dim, suh = sd_in, svh = sd_out, trellis = td, mul1 = mul1)
        experts.append((lg, lu, ld))

    layer = BatchReconLayer(
        dims_g = (dim, inter, 3),
        dims_u = (dim, inter, 3),
        dims_d = (inter, dim, 3),
        cb_g = (False, True),
        cb_u = (False, True),
        cb_d = (False, True),
        activation = 0,
        act_limit = 0.0,
        device = dev,
        scales = {"g": (suh_g, svh_g), "u": (suh_u, svh_u), "d": (suh_d, svh_d)},
        swizzled = True,
    )

    rows = 12
    y = (torch.randn((rows, dim), generator = g, dtype = torch.float16) * 0.2).to(dev)
    y_ext = torch.zeros((rows + 1, dim), dtype = torch.float16, device = dev)
    y_ext[:rows] = y
    out_ext = torch.zeros((rows + 1, dim), dtype = torch.float32, device = dev)

    tok_0 = torch.tensor([0, 1, 2, 3, 4, 5], dtype = torch.long, device = dev)
    tok_1 = torch.tensor([4, 5, 6, 7, 8, 9, 10, 11], dtype = torch.long, device = dev)
    w_0 = torch.linspace(0.2, 0.7, 6, dtype = torch.float16, device = dev)
    w_1 = torch.linspace(0.3, 0.8, 8, dtype = torch.float16, device = dev)
    tok_ext = torch.cat([tok_0, tok_1, torch.tensor([rows], dtype = torch.long, device = dev)])
    w_ext = torch.cat([w_0, w_1, torch.tensor([0.0], dtype = torch.float16, device = dev)])

    layer.run_group(
        y_ext,
        out_ext,
        tok_ext,
        w_ext,
        ids = [0, 1],
        starts = [0, 6],
        counts = [6, 8],
        ptrs = (ptrs_g, ptrs_u, ptrs_d),
        ks = (2, 2, 2),
    )
    torch.cuda.synchronize()

    ref = torch.zeros((rows, dim), dtype = torch.float32, device = dev)
    for idx, tok, w in [(0, tok_0, w_0), (1, tok_1, w_1)]:
        lg, lu, ld = experts[idx]
        xi = y.index_select(0, tok).contiguous()
        hg = lg.forward(xi, {"reconstruct": True}, out_dtype = torch.half)
        hu = lu.forward(xi, {"reconstruct": True}, out_dtype = torch.half)
        h = (F.silu(hg) * hu).to(torch.float16).contiguous()
        out_e = ld.forward(h, {"reconstruct": True}, out_dtype = torch.float32)
        ref.index_add_(0, tok, out_e * w.unsqueeze(1).float())

    got = out_ext[:rows]
    cos = F.cosine_similarity(got.flatten(), ref.flatten(), dim = 0).item()
    rel_l2 = ((got - ref).norm() / ref.norm().clamp_min(1e-6)).item()
    assert cos > 0.9999, f"cos={cos}"
    assert rel_l2 < 5e-3, f"rel_l2={rel_l2}"
    assert torch.allclose(got, ref, atol = 0.5, rtol = 5e-2), (
        f"max_diff={(got - ref).abs().max().item()}"
    )

