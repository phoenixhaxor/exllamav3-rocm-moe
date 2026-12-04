"""Unit & GPU parity tests for Qwen4-35B-A3B support (Tahap 1).

Covers:
1. Qwen4MoeForConditionalGeneration / Qwen4MoeForCausalLM / Qwen4ForConditionalGeneration /
   Qwen4ForCausalLM config parsing (including indexed_attention alias, 1M max_position_embeddings,
   optional vision tower, MTP stub, PLE head_dim=128) and Model.from_config construction.
2. Dynamic row_dim (128 & 160) in ngram_codec, NgramTableReader, NGramEmbedding, quantize_tiles,
   quantize_rows, and ext.ngram_dequant.
3. Raised ROCm fused decode MAX_BSZN=16 in exl3_moe_coop across bsz=1..16 (top_k=8 and top_k=10).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _write_dummy_safetensors(directory: Path):
    save_file({"_dummy": torch.zeros(1, dtype = torch.float16)}, str(directory / "model.safetensors"))


def _qwen4_35b_config_dict(arch: str = "Qwen4MoeForConditionalGeneration", *, use_indexed_alias: bool = False) -> dict:
    attn_type = "indexed_attention" if use_indexed_alias else "full_attention"
    layer_types = ["linear_attention", "linear_attention", "linear_attention", attn_type] * 10
    text_cfg = {
        "attention_bias": False,
        "attention_dropout": 0.0,
        "bos_token_id": 248044,
        "dtype": "bfloat16",
        "eos_token_id": 248044,
        "full_attention_interval": 4,
        "hc_count": 4,
        "hc_lowrank": 256,
        "head_dim": 256,
        "heads_per_ngram": 8,
        "hidden_act": "silu",
        "hidden_size": 2048,
        "indexer_budget": 2048,
        "indexer_compress_ratio": 4,
        "indexer_head_dim": 128,
        "indexer_kv_heads": 1,
        "indexer_n_heads": 4,
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 128,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 32,
        "linear_value_head_dim": 128,
        "max_position_embeddings": 1048576,
        "model_type": "qwen4_moe_text",
        "moe_intermediate_size": 512,
        "mtp_num_hidden_layers": 1,
        "mtp_use_dedicated_embeddings": False,
        "ngram_size": 3,
        "num_attention_heads": 16,
        "num_experts": 256,
        "num_experts_per_tok": 8,
        "num_hidden_layers": 40,
        "num_key_value_heads": 2,
        "output_gate_type": "sigmoid",
        "partial_rotary_factor": 0.25,
        "ple_conv_kernel_size": 4,
        "ple_embed_dim": 2048,
        "ple_layer_ids": [2],
        "rms_norm_eps": 1e-06,
        "rope_parameters": {
            "mrope_interleaved": True,
            "mrope_section": [11, 11, 10],
            "partial_rotary_factor": 0.25,
            "rope_theta": 10000000,
            "rope_type": "default",
        },
        "shared_expert_intermediate_size": 512,
        "tie_word_embeddings": False,
        "vocab_size": 248320,
        "layer_types": layer_types,
    }
    if arch == "Qwen4MoeForCausalLM":
        return {"architectures": [arch], "model_type": "qwen4_moe", **text_cfg}
    if arch in ("Qwen4ForConditionalGeneration", "Qwen4ForCausalLM"):
        dense_text = {
            k: v for k, v in text_cfg.items()
            if k not in (
                "moe_intermediate_size",
                "num_experts",
                "num_experts_per_tok",
                "shared_expert_intermediate_size",
                "ple_layer_ids",
                "ple_embed_dim",
                "ple_conv_kernel_size",
                "ngram_size",
                "heads_per_ngram",
            )
        }
        dense_text["intermediate_size"] = 6144
        if arch == "Qwen4ForCausalLM":
            return {"architectures": [arch], "model_type": "qwen4", **dense_text}
        return {
            "architectures": [arch],
            "model_type": "qwen4",
            "image_token_id": 248056,
            "vision_start_token_id": 248053,
            "vision_end_token_id": 248054,
            "text_config": dense_text,
            "tie_word_embeddings": False,
        }
    return {
        "architectures": [arch],
        "model_type": "qwen4_moe",
        "image_token_id": 248056,
        "vision_start_token_id": 248053,
        "vision_end_token_id": 248054,
        "text_config": text_cfg,
        "tie_word_embeddings": False,
        "vision_config": {
            "depth": 27,
            "hidden_act": "gelu_pytorch_tanh",
            "hidden_size": 1152,
            "intermediate_size": 4304,
            "model_type": "qwen4_moe_vision",
            "num_heads": 16,
            "num_position_embeddings": 2304,
            "out_hidden_size": 2048,
            "patch_size": 16,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
        },
    }


def _write_preprocessor_cfg(directory: Path):
    pp = {
        "size": {"longest_edge": 16777216, "shortest_edge": 65536},
        "patch_size": 16,
        "temporal_patch_size": 2,
        "merge_size": 2,
        "image_mean": [0.5, 0.5, 0.5],
        "image_std": [0.5, 0.5, 0.5],
        "image_processor_type": "Qwen2VLImageProcessorFast",
    }
    (directory / "preprocessor_config.json").write_text(json.dumps(pp))


@pytest.mark.parametrize("with_vision", [False, True])
@pytest.mark.parametrize("use_indexed_alias", [False, True])
def test_qwen4_35b_config_and_model_construction(tmp_path: Path, with_vision: bool, use_indexed_alias: bool):
    from exllamav3.model.config import Config
    from exllamav3.model.model import Model
    from exllamav3.modules.ple import PLELayer

    d = tmp_path / f"qwen4_v{int(with_vision)}_i{int(use_indexed_alias)}"
    d.mkdir()
    _write_dummy_safetensors(d)
    (d / "config.json").write_text(
        json.dumps(_qwen4_35b_config_dict("Qwen4MoeForConditionalGeneration", use_indexed_alias = use_indexed_alias))
    )
    if with_vision:
        _write_preprocessor_cfg(d)

    cfg = Config.from_directory(str(d))
    try:
        assert cfg.architecture == "Qwen4MoeForConditionalGeneration"
        assert cfg.num_hidden_layers == 40
        assert cfg.hidden_size == 2048
        assert cfg.num_experts == 256
        assert cfg.num_experts_per_tok == 8
        assert cfg.max_position_embeddings == 1048576
        assert cfg.layer_types.count("full_attention") == 10
        assert cfg.layer_types.count("linear_attention") == 30
        assert cfg.ple_embed_dim == 2048
        assert (cfg.vision is not None) == with_vision

        model = Model.from_config(cfg)
        ple_layers = [m for m in model.modules if isinstance(m, PLELayer)]
        assert len(ple_layers) == 1
        assert ple_layers[0].ple_embedding.head_dim == 128
        assert hasattr(model, "loop_adapter")
        assert model.get_layer_instances(10) == [(10, 0)]
        model.prepare_layer_map()
        assert len(model.fwd_modules) == len(model.modules)
    finally:
        cfg.stc.close()


@pytest.mark.parametrize("arch", ["Qwen4MoeForCausalLM", "Qwen4ForConditionalGeneration", "Qwen4ForCausalLM"])
def test_qwen4_family_variants_construct(tmp_path: Path, arch: str):
    from exllamav3.model.config import Config
    from exllamav3.model.model import Model

    d = tmp_path / arch
    d.mkdir()
    _write_dummy_safetensors(d)
    (d / "config.json").write_text(json.dumps(_qwen4_35b_config_dict(arch)))

    cfg = Config.from_directory(str(d))
    try:
        assert cfg.architecture == arch
        model = Model.from_config(cfg)
        assert len(model.modules) > 0
        assert hasattr(model, "loop_adapter")
    finally:
        cfg.stc.close()


@pytest.mark.parametrize("dim", [128, 160])
@pytest.mark.parametrize("K", [2, 3, 4, 5])
def test_ngram_codec_dynamic_dims(dim: int, K: int):
    from exllamav3.modules.quant.exl3_lib.ngram_codec import (
        dequant_rows,
        mul1_codebook,
        pack_rows,
        ring_dim,
        unpack_rows,
        words_per_row,
    )

    g = torch.Generator().manual_seed(1000 + dim + K)
    # Build consistent tail-biting ring states from K-bit symbols (matches quantize_tiles output invariant)
    symbols = torch.randint(0, 1 << K, (16, dim), dtype = torch.int64, generator = g)
    states = torch.zeros_like(symbols)
    for j in range((15 + K) // K):
        states |= torch.roll(symbols, j, dims = 1) << (j * K)
    states &= 0xFFFF
    scales = (torch.rand(16, generator = g) * 0.3 + 0.05).to(torch.float16)
    packed = pack_rows(states, scales, K)
    assert packed.shape == (16, words_per_row(K, dim))
    assert ring_dim(packed.shape[1], K) == dim

    unpacked_states, unpacked_scales = unpack_rows(packed, K)
    assert torch.equal(unpacked_states, states)
    assert torch.equal(unpacked_scales, scales)

    cb = mul1_codebook("cpu")
    bias = (torch.randn(16, dim, generator = g) * 0.05).to(torch.float16)
    out = dequant_rows(packed, K, cb, bias)
    assert out.shape == (16, dim)
    assert torch.isfinite(out).all()


def test_ngram_override_and_reader_dim128(tmp_path: Path, monkeypatch):
    from exllamav3.conversion.ngram import NgramTableReader
    from exllamav3.loader.safetensors import SafetensorsCollection
    from exllamav3.modules.ngram_embedding import NGramEmbedding
    from exllamav3.modules.quant.exl3_lib.ngram_codec import dequant_rows, mul1_codebook, pack_rows, words_per_row

    prefix = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"
    dim = 128
    K = 4
    total_rows = 16
    num_heads = 4
    g = torch.Generator().manual_seed(42)
    states = torch.randint(0, 65536, (total_rows, dim), dtype = torch.int32, generator = g)
    scales = (torch.rand(total_rows, generator = g) * 0.2 + 0.05).to(torch.float16)
    packed = pack_rows(states, scales, K)
    assert packed.shape == (total_rows, words_per_row(K, dim))

    head_offsets = torch.arange(0, total_rows, total_rows // num_heads, dtype = torch.int64)
    head_vocab_sizes = torch.full((num_heads,), total_rows // num_heads, dtype = torch.int64)
    layer_multipliers = torch.tensor([1, 131, 65537], dtype = torch.int64)
    head_bias = (torch.randn(num_heads, dim, generator = g) * 0.02).to(torch.float16)

    ng_file = tmp_path / "ngram_dim128_k4.safetensors"
    save_file(
        {
            f"{prefix}.head_offsets": head_offsets,
            f"{prefix}.head_vocab_sizes": head_vocab_sizes,
            f"{prefix}.layer_multipliers": layer_multipliers,
            f"{prefix}.head_bias": head_bias,
            f"{prefix}.shard_0.trellis": packed[:8].contiguous(),
            f"{prefix}.shard_1.trellis": packed[8:].contiguous(),
        },
        str(ng_file),
        metadata = {
            "format": "exl3_ngram_trellis",
            "version": "1",
            "K": str(K),
            "codebook": "mul1",
            "row_dim": str(dim),
            "rows": str(total_rows),
            "shard_rows": "8",
        },
    )

    reader = NgramTableReader(str(ng_file))
    try:
        assert reader.row_dim == dim
        assert reader.row_words == words_per_row(K, dim)
        idx = torch.tensor([0, 5, 11, 15], dtype = torch.int64)
        ref_heads = (torch.searchsorted(head_offsets, idx, right = True) - 1).clamp(0, num_heads - 1)
        expected = dequant_rows(packed[idx], K, mul1_codebook("cpu"), head_bias[ref_heads]).half()
        got = reader.dequant(idx, "cpu")
        assert torch.allclose(got, expected, atol = 1e-3, rtol = 1e-3)
    finally:
        reader.close()

    base_dir = tmp_path / "base"
    base_dir.mkdir()
    _write_dummy_safetensors(base_dir)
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
            ple_embed_dim = num_heads * dim,
            eos_token_id = 0,
            stream_from_disk = True,
        )
        monkeypatch.setenv("EXL3_NGRAM_FILE", str(ng_file))
        mod.load(torch.device("cpu"))
        assert mod.K == K
        assert mod.head_dim == dim
        assert mod.weights_numel() == total_rows * dim
        x = torch.tensor([[0, 0, 3, 7, 11]], dtype = torch.long)
        out = mod.forward_reference(x, {})
        assert out.shape == (1, 3, num_heads * dim)
        mod.unload()
    finally:
        base_stc.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "GPU required for quantize_tiles/ngram_dequant/rdna3 parity")
@pytest.mark.parametrize("dim", [128, 160])
@pytest.mark.parametrize("K", [2, 3, 4, 5])
def test_quantize_tiles_and_ngram_dequant_gpu_parity(dim: int, K: int):
    from exllamav3.conversion.ngram import quantize_rows
    from exllamav3.ext import exllamav3_ext as ext
    from exllamav3.modules.quant.exl3_lib.ngram_codec import dequant_rows, mul1_codebook, pack_rows
    from exllamav3.modules.quant.exl3_lib.quantize import get_temp_buffers, quantize_tiles

    dev = torch.device("cuda:0")
    g = torch.Generator().manual_seed(500 + dim * 10 + K)
    N = 64
    num_heads = 4
    rows = (torch.randn((N, dim), generator = g) * 0.5).to(dev)
    bias_table = (torch.randn((num_heads, dim), generator = g) * 0.05).half().to(dev)
    heads = torch.arange(N, dtype = torch.int32, device = dev) % num_heads

    try:
        # Always verify ext.ngram_dequant parity on GPU across all (dim, K) with valid packed rows
        symbols = torch.randint(0, 1 << K, (N, dim), dtype = torch.int64, generator = g)
        states = torch.zeros_like(symbols)
        for j in range((15 + K) // K):
            states |= torch.roll(symbols, j, dims = 1) << (j * K)
        states &= 0xFFFF
        scales = (torch.rand(N, generator = g) * 0.25 + 0.05).to(torch.float16)
        packed_direct = pack_rows(states, scales, K).to(dev)
        out_direct = torch.empty((N, dim), dtype = torch.half, device = dev)
        ext.ngram_dequant(packed_direct, K, heads, bias_table, out_direct)
        torch.cuda.synchronize()
        cb = mul1_codebook(dev)
        ref_direct = dequant_rows(packed_direct, K, cb, bias_table[heads].float()).half()
        assert torch.allclose(out_direct, ref_direct, atol = 2e-3, rtol = 2e-3)

        # Non-optimized K=2 fallback allocates 256-tile short buffer (~1.0-1.25 GiB), which may exceed
        # free VRAM while a serving process is resident; check scratch feasibility before running it
        optimized, wave = ext.quantize_tiles_scratch(dev.index, K, False, True, dim)
        free_bytes, _ = torch.cuda.mem_get_info(dev)
        need_bytes = (
            wave * dim * ((65536 >> K) // (8 if K == 1 else 1))
            if optimized else
            256 * dim * (65536 >> K) * 2 + (128 << 20)
        )
        if not optimized and free_bytes < need_bytes:
            return

        tiles = (torch.randn((16, dim), generator = g) * 0.4).float().to(dev)
        q_tiles, idx_tiles = quantize_tiles(tiles, {"K": K, "mul1": True})
        assert q_tiles.shape == (16, dim)
        assert idx_tiles.shape == (16, dim)
        assert torch.isfinite(q_tiles).all()

        packed, deq_quant = quantize_rows(rows, bias_table[heads], K)
        assert packed.shape == (N, 1 + dim * K // 16)
        assert torch.isfinite(deq_quant).all()

        out_gpu = torch.empty((N, dim), dtype = torch.half, device = dev)
        ext.ngram_dequant(packed, K, heads, bias_table, out_gpu)
        torch.cuda.synchronize()

        ref = dequant_rows(packed, K, cb, bias_table[heads].float()).half()
        assert torch.allclose(out_gpu, ref, atol = 2e-3, rtol = 2e-3)
    finally:
        get_temp_buffers.cache_clear()
        torch.cuda.empty_cache()


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "GPU required for ROCm RDNA3 MoE decode test")
@pytest.mark.parametrize("bsz,topk", [(1, 8), (8, 8), (10, 8), (12, 8), (16, 8), (10, 10), (16, 10)])
def test_rdna3_moe_decode_bsz_up_to_16(bsz: int, topk: int):
    from exllamav3.ext import exllamav3_ext as ext
    from exllamav3.modules.block_sparse_mlp import MAX_BSZN, RDNA3_MOE_MAX_TOKENS
    from tests.test_moe_coop import Proj, act_ref

    assert MAX_BSZN == 16 and RDNA3_MOE_MAX_TOKENS == 16

    dev = torch.device("cuda:0")
    gen = torch.Generator().manual_seed(900 + bsz * 31 + topk)
    H = 256
    I = 256
    E = 16
    Kg = Ku = Kd = 4
    cb = 2  # mul1

    gate = Proj(H, I, Kg, cb, False, gen, E)
    up = Proj(H, I, Ku, cb, False, gen, E)
    down = Proj(I, H, Kd, cb, False, gen, E)
    x = (torch.randn((bsz, H), generator = gen) * 0.05).half().to(dev)
    sel = torch.stack([torch.randperm(E, generator = gen)[:topk] for _ in range(bsz)]).to(dev)
    rw = (torch.rand((bsz, topk), generator = gen) * 0.9 + 0.1).half().to(dev)

    ref = torch.zeros((bsz, H), dtype = torch.float, device = dev)
    for b in range(bsz):
        for k in range(topk):
            e = int(sel[b, k])
            w = float(rw[b, k])
            u = up.ref(x[b:b + 1], e)
            g = gate.ref(x[b:b + 1], e)
            a = act_ref("silu", True, g, u, 0.0).half()
            d = down.ref(a, e)
            ref[b] += w * d[0]

    pmax = bsz * (topk + 1)
    tabs = torch.empty((6 * pmax + bsz,), dtype = torch.long, device = dev)
    c_gu = torch.empty((2 * pmax, I), dtype = torch.half, device = dev)
    c_d = torch.empty((pmax, H), dtype = torch.float, device = dev)
    out = torch.empty((bsz, H), dtype = torch.float, device = dev)

    ok = ext.exl3_rdna3_moe_decode(
        x.contiguous(), sel.contiguous(), rw.contiguous(),
        *gate.tabs, *up.tabs, *down.tabs,
        float(Ku), float(Kd), False, True,
        E, tabs, c_gu, c_d, out,
        None, None, 0.0,
    )
    assert ok, f"exl3_rdna3_moe_decode declined bsz={bsz}, topk={topk}"
    torch.cuda.synchronize()
    assert torch.isfinite(out).all()
    scale = ref.abs().max().item()
    err = (out - ref).abs().max().item()
    assert err <= 5e-3 * scale, f"max err {err:.3e} vs scale {scale:.3e} at bsz={bsz}, topk={topk}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "GPU required for BC_GatedMLP MAX_BSZN=16 test")
@pytest.mark.parametrize("bsz", [1, 8, 10, 12, 16])
def test_bc_gated_mlp_bsz_up_to_16(bsz: int):
    from exllamav3.ext import exllamav3_ext as ext
    from exllamav3.modules.mlp import MAX_BSZN
    from tests.test_moe_coop import Proj, act_ref

    assert MAX_BSZN == 16

    dev = torch.device("cuda:0")
    gen = torch.Generator().manual_seed(1200 + bsz)
    H = 256
    I = 256
    K = 4
    cb = 2  # mul1

    gate = Proj(H, I, K, cb, False, gen, 1)
    up = Proj(H, I, K, cb, False, gen, 1)
    down = Proj(I, H, K, cb, False, gen, 1)

    xh_g = torch.empty((1, H), dtype = torch.half, device = dev)
    xh_u = torch.empty((1, H), dtype = torch.half, device = dev)
    xh_d = torch.empty((1, I), dtype = torch.half, device = dev)
    bc_g = ext.BC_LinearEXL3(gate.trellis[0], gate.suh[0], gate.svh[0], float(K), None, False, True, xh_g)
    bc_u = ext.BC_LinearEXL3(up.trellis[0], up.suh[0], up.svh[0], float(K), None, False, True, xh_u)
    bc_d = ext.BC_LinearEXL3(down.trellis[0], down.suh[0], down.svh[0], float(K), None, False, True, xh_d)

    guh = torch.empty((2, MAX_BSZN, H), dtype = torch.half, device = dev)
    gu = torch.empty((2, MAX_BSZN, I), dtype = torch.half, device = dev)
    a = torch.empty((1, MAX_BSZN, I), dtype = torch.half, device = dev)
    down_xh = torch.empty((1, MAX_BSZN, I), dtype = torch.half, device = dev)
    bc = ext.BC_GatedMLP(
        guh, gu, a, down_xh,
        None, None, None, 0.0, False, False,
        True, False, False,
        bc_g, bc_u, bc_d, 0.0,
    )

    x = (torch.randn((1, bsz, H), generator = gen) * 0.05).half().to(dev)
    d = torch.empty((1, bsz, H), dtype = torch.float, device = dev)
    # Run twice so both eager (1st call) and HIP graph replay (2nd call) at bsz<=16 execute
    bc.run_bszN(x, d)
    bc.run_bszN(x, d)
    torch.cuda.synchronize()

    ref_g = gate.ref(x[0], 0)
    ref_u = up.ref(x[0], 0)
    ref_a = act_ref("silu", True, ref_g, ref_u, 0.0).half()
    ref_d = down.ref(ref_a, 0)

    assert torch.isfinite(d).all()
    scale = ref_d.abs().max().item()
    err = (d[0] - ref_d).abs().max().item()
    assert err <= 5e-3 * scale, f"BC_GatedMLP bsz={bsz}: max err {err:.3e} vs scale {scale:.3e}"
