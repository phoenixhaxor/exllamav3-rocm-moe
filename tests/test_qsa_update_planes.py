"""GPU parity tests for the fused HIP QSA indexer plane-update kernel (ext.qsa_update_planes)."""
import os
import sys
from types import SimpleNamespace
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from exllamav3.constants import PAGE_SIZE
from exllamav3.modules.qsa_indexer import QSAIndexer
from exllamav3.modules.rmsnorm import RMSNorm
from exllamav3.util.rope import RoPE, RopeSettings, RopeStyle


def _make_indexer_and_rope(dev: torch.device, hidden_size: int = 256, n_heads: int = 4, dk: int = 128, rope_r: int = 64):
    torch.manual_seed(1234)
    idxr = QSAIndexer(
        None, "qsa", hidden_size=hidden_size, n_heads=n_heads, kv_heads=1,
        head_dim=dk, token_budget=2048, compress_ratio=4, rms_norm_eps=1e-6,
    )
    qn = RMSNorm(None, "qsa.qn", 1e-6, constant_bias=1.0)
    qn.weight = (torch.randn((dk,), dtype=torch.half, device=dev) * 0.1)
    kn = RMSNorm(None, "qsa.kn", 1e-6, constant_bias=1.0)
    kn.weight = (torch.randn((dk,), dtype=torch.half, device=dev) * 0.1)
    idxr.q_layernorm = qn
    idxr.k_layernorm = kn

    proj_w = (torch.randn((hidden_size, (n_heads + 1) * dk), dtype=torch.half, device=dev) * 0.05)
    idxr.index_qk_proj = SimpleNamespace(forward=lambda x, p: x.view(-1, hidden_size) @ proj_w)

    rs = RopeSettings(
        head_dim=dk,
        rotary_dim=rope_r,
        rope_theta=1000000.0,
        rope_style=RopeStyle.NEOX,
        partial_rotary_factor=rope_r / dk,
        max_position_embeddings=32768,
    )
    rope = RoPE(dev, rs)
    return idxr, rope


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
@pytest.mark.parametrize("bsz,seqlen,pos_list", [
    (1, 1, [0]),
    (1, 1, [1]),
    (1, 1, [2]),
    (1, 1, [3]),
    (1, 1, [255]),
    (4, 1, [0, 3, 255, 259]),
    (15, 1, [i * 17 + (i % 4) for i in range(15)]),
    (1, 4, [254]),
    (2, 4, [254, 12]),
    (2, 17, [3, 253]),
])
def test_gpu_qsa_update_planes_matches_triton(monkeypatch, bsz, seqlen, pos_list):
    dev = torch.device("cuda:0")
    cr, dk, n_pages = 4, 128, 32
    idxr_ref, rope = _make_indexer_and_rope(dev, dk=dk)
    idxr_dut, _ = _make_indexer_and_rope(dev, dk=dk)

    # Pre-seed raw_k and pooled identically so partial pool accumulation reads identical history
    g = torch.Generator(device="cpu").manual_seed(777)
    raw_init = (torch.randn((n_pages, PAGE_SIZE, dk), generator=g) * 0.2).half().to(dev)
    pool_init = torch.zeros((n_pages, PAGE_SIZE // cr, dk), dtype=torch.half, device=dev)
    layer_ref = SimpleNamespace(raw_k=raw_init.clone(), pooled=pool_init.clone())
    layer_dut = SimpleNamespace(raw_k=raw_init.clone(), pooled=pool_init.clone())

    x = (torch.randn((bsz, seqlen, 256), generator=g) * 0.3).half().to(dev)
    bt = torch.arange(bsz * 2, dtype=torch.int32, device=dev).view(bsz, 2)
    seqlens_cpu = torch.tensor(pos_list, dtype=torch.int32)
    params_ref = {"cache_seqlens": seqlens_cpu.to(dev)}
    params_dut = {"cache_seqlens": seqlens_cpu.to(dev)}

    monkeypatch.setenv("EXL3_QSA_FUSED_PLANES", "0")
    q_ref = idxr_ref.update_planes(layer_ref, x.clone(), rope, bt, seqlens_cpu, params_ref).clone()

    monkeypatch.setenv("EXL3_QSA_FUSED_PLANES", "1")
    q_dut = idxr_dut.update_planes(layer_dut, x.clone(), rope, bt, seqlens_cpu, params_dut).clone()

    assert torch.equal(layer_ref.raw_k, layer_dut.raw_k), "raw_k mismatch"
    q_err = (q_ref.float() - q_dut.float()).abs().max().item()
    p_err = (layer_ref.pooled.float() - layer_dut.pooled.float()).abs().max().item()
    assert q_err < 2e-3, f"q_out mismatch: {q_err}"
    assert p_err < 2e-3, f"pooled mismatch: {p_err}"
