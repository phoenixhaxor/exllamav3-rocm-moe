"""GPU parity tests for expanded RDNA3 FP16 gr3, FUSED_MAX_R, INT8 gr_mix_i8, and prefill dequant helpers."""

from __future__ import annotations

import os
import sys

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from exllamav3.ext import exllamav3_ext as ext
from exllamav3.modules import hyperconnections as hc_mod
from exllamav3.modules.hyperconnections import GatedResidual


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float()
    bf = b.float()
    return float((af - bf).norm() / bf.norm().clamp(min=1e-8))


def _cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().flatten()
    bf = b.float().flatten()
    return float(F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item())


def _make_gr_pair(
    D: int,
    LR: int,
    use_combine: bool,
    use_int8: bool,
    dev: torch.device,
    seed: int = 42,
):
    H = 4
    g = torch.Generator(device="cpu").manual_seed(seed)
    norm_raw = (torch.randn((H * D,), generator=g, dtype=torch.float32) * 0.05).half().to(dev)
    down = (torch.randn((LR, H * D), generator=g, dtype=torch.float32) * 0.03).half().to(dev)
    up = (torch.randn((H * D, LR), generator=g, dtype=torch.float32) * 0.03).half().to(dev)
    inject = (
        (torch.randn((H, H * D), generator=g, dtype=torch.float32) * 0.03).half().to(dev)
        if use_combine
        else None
    )

    ref = GatedResidual(config=None, key="test.gr", hc_mult=H, hidden_size=D, rms_norm_eps=1e-6, use_combine=use_combine)
    ref.norm_w_raw = norm_raw.clone()
    ref._prepare(down.clone(), up.clone(), inject.clone() if inject is not None else None, keep_source_weights=True)

    prev = hc_mod._gr_int8_enable
    hc_mod._gr_int8_enable = use_int8
    try:
        dut = GatedResidual(config=None, key="test.gr", hc_mult=H, hidden_size=D, rms_norm_eps=1e-6, use_combine=use_combine)
        dut.norm_w_raw = norm_raw.clone()
        dut._prepare(down.clone(), up.clone(), inject.clone() if inject is not None else None, keep_source_weights=False)
    finally:
        hc_mod._gr_int8_enable = prev

    return ref, dut


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
@pytest.mark.parametrize("D,LR", [(2048, 256), (2560, 320)])
@pytest.mark.parametrize("use_combine", [True, False])
@pytest.mark.parametrize("R", [1, 2, 4, 8, 15, 16, 24, 32])
def test_gpu_gr3_fp16_parity(D: int, LR: int, use_combine: bool, R: int):
    dev = torch.device("cuda:0")
    ref, dut = _make_gr_pair(D, LR, use_combine=use_combine, use_int8=False, dev=dev, seed=101 + D + R)
    if R > dut.fused_max_r:
        pytest.skip(f"R={R} exceeds fused_max_r={dut.fused_max_r} for LR={LR}")

    g = torch.Generator(device="cpu").manual_seed(777 + R)
    streams = (torch.randn((1, R, 4, D), generator=g, dtype=torch.float32) * 0.7).to(dev)

    with torch.no_grad():
        post_ref, mix_ref = ref._mix_ref(streams)
        post_dut, mix_dut = dut._mix(streams, cached=False)

    assert dut.use_int8 is False
    assert _rel_l2(mix_dut, mix_ref.view(R, D)) < 2e-3
    assert _cos_sim(mix_dut, mix_ref.view(R, D)) > 0.99999
    if use_combine:
        assert post_dut is not None and post_ref is not None
        assert (post_dut - post_ref.view(R, 4)).abs().max().item() < 5e-3
        assert _cos_sim(post_dut, post_ref.view(R, 4)) > 0.99999
    else:
        assert post_dut is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
@pytest.mark.parametrize("D,LR,R_list", [
    (2048, 256, [1, 2, 4, 8, 15, 16, 24, 32, 64]),
    (2056, 128, [1, 4, 16]),  # generic fallback INT8 path (D % 256 != 0, D % 8 == 0)
])
@pytest.mark.parametrize("use_combine", [True, False])
def test_gpu_gr_mix_i8_parity_and_vram_freed(D: int, LR: int, R_list: list[int], use_combine: bool):
    dev = torch.device("cuda:0")
    ref, dut = _make_gr_pair(D, LR, use_combine=use_combine, use_int8=True, dev=dev, seed=202 + D)

    assert dut.use_int8 is True
    assert dut.fn_h is None and dut.upx_h is None and dut.proj_h is None
    assert dut.fn_i8 is not None and dut.upx_i8 is not None
    assert dut.fn_i8.dtype == torch.int8 and dut.upx_i8.dtype == torch.int8

    for R in R_list:
        g = torch.Generator(device="cpu").manual_seed(900 + D + R)
        streams = (torch.randn((1, R, 4, D), generator=g, dtype=torch.float32) * 0.7).to(dev)
        with torch.no_grad():
            post_ref, mix_ref = ref._mix_ref(streams)
            post_dut, mix_dut = dut._mix(streams, cached=False)

        assert _rel_l2(mix_dut, mix_ref.view(R, D)) < 0.01, f"R={R} mixed rfn too high"
        assert _cos_sim(mix_dut, mix_ref.view(R, D)) > 0.9999, f"R={R} mixed cos too low"
        if use_combine:
            assert post_dut is not None and post_ref is not None
            assert _rel_l2(post_dut, post_ref.view(R, 4)) < 0.01, f"R={R} post rfn too high"
            assert _cos_sim(post_dut, post_ref.view(R, 4)) > 0.9999, f"R={R} post cos too low"
        else:
            assert post_dut is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
def test_gpu_gr_dequant_helpers():
    dev = torch.device("cuda:0")
    H, D, LR = 4, 2048, 256
    M = LR + H
    _, dut = _make_gr_pair(D, LR, use_combine=True, use_int8=True, dev=dev, seed=555)

    fn_out = torch.empty((M, H * D), dtype=torch.half, device=dev)
    ext.gr_dequant_fn(dut.fn_i8, dut.fn_scale, fn_out)
    fn_ref = (dut.fn_i8.view(M, H, D).float() * dut.fn_scale.unsqueeze(-1)).view(M, H * D).half()
    assert (fn_out - fn_ref).abs().max().item() <= 1e-3

    up_out = torch.empty((H * D, LR), dtype=torch.half, device=dev)
    ext.gr_dequant_up(dut.upx_i8, dut.up_scale, up_out)
    up_i8_unpacked = dut.upx_i8.permute(0, 1, 3, 2).reshape(H, D, LR).float()
    up_ref = (up_i8_unpacked * dut.up_scale.unsqueeze(-1)).reshape(H * D, LR).half()
    assert (up_out - up_ref).abs().max().item() <= 1e-3
