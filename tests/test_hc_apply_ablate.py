"""GPU parity tests for fused hc_apply_ablate and multi-row routing_gemv_multi_kernel."""

from __future__ import annotations

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from exllamav3.ext import exllamav3_ext as ext
from exllamav3.modules.hyperconnections import GatedResidual
from exllamav3.modules.transformer import apply_ablation


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
@pytest.mark.parametrize("R", [1, 4, 15, 64])
@pytest.mark.parametrize("D", [2048, 4096])
@pytest.mark.parametrize("y_dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize("has_s", [True, False])
def test_gpu_hc_apply_ablate_parity(R: int, D: int, y_dtype: torch.dtype, has_s: bool):
    dev = torch.device("cuda:0")
    H = 4
    g = torch.Generator(device="cpu").manual_seed(100 + R + D + (1 if has_s else 0))

    x_init = torch.randn((R, H, D), generator=g, dtype=torch.float32).to(dev)
    y = torch.randn((R, D), generator=g, dtype=torch.float32).to(dtype=y_dtype, device=dev)
    post = (torch.rand((R, H), generator=g, dtype=torch.float32) * 2.0).to(dev)
    a = (torch.randn((D,), generator=g, dtype=torch.float32) * 0.05).to(dev)
    a = a / a.norm().clamp(min=1e-6)
    b = (torch.randn((D,), generator=g, dtype=torch.float32) * 0.05).to(dev)
    s = (torch.ones((D,), dtype=torch.float32) + torch.randn((D,), generator=g, dtype=torch.float32) * 0.05).to(dev) if has_s else None

    # Reference: separate fp32 ablation + hc_apply
    x_ref = x_init.clone()
    y_ref = y.float().clone()
    ext.ablate(y_ref, a, b, s)
    ext.hc_apply(x_ref, y_ref, post, None)

    # Fused: hc_apply_ablate (does not mutate y)
    x_fused = x_init.clone()
    y_in = y.clone()
    ext.hc_apply(x_fused, y_in, post, None, a, b, s)

    assert torch.equal(y_in, y), "fused hc_apply should not mutate y"
    tol = 2e-5 if y_dtype == torch.float32 else 2e-3
    assert (x_fused - x_ref).abs().max().item() < tol


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
def test_gpu_gated_residual_apply_fused_vs_unfused():
    dev = torch.device("cuda:0")
    H, D, R = 4, 2048, 3
    g = torch.Generator(device="cpu").manual_seed(42)

    gr = GatedResidual(config=None, key="test.gr", hc_mult=H, hidden_size=D, rms_norm_eps=1e-6, use_combine=True)
    x_init = torch.randn((1, R, H, D), generator=g, dtype=torch.float32).to(dev)
    y = torch.randn((1, R, D), generator=g, dtype=torch.float32).to(dev)
    post = (torch.rand((1, R, H), generator=g, dtype=torch.float32) * 2.0).to(dev)
    a = (torch.randn((D,), generator=g, dtype=torch.float32) * 0.05).to(dev)
    b = (torch.randn((D,), generator=g, dtype=torch.float32) * 0.05).to(dev)
    s = (torch.ones((D,), dtype=torch.float32) + 0.05 * torch.randn((D,), generator=g)).to(dev)
    abl = (a, b, s)

    x_ref = x_init.clone()
    y_ref = apply_ablation(y.clone(), abl)
    gr.apply_(x_ref, y_ref, post, None, {})

    x_fused = x_init.clone()
    gr.apply_(x_fused, y.clone(), post, None, {}, abl=abl)

    assert (x_fused - x_ref).abs().max().item() < 1e-5


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
@pytest.mark.parametrize("R", [1, 2, 3, 4, 5, 8, 12, 15, 16])
def test_gpu_routing_gemv_multi_parity(R: int):
    dev = torch.device("cuda:0")
    K, E, topk = 2048, 256, 8
    g = torch.Generator(device="cpu").manual_seed(300 + R)
    gate = (torch.randn((K, E), generator=g, dtype=torch.float32) * (1.0 / (K ** 0.5))).half().to(dev)
    gate_t = gate.T.contiguous()
    x = (torch.randn((R, K), generator=g, dtype=torch.float32) * 0.5).half().to(dev)

    scores = torch.empty((R, E), dtype=torch.half, device=dev)
    sel = torch.empty((R, topk), dtype=torch.long, device=dev)
    w = torch.empty((R, topk), dtype=torch.half, device=dev)

    # Pass gate_i8=None, gate_sb=None so routing_gemv dispatches to routing_gemv_multi_kernel (2<=R<=16)
    ext.routing_std(x, gate, scores, sel, w, None, gate_t, None, None, None)

    ref = x.float() @ gate.float()
    assert (scores.float() - ref).abs().max().item() < 2e-2
    ref_top = torch.topk(ref, topk, dim=-1).indices
    tv = torch.topk(ref, topk + 1, dim=-1).values
    clear = (tv[:, topk - 1] - tv[:, topk]) > 1e-2
    agree = (torch.sort(sel, dim=1).values == torch.sort(ref_top, dim=1).values).all(dim=1)
    assert agree[clear].all().item()
