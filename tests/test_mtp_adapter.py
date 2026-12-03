from __future__ import annotations

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from exllamav3.modules.mtp_adapter import MTPAdapterConfig, MTPOutputAdapter


def test_opt_in_disabled_by_default(monkeypatch):
    monkeypatch.delenv("EXL3_MTP_ADAPTER", raising = False)
    assert MTPAdapterConfig.from_env() is None
    assert MTPOutputAdapter.from_env() is None


def test_zero_init_bit_exact_identity():
    torch.manual_seed(11)
    cfg = MTPAdapterConfig(ckpt_path = "synthetic", hidden_size = 64, hc_mult = 4, rank = 16, max_steps = 4)
    for dt in (torch.float16, torch.float32):
        ad = MTPOutputAdapter(cfg, weight_dtype = dt, trainable = False)
        stack = torch.randn(2, 1, 4, 64, dtype = dt)
        collapsed = torch.randn(2, 1, 64, dtype = dt)
        for s_idx in range(4):
            out = ad(stack, collapsed, step_idx = s_idx)
            assert torch.equal(out, collapsed)


def test_safetensors_roundtrip_step_and_row_mask(tmp_path, monkeypatch):
    torch.manual_seed(29)
    cfg = MTPAdapterConfig(ckpt_path = "synthetic", hidden_size = 64, hc_mult = 4, rank = 16, max_steps = 3)
    ad = MTPOutputAdapter(cfg, weight_dtype = torch.float32, trainable = True)
    with torch.no_grad():
        ad.w_down.normal_(0.0, 0.05)
        ad.step_gate[0].fill_(1.0)
        ad.step_gate[1].fill_(2.5)
        ad.step_gate[2].fill_(0.0)

    ckpt_path = tmp_path / "mtp_adapter_t2.safetensors"
    ad.save_safetensors(ckpt_path, {"tag": "unit"})
    assert ckpt_path.is_file() and ckpt_path.with_suffix(".json").is_file()

    monkeypatch.setenv("EXL3_MTP_ADAPTER", str(ckpt_path))
    monkeypatch.delenv("EXL3_MTP_ADAPTER_SCALE", raising = False)
    monkeypatch.setenv("EXL3_MTP_ADAPTER_T2_ONLY", "1")
    reloaded = MTPOutputAdapter.from_env()
    assert reloaded is not None
    assert reloaded.cfg.hidden_size == 64 and reloaded.cfg.hc_mult == 4
    assert reloaded.cfg.rank == 16 and reloaded.cfg.max_steps == 3
    assert reloaded.cfg.t2_only is True

    stack = torch.randn(2, 1, 4, 64, dtype = torch.float16)
    collapsed = torch.randn(2, 1, 64, dtype = torch.float16)

    out0 = reloaded(stack, collapsed, step_idx = 0)
    out1 = reloaded(stack, collapsed, step_idx = 1)
    out2 = reloaded(stack, collapsed, step_idx = 2)
    assert not torch.equal(out0, collapsed)
    assert not torch.equal(out0, out1)
    assert torch.equal(out2, collapsed)

    # Row-level masking: row 0 = T=1 (0.0 -> identity), row 1 = T=2 (1.0 -> modified)
    rs = torch.tensor([0.0, 1.0], dtype = torch.float32)
    out_masked = reloaded(stack, collapsed, step_idx = 0, row_scale = rs)
    assert torch.equal(out_masked[0], collapsed[0])
    assert torch.equal(out_masked[1], out0[1])

    # Runtime scale=0.0 disables adapter cleanly
    monkeypatch.setenv("EXL3_MTP_ADAPTER_SCALE", "0.0")
    reloaded_zero = MTPOutputAdapter.from_env()
    assert reloaded_zero is not None
    assert torch.equal(reloaded_zero(stack, collapsed, step_idx = 0), collapsed)
