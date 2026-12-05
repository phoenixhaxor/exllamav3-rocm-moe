from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from exllamav3.model.model_ls import Model_LSMixin
from exllamav3.modules.block_sparse_mlp_routing import RoutingCFG, routing_std_with_lora
from exllamav3.modules.linear import Linear
from exllamav3.modules.loop_adapter import (
    HCCrossPassMixer,
    HCWorkspaceEntry,
    LoopAdapter,
    LoopAdapterConfig,
    apply_loop_cd_hidden,
    fold_lora_pair,
)


def _ref_rms_per_stream(x: torch.Tensor, hc_count: int, eps: float = 1e-6) -> torch.Tensor:
    d = x.shape[-1] // hc_count
    g = x.reshape(*x.shape[:-1], hc_count, d)
    rms = torch.sqrt(torch.mean(g * g, dim = -1, keepdim = True) + eps)
    return rms.expand_as(g).reshape(x.shape)


def _ref_grouped_norm(x: torch.Tensor, w: torch.Tensor, hc_count: int, eps: float = 1e-6) -> torch.Tensor:
    d = x.shape[-1] // hc_count
    g = x.reshape(*x.shape[:-1], hc_count, d)
    normed = g * torch.rsqrt(torch.mean(g * g, dim = -1, keepdim = True) + eps)
    return normed.reshape(x.shape) * w


def _build_synthetic_ckpt(
    *,
    hidden: int = 32,
    hc_count: int = 4,
    rank: int = 8,
    lora_rank: int = 4,
    core_len: int = 2,
    coda_len: int = 1,
    n_slots: int = 7,
    seed: int = 42,
) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    hc_h = hidden * hc_count
    t: dict[str, torch.Tensor] = {
        "workspace_entry.norm_s.weight": 1.0 + 0.1 * torch.randn(hc_h, generator = g),
        "workspace_entry.norm_a.weight": 1.0 + 0.1 * torch.randn(hc_h, generator = g),
        "workspace_entry.entry_a": 0.05 * torch.randn(rank, hc_h * 2, generator = g),
        "workspace_entry.entry_b": 0.05 * torch.randn(hc_h, rank, generator = g),
        "workspace_entry.g_state_base": 0.1 * torch.randn(hc_h, generator = g),
        "workspace_entry.g_mix_base": 0.1 * torch.randn(hc_h, generator = g),
        "workspace_entry.g_state_pass": 0.05 * torch.randn(n_slots, hc_h, generator = g),
        "workspace_entry.g_state_rem": 0.05 * torch.randn(n_slots, hc_h, generator = g),
        "workspace_entry.g_mix_pass": 0.05 * torch.randn(n_slots, hc_h, generator = g),
        "workspace_entry.g_mix_rem": 0.05 * torch.randn(n_slots, hc_h, generator = g),
    }

    submod_dims = (
        ("linear_attn.in_proj_qkv", hidden, hidden * 2),
        ("linear_attn.in_proj_z", hidden, hidden * 2),
        ("linear_attn.out_proj", hidden, hidden),
        ("self_attn.q_proj", hidden, hidden * 2),
        ("self_attn.k_proj", hidden, hidden),
        ("self_attn.v_proj", hidden, hidden),
        ("self_attn.o_proj", hidden, hidden),
        ("mlp.gate", hidden, 16),
        ("mlp.shared_expert.gate_proj", hidden, hidden),
        ("mlp.shared_expert.up_proj", hidden, hidden),
        ("mlp.shared_expert.down_proj", hidden, hidden),
    )

    for s in range(core_len):
        pfx = f"core_steps.{s}.mixer."
        t[f"{pfx}norm.weight"] = 1.0 + 0.1 * torch.randn(hc_h, generator = g)
        t[f"{pfx}mix_a"] = 0.05 * torch.randn(rank, hc_h, generator = g)
        t[f"{pfx}mix_b"] = 0.05 * torch.randn(hc_h, rank, generator = g)
        t[f"{pfx}gamma"] = 0.1 * torch.randn(hc_h, generator = g)
        t[f"{pfx}delta_kappa"] = 0.1 * torch.randn(hc_h, generator = g)
        t[f"{pfx}gamma_pass"] = 0.05 * torch.randn(n_slots, hc_h, generator = g)
        t[f"{pfx}gamma_rem"] = 0.05 * torch.randn(n_slots, hc_h, generator = g)
        t[f"{pfx}dkappa_pass"] = 0.05 * torch.randn(n_slots, hc_h, generator = g)
        t[f"{pfx}dkappa_rem"] = 0.05 * torch.randn(n_slots, hc_h, generator = g)

        for name, d_in, d_out in submod_dims:
            lp = f"core_steps.{s}.layer.{name}"
            t[f"{lp}.lora_a"] = 0.1 * torch.randn(lora_rank, d_in, generator = g)
            t[f"{lp}.lora_b"] = 0.1 * torch.randn(d_out, lora_rank, generator = g)
            t[f"{lp}.pass_delta"] = 0.05 * torch.randn(n_slots, lora_rank, generator = g)
            t[f"{lp}.rem_delta"] = 0.05 * torch.randn(n_slots, lora_rank, generator = g)

    for j in range(coda_len):
        for name, d_in, d_out in submod_dims:
            lp = f"coda.{j}.{name}"
            t[f"{lp}.lora_a"] = 0.1 * torch.randn(lora_rank, d_in, generator = g)
            t[f"{lp}.lora_b"] = 0.1 * torch.randn(d_out, lora_rank, generator = g)
    return t


def test_opt_in_env_flags_disabled(monkeypatch):
    monkeypatch.delenv("EXL3_LOOP_ADAPTER", raising = False)
    assert LoopAdapterConfig.from_env() is None

    monkeypatch.setenv("EXL3_LOOP_ADAPTER", "/nonexistent/ckpt.safetensors")
    monkeypatch.setenv("EXL3_LOOP_PASSES", "1")
    assert LoopAdapterConfig.from_env() is None


def test_workspace_entry_and_mixer_bit_exact():
    hidden, hc, rank, T = 32, 4, 8, 3
    tensors = _build_synthetic_ckpt(hidden = hidden, hc_count = hc, rank = rank, core_len = 2)

    for p in range(1, T):
        p_idx, rem_idx = p - 1, T - 1 - p
        we = HCWorkspaceEntry(hidden, hc, rank, eps = 1e-6)
        we.load_from_ckpt(tensors, p_idx = p_idx, rem_idx = rem_idx, per_pass = True)

        mx = HCCrossPassMixer(hidden, hc, rank, eps = 1e-6)
        mx.load_from_ckpt(tensors, step_idx = 1, p_idx = p_idx, rem_idx = rem_idx, per_pass = True)

        anchor = torch.randn(2, 5, hc, hidden, dtype = torch.float32)
        s_prev = torch.randn(2, 5, hc, hidden, dtype = torch.float32)
        out_we = we(anchor, s_prev)

        # Inline reference from vllm_looped_qwen38/layers.py
        af = anchor.reshape(2, 5, hc * hidden)
        sf = s_prev.reshape(2, 5, hc * hidden)
        ns = _ref_grouped_norm(sf, tensors["workspace_entry.norm_s.weight"], hc)
        na = _ref_grouped_norm(af, tensors["workspace_entry.norm_a.weight"], hc)
        s_hat = ns * _ref_rms_per_stream(af, hc)
        delta_we = (torch.cat([ns, na], dim = -1) @ tensors["workspace_entry.entry_a"].T) @ tensors["workspace_entry.entry_b"].T
        gs = torch.tanh(
            tensors["workspace_entry.g_state_base"]
            + tensors["workspace_entry.g_state_pass"][p_idx]
            + tensors["workspace_entry.g_state_rem"][rem_idx]
        )
        gm = (
            tensors["workspace_entry.g_mix_base"]
            + tensors["workspace_entry.g_mix_pass"][p_idx]
            + tensors["workspace_entry.g_mix_rem"][rem_idx]
        )
        ref_we = (af + gs * (s_hat - af) + gm * delta_we).reshape_as(anchor)
        torch.testing.assert_close(out_we, ref_we, atol = 1e-5, rtol = 1e-5)

        out_mx = mx(out_we, s_prev)
        pfx = "core_steps.1.mixer."
        u = _ref_grouped_norm(sf, tensors[f"{pfx}norm.weight"], hc)
        delta_mx = (u @ tensors[f"{pfx}mix_a"].T) @ tensors[f"{pfx}mix_b"].T
        g_eff = tensors[f"{pfx}gamma"] + tensors[f"{pfx}gamma_pass"][p_idx] + tensors[f"{pfx}gamma_rem"][rem_idx]
        dk_eff = tensors[f"{pfx}delta_kappa"] + tensors[f"{pfx}dkappa_pass"][p_idx] + tensors[f"{pfx}dkappa_rem"][rem_idx]
        xf = out_we.reshape(2, 5, hc * hidden)
        ref_mx = (xf + dk_eff * xf + g_eff * delta_mx).reshape_as(out_we)
        torch.testing.assert_close(out_mx, ref_mx, atol = 1e-5, rtol = 1e-5)


def test_fold_lora_and_loop_cd():
    tensors = _build_synthetic_ckpt(hidden = 32, hc_count = 4, rank = 8, lora_rank = 4)
    a_t, b_eff_t = fold_lora_pair(
        tensors,
        "core_steps.0.layer.linear_attn.out_proj",
        lora_alpha = 8.0,
        p_idx = 0,
        rem_idx = 0,
        per_pass = True,
        dtype = torch.float32,
    )
    x = torch.randn(3, 32)
    got = (x @ a_t) @ b_eff_t

    a = tensors["core_steps.0.layer.linear_attn.out_proj.lora_a"]
    b = tensors["core_steps.0.layer.linear_attn.out_proj.lora_b"]
    p_d = tensors["core_steps.0.layer.linear_attn.out_proj.pass_delta"][0]
    r_d = tensors["core_steps.0.layer.linear_attn.out_proj.rem_delta"][0]
    scale = 8.0 / 4.0
    ref = ((x @ a.T) * (1.0 + p_d + r_d) * scale) @ b.T
    torch.testing.assert_close(got, ref, atol = 1e-5, rtol = 1e-5)

    # Outlier channel protection in LoopCD-Hidden
    m_cur = torch.randn(1, 3, 4, 32)
    m_ref = torch.randn(1, 3, 4, 32)
    m_cur_flat = m_cur.reshape(1, 3, 128)
    m_cur_flat[0, 1, 7] = 500.0  # guaranteed massive outlier > 8*rms
    out = apply_loop_cd_hidden(m_cur, m_ref, omega = 0.25, rms_match = True, outlier_rms_thresh = 8.0)
    assert out.reshape(1, 3, 128)[0, 1, 7].item() == 500.0
    assert torch.isfinite(out).all()


def test_routing_std_with_lora_and_split_perm():
    torch.manual_seed(0)
    H, E, K, R = 32, 64, 8, 4
    w_orig = torch.randn(H, E, dtype = torch.float16)
    a_t = torch.randn(H, R, dtype = torch.float32) * 0.1
    b_eff_t = torch.randn(R, E, dtype = torch.float32) * 0.1
    scale = (0.5 + torch.rand(E)).bfloat16()
    y = torch.randn(5, H, dtype = torch.float16)

    perm = torch.randperm(E)
    w_perm = w_orig[:, perm].contiguous()
    scale_perm = scale[perm].contiguous()

    def _mk_cfg(w, sc):
        return RoutingCFG(
            gate_tensor = w,
            gate_tensor_t = None,
            num_experts = E,
            num_experts_per_tok = K,
            router_logits_bsz1 = torch.empty((1, E), dtype = torch.half),
            routing_weights_bsz1 = torch.empty((1, K), dtype = torch.half),
            selected_experts_bsz1 = torch.empty((1, K), dtype = torch.long),
            e_score_correction_bias = None,
            e_score_bias_h = None,
            routed_scaling_factor = None,
            n_group = None,
            topk_group = None,
            per_expert_scale = sc,
        )

    sel_orig, w_out_orig = routing_std_with_lora(
        5, _mk_cfg(w_orig, scale), y, a_t, b_eff_t, fp32_eval = True, split_perm_t = None
    )
    sel_perm, w_out_perm = routing_std_with_lora(
        5, _mk_cfg(w_perm, scale_perm), y, a_t, b_eff_t, fp32_eval = True, split_perm_t = perm
    )

    # Mapped back through perm[sel_perm], indices and weights match original space identically
    mapped_back = perm[sel_perm]
    torch.testing.assert_close(mapped_back, sel_orig)
    torch.testing.assert_close(w_out_perm, w_out_orig, atol = 1e-3, rtol = 1e-3)


def test_synthetic_multipas_forward_ls_isolation():
    hidden, hc, core_s, core_e, coda_n, T = 16, 4, 1, 3, 1, 2
    tensors = _build_synthetic_ckpt(hidden = hidden, hc_count = hc, rank = 8, lora_rank = 4, core_len = 2, coda_len = 1)
    cfg = LoopAdapterConfig(
        ckpt_path = "synthetic",
        num_passes = T,
        core_start = core_s,
        core_end = core_e,
        coda_lora_layers = coda_n,
        lora_alpha = 8.0,
        fp32_lora_eval = True,
        entry_rank = 8,
        mixer_rank = 8,
    )
    adapter = LoopAdapter(cfg, hidden_size = hidden, hc_count = hc, tensors = tensors)
    adapter.to("cpu")

    trace = []

    class DummyBlock:
        def __init__(self, layer_idx: int):
            self.layer_idx = layer_idx
            self.device = torch.device("cpu")
            self.caps = {}

        def prepare_for_device(self, x, params):
            return x

        def forward(self, x, params):
            ll = params.get("loop_loras")
            trace.append((self.layer_idx, params["layer_instance"], ll is not None))
            # Perturb slightly per instance to prove isolated passes diverge as expected
            return x + (self.layer_idx + 1 + 0.01 * params["layer_instance"])

    class DummyModel(Model_LSMixin):
        def __init__(self):
            self.config = SimpleNamespace(moe_cpu_hosts = {})
            self.loop_adapter = adapter
            self.modules = [DummyBlock(i) for i in range(4)]
            self.fwd_modules = [
                (self.modules[0], 0, 0),
                (self.modules[1], 0, 1),
                (self.modules[2], 0, 2),
                (self.modules[1], 1, 1),
                (self.modules[2], 1, 2),
                (self.modules[3], 0, 3),
            ]
            self.last_kv_module_idx_instance = (3, 0)

        def get_layer_instances(self, layer_idx):
            return [(layer_idx, 0), (layer_idx, 1)] if core_s <= layer_idx < core_e else [(layer_idx, 0)]

    m = DummyModel()
    x0 = torch.randn(1, 3, hc, hidden, dtype = torch.float32)
    params = {}
    out = m.forward_ls(x0.clone(), params)

    assert "loop_loras" not in params
    assert trace == [
        (0, 0, False),  # prelude: no LoRA
        (1, 0, False),  # core pass 0: no LoRA
        (2, 0, False),  # core pass 0: no LoRA
        (1, 1, True),   # core pass 1: has LoRA
        (2, 1, True),   # core pass 1: has LoRA
        (3, 0, True),   # coda 0: has LoRA
    ]
    assert torch.isfinite(out).all()


def test_linear_loop_lora_and_prefill_cleanup():
    # Minimal mock Linear using inner nn.Module-like wrapper
    lin = Linear(config = None, key = "test.proj", in_features = 16, out_features = 16, pad_to = 1)
    lin.inner = SimpleNamespace(forward = lambda x, params, out_dtype=None: torch.zeros_like(x, dtype = torch.half))
    lin.loop_lora_key = "self_attn.o_proj"

    x = torch.randn(1, 3, 16, dtype = torch.half)
    a_t = torch.randn(16, 4, dtype = torch.half) * 0.1
    b_t = torch.randn(4, 16, dtype = torch.half) * 0.1

    out_stock = lin.forward(x, {})
    assert torch.count_nonzero(out_stock).item() == 0

    params = {"loop_loras": {"self_attn.o_proj": (a_t, b_t, True)}}
    out_loop = lin.forward(x, params)
    ref = ((x.float() @ a_t.float()) @ b_t.float()).half()
    torch.testing.assert_close(out_loop, ref, atol = 1e-3, rtol = 1e-3)

    # Verify prefill_ls breaks at last_kv_module_idx_instance cleanly and clears loop_loras
    class StopBlock:
        def __init__(self, lid):
            self.layer_idx = lid
            self.device = torch.device("cpu")
            self.caps = {}

        def prepare_for_device(self, t, p):
            return t

        def forward(self, t, p):
            return t + 1.0

    class DummyPrefill(Model_LSMixin):
        def __init__(self):
            self.config = SimpleNamespace(moe_cpu_hosts = {})
            self.loop_adapter = SimpleNamespace(
                cfg = SimpleNamespace(core_start = 1, core_end = 2, num_passes = 2, loop_cd_omega = 0.0, loop_cd_ref = "prev"),
                apply_workspace_entry = lambda p, a, s: s,
                apply_cross_pass_mixer = lambda p, i, t, m: t,
                get_layer_loras = lambda lid, inst: {"k": 1} if (lid == 1 and inst == 1) else None,
            )
            b0, b1, tail = StopBlock(0), StopBlock(1), StopBlock(None)
            self.fwd_modules = [(b0, 0, 0), (b1, 0, 1), (b1, 1, 1), (tail, 0, 2)]
            self.last_kv_module_idx_instance = (1, 1)

        def get_layer_instances(self, layer_idx):
            return [(layer_idx, 0)]

    dp = DummyPrefill()
    p_prefill = {}
    res = dp.prefill_ls(torch.zeros(1, 2, 4, 16), p_prefill)
    assert res is None
    assert "loop_loras" not in p_prefill and "prefill" not in p_prefill


def test_batched_prepared_mixers_and_packed_loras():
    hidden, hc, rank, T = 32, 4, 8, 3
    tensors = _build_synthetic_ckpt(hidden = hidden, hc_count = hc, rank = rank, core_len = 2, coda_len = 1)
    cfg = LoopAdapterConfig(
        ckpt_path = "synthetic",
        num_passes = T,
        core_start = 0,
        core_end = 2,
        coda_lora_layers = 1,
        lora_alpha = 8.0,
        fp32_lora_eval = True,
        entry_rank = rank,
        mixer_rank = rank,
    )
    adapter = LoopAdapter(cfg, hidden_size = hidden, hc_count = hc, tensors = tensors)
    adapter.to("cpu")

    anchor = torch.randn(2, 3, hc, hidden, dtype = torch.float32)
    m_prev = torch.randn(2, 3, hc, hidden, dtype = torch.float32)
    for p in range(1, T):
        out_fast, s_unit = adapter.apply_workspace_entry_with_unit(p, anchor, m_prev)
        out_ref = adapter.workspace_entries[p - 1](anchor, m_prev)
        torch.testing.assert_close(out_fast, out_ref, atol = 1e-5, rtol = 1e-5)

        h_all = adapter.prepare_pass_mixers(p, s_unit)
        x_cur = out_fast
        for s in range(2):
            y_fast = adapter.apply_cross_pass_mixer_prepared(p, s, x_cur, h_all)
            y_ref = adapter.cross_pass_mixers[p - 1][s](x_cur, m_prev)
            torch.testing.assert_close(y_fast, y_ref, atol = 1e-5, rtol = 1e-5)
            x_cur = y_fast

    # Verify packed LoRAs match individual Linear LoRA projections identically
    ll = adapter.get_layer_loras(0, 1)
    x = torch.randn(4, hidden, dtype = torch.float32)
    aq, bq, _ = ll["linear_attn.in_proj_qkv"]
    az, bz, _ = ll["linear_attn.in_proj_z"]
    a_cat, b_qkv, b_z, r_qkv, _ = ll["_gdn_qkvz_pack"]
    h = x @ a_cat
    torch.testing.assert_close(h[:, :r_qkv] @ b_qkv, (x @ aq) @ bq, atol = 1e-5, rtol = 1e-5)
    torch.testing.assert_close(h[:, r_qkv:] @ b_z, (x @ az) @ bz, atol = 1e-5, rtol = 1e-5)


def test_premerge_static_projections_parity():
    hidden, hc, rank, E, K = 32, 4, 8, 16, 4
    tensors = _build_synthetic_ckpt(hidden = hidden, hc_count = hc, rank = rank, core_len = 2, coda_len = 1)
    cfg = LoopAdapterConfig(
        ckpt_path = "synthetic",
        num_passes = 2,
        core_start = 0,
        core_end = 2,
        coda_lora_layers = 1,
        lora_alpha = 8.0,
        fp32_lora_eval = True,
        entry_rank = rank,
        mixer_rank = rank,
    )
    adapter = LoopAdapter(cfg, hidden_size = hidden, hc_count = hc, tensors = tensors)
    adapter.to("cpu")

    torch.manual_seed(7)
    perm = list(torch.randperm(E).tolist())
    perm_t = torch.tensor(perm, dtype = torch.long)
    w_gate_base = torch.randn(hidden, E, dtype = torch.float16)
    w_gate_perm = w_gate_base[:, perm_t].contiguous()
    scale = (0.5 + torch.rand(E)).bfloat16()[perm_t].contiguous()

    def _mk_mlp(lid):
        rcfg = RoutingCFG(
            gate_tensor = w_gate_perm.clone(),
            gate_tensor_t = None,
            num_experts = E,
            num_experts_per_tok = K,
            router_logits_bsz1 = torch.empty((1, E), dtype = torch.half),
            routing_weights_bsz1 = torch.empty((1, K), dtype = torch.half),
            selected_experts_bsz1 = torch.empty((1, K), dtype = torch.long),
            e_score_correction_bias = None,
            e_score_bias_h = None,
            routed_scaling_factor = None,
            n_group = None,
            topk_group = None,
            per_expert_scale = scale,
        )
        return SimpleNamespace(
            routing_cfg = rcfg,
            router_type = "std",
            cpu_split_first = 4,
            _split_perm = perm,
        )

    blks = [SimpleNamespace(layer_idx = i, attn = None, mlp = _mk_mlp(i)) for i in range(3)]
    adapter.attached_blocks = blks

    # Reference outputs BEFORE premerge
    y = torch.randn(3, hidden, dtype = torch.float16)
    a0, b0, fp0 = adapter.get_layer_loras(0, 1)["mlp.gate"]
    ref_core_sel, ref_core_w = routing_std_with_lora(
        3, blks[0].mlp.routing_cfg, y, a0, b0, fp32_eval = fp0, split_perm_t = perm_t
    )
    ac, bc, fpc = adapter.get_layer_loras(2, 0)["mlp.gate"]
    ref_coda_sel, ref_coda_w = routing_std_with_lora(
        3, blks[2].mlp.routing_cfg, y, ac, bc, fp32_eval = fpc, split_perm_t = perm_t
    )

    merged_r, merged_ba = adapter.premerge_static_projections()
    assert merged_r == 3 and merged_ba == 0
    assert "mlp.gate" not in adapter.get_layer_loras(0, 1)
    assert "mlp.gate" not in adapter.get_layer_loras(2, 0)

    # Compare merged weights against reference dense scores
    got_core = (y.float() @ blks[0].mlp._loop_routing_cfgs[1].gate_tensor.float())
    got_core_top, got_core_sel = torch.topk(got_core, K, dim = -1)
    torch.testing.assert_close(got_core_sel, ref_core_sel)
    got_coda = (y.float() @ blks[2].mlp.routing_cfg.gate_tensor.float())
    got_coda_top, got_coda_sel = torch.topk(got_coda, K, dim = -1)
    torch.testing.assert_close(got_coda_sel, ref_coda_sel)
    adapter.unload()


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "CUDA/ROCm required for Triton kernel parity")
def test_gpu_triton_workspace_and_mixer_parity():
    free_b, _ = torch.cuda.mem_get_info(0)
    if free_b < (256 << 20):
        pytest.skip("Insufficient free VRAM for GPU Triton test")

    hidden, hc, rank, T = 2560, 4, 32, 2
    tensors = _build_synthetic_ckpt(hidden = hidden, hc_count = hc, rank = rank, core_len = 2, coda_len = 1)
    cfg = LoopAdapterConfig(
        ckpt_path = "synthetic",
        num_passes = T,
        core_start = 0,
        core_end = 2,
        coda_lora_layers = 1,
        lora_alpha = 8.0,
        fp32_lora_eval = False,
        fp32_mixer = True,
        entry_rank = rank,
        mixer_rank = rank,
    )
    adapter = LoopAdapter(cfg, hidden_size = hidden, hc_count = hc, tensors = tensors)
    anchor_cpu = torch.randn(1, 5, hc, hidden, dtype = torch.float32)
    m_prev_cpu = torch.randn(1, 5, hc, hidden, dtype = torch.float32)

    # CPU reference via unoptimized direct formula
    out_ref, _ = adapter.apply_workspace_entry_with_unit(1, anchor_cpu, m_prev_cpu)
    mx0_ref = adapter.cross_pass_mixers[0][0](out_ref, m_prev_cpu)

    # GPU Triton path
    adapter.to("cuda:0")
    out_gpu, s_unit_gpu = adapter.apply_workspace_entry_with_unit(1, anchor_cpu.cuda(), m_prev_cpu.cuda())
    h_all_gpu = adapter.prepare_pass_mixers(1, s_unit_gpu)
    mx0_gpu = adapter.apply_cross_pass_mixer_prepared(1, 0, out_gpu, h_all_gpu)
    adapter.unload()


    torch.testing.assert_close(out_gpu.cpu(), out_ref, atol = 1e-4, rtol = 1e-4)
    torch.testing.assert_close(mx0_gpu.cpu(), mx0_ref, atol = 1e-4, rtol = 1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "CUDA/ROCm required for FP16 Triton mixer parity")
def test_gpu_fp16_mixer_parity_and_vram_dedup():
    free_b, _ = torch.cuda.mem_get_info(0)
    if free_b < (256 << 20):
        pytest.skip("Insufficient free VRAM for GPU FP16 Triton test")

    hidden, hc, rank, T = 2560, 4, 32, 2
    tensors = _build_synthetic_ckpt(hidden = hidden, hc_count = hc, rank = rank, core_len = 2, coda_len = 1)

    cfg_ref = LoopAdapterConfig(
        ckpt_path = "synthetic", num_passes = T, core_start = 0, core_end = 2,
        coda_lora_layers = 1, lora_alpha = 8.0, fp32_lora_eval = False, fp32_mixer = True,
        entry_rank = rank, mixer_rank = rank,
    )
    adapter_ref = LoopAdapter(cfg_ref, hidden_size = hidden, hc_count = hc, tensors = tensors)

    cfg_fp16 = LoopAdapterConfig(
        ckpt_path = "synthetic", num_passes = T, core_start = 0, core_end = 2,
        coda_lora_layers = 1, lora_alpha = 8.0, fp32_lora_eval = False, fp32_mixer = False,
        entry_rank = rank, mixer_rank = rank,
    )
    adapter_fp16 = LoopAdapter(cfg_fp16, hidden_size = hidden, hc_count = hc, tensors = tensors)

    # Deduplication checks: mix_a_eff_t dropped from modules, _mix_a_view aliases mix_a_all, and a_cat aliases packed A
    for pass_mixers, ma_all in zip(adapter_fp16.cross_pass_mixers, adapter_fp16.mix_a_all):
        for mx in pass_mixers:
            assert mx.mix_a_eff_t is None
            assert mx._mix_a_view is not None
            assert mx._mix_a_view.untyped_storage().data_ptr() == ma_all.untyped_storage().data_ptr()
    ll0 = adapter_fp16.get_layer_loras(0, 1)
    assert ll0["linear_attn.in_proj_qkv"][0].untyped_storage().data_ptr() == ll0["_gdn_qkvz_pack"][0].untyped_storage().data_ptr()

    # Exact deduplicated bytes strictly smaller than FP32 adapter
    assert adapter_fp16.vram_bytes() < adapter_ref.vram_bytes()

    anchor_f16 = torch.randn(1, 5, hc, hidden, dtype = torch.float16)
    m_prev_f16 = torch.randn(1, 5, hc, hidden, dtype = torch.float16)
    out_ref, s_unit_ref = adapter_ref.apply_workspace_entry_with_unit(1, anchor_f16.float(), m_prev_f16.float())
    h_all_ref = adapter_ref.prepare_pass_mixers(1, s_unit_ref)
    mx0_ref = adapter_ref.apply_cross_pass_mixer_prepared(1, 0, out_ref, h_all_ref)

    adapter_fp16.to("cuda:0")
    out_gpu, s_unit_gpu = adapter_fp16.apply_workspace_entry_with_unit(1, anchor_f16.cuda(), m_prev_f16.cuda())
    h_all_gpu = adapter_fp16.prepare_pass_mixers(1, s_unit_gpu)
    mx0_gpu = adapter_fp16.apply_cross_pass_mixer_prepared(1, 0, out_gpu, h_all_gpu)
    adapter_fp16.unload()

    assert out_gpu.dtype == torch.float16 and mx0_gpu.dtype == torch.float16
    torch.testing.assert_close(out_gpu.cpu().float(), out_ref, atol = 2e-3, rtol = 2e-3)
    torch.testing.assert_close(mx0_gpu.cpu().float(), mx0_ref, atol = 2e-3, rtol = 2e-3)


@pytest.mark.skipif(
    not os.environ.get("EXL3_TEST_LOOP_CKPT"),
    reason = "Set EXL3_TEST_LOOP_CKPT to verify against real ckpt_final.safetensors",
)
def test_real_checkpoint_loading_and_math(monkeypatch):
    ckpt = os.environ["EXL3_TEST_LOOP_CKPT"]
    monkeypatch.setenv("EXL3_LOOP_ADAPTER", ckpt)
    monkeypatch.setenv("EXL3_LOOP_PASSES", "2")
    monkeypatch.delenv("EXL3_LOOP_FP32_MIXER", raising = False)
    cfg = SimpleNamespace(num_hidden_layers = 48, ple_layer_ids = [1], hidden_size = 2560, hc_mult = 4, rms_norm_eps = 1e-6)
    adapter = LoopAdapter.from_env(cfg)
    assert adapter is not None
    assert adapter.cfg.core_start == 16 and adapter.cfg.core_end == 32
    assert (16, 1) in adapter.layer_loras and (31, 1) in adapter.layer_loras
    assert (32, 0) in adapter.layer_loras and (39, 0) in adapter.layer_loras
    assert (16, 0) not in adapter.layer_loras
    assert adapter.vram_bytes() < (150 << 20)

    # Qwen3.8-Flash-Next QSA vs GDN submodule geometry check
    l16 = adapter.layer_loras[(16, 1)]  # GDN
    assert l16["linear_attn.in_proj_qkv"][0].shape == (2560, 16)
    assert l16["linear_attn.in_proj_qkv"][1].shape == (16, 10240)
    assert l16["mlp.gate"][1].shape == (16, 512)
    l19 = adapter.layer_loras[(19, 1)]  # QSA
    assert l19["self_attn.q_proj"][1].shape == (16, 12288)
    assert l19["self_attn.k_proj"][1].shape == (16, 512)

    dev = "cpu"
    if torch.cuda.is_available():
        free_b, _ = torch.cuda.mem_get_info(0)
        if free_b > (512 << 20):
            dev = "cuda:0"
    adapter.to(dev)
    anchor = torch.randn(1, 2, 4, 2560, dtype = torch.float16, device = dev)
    m_prev = torch.randn(1, 2, 4, 2560, dtype = torch.float16, device = dev)
    h, s_unit = adapter.apply_workspace_entry_with_unit(1, anchor, m_prev)
    h_all = adapter.prepare_pass_mixers(1, s_unit)
    for i in range(16):
        h = adapter.apply_cross_pass_mixer_prepared(1, i, h, h_all)
    assert h.shape == anchor.shape and h.dtype == torch.float16 and torch.isfinite(h).all()

    if dev != "cpu":
        # Verify FP16 GPU path matches FP32 mixer reference on FP16 residual stream across all 17 steps
        monkeypatch.setenv("EXL3_LOOP_FP32_MIXER", "1")
        adapter_ref = LoopAdapter.from_env(cfg)
        h_ref, s_ref = adapter_ref.apply_workspace_entry_with_unit(1, anchor.cpu().float(), m_prev.cpu().float())
        h_ref = h_ref.half().float()
        ha_ref = adapter_ref.prepare_pass_mixers(1, s_ref)
        for i in range(16):
            h_ref = adapter_ref.apply_cross_pass_mixer_prepared(1, i, h_ref, ha_ref).half().float()
        torch.testing.assert_close(h.cpu().float(), h_ref, atol = 2e-3, rtol = 2e-3)

    adapter.unload()


def test_loop_cd_hidden_triton_and_trust_region():
    torch.manual_seed(123)
    # Row 0: tiny delta (0.002), Row 1: normal delta (~0.15), Row 2: large delta (~1.5)
    base = torch.randn(3, 5, 4, 64, dtype = torch.float32)
    m_ref = base.clone()
    m_cur = base.clone()
    m_cur[0] = m_ref[0] + 0.002 * torch.randn_like(m_ref[0])
    m_cur[1] = m_ref[1] + 0.15 * torch.randn_like(m_ref[1])
    m_cur[2] = m_ref[2] + 1.50 * torch.randn_like(m_ref[2])

    # Put an outlier channel that should remain untouched by outlier_rms_thresh
    m_cur[1, 0, 0, 0] = 100.0
    m_ref[1, 0, 0, 0] = 0.0

    # Trust-region: delta_min=0.05 attenuates row 0, delta_max=0.40 caps row 2
    out_raw = apply_loop_cd_hidden(m_cur, m_ref, 0.2, rms_match = True, outlier_rms_thresh = 8.0)
    out_tr = apply_loop_cd_hidden(
        m_cur, m_ref, 0.2, rms_match = True, outlier_rms_thresh = 8.0,
        delta_min = 0.05, delta_max = 0.40,
    )
    assert out_tr[1, 0, 0, 0] == 100.0
    # Tiny-delta row 0 moves much closer to m_cur under trust region; large-delta row 2 is clamped
    assert (out_tr[0] - m_cur[0]).abs().max() < (out_raw[0] - m_cur[0]).abs().max() * 0.15
    assert (out_tr[2] - m_cur[2]).abs().max() < (out_raw[2] - m_cur[2]).abs().max() * 0.55

    # Per-row omega scale: row 0 == 0.0 (identity), row 1 == 1.0 (matches unscaled)
    rs = torch.tensor([0.0, 1.0, 0.0], dtype = torch.float32)
    out_rs = apply_loop_cd_hidden(
        m_cur, m_ref, 0.2, rms_match = True, outlier_rms_thresh = 8.0,
        delta_min = 0.05, delta_max = 0.40, row_omega_scale = rs,
    )
    torch.testing.assert_close(out_rs[0], m_cur[0], atol = 1e-5, rtol = 1e-5)
    torch.testing.assert_close(out_rs[2], m_cur[2], atol = 1e-5, rtol = 1e-5)
    torch.testing.assert_close(out_rs[1], out_tr[1], atol = 1e-5, rtol = 1e-5)

    if torch.cuda.is_available():
        free_b, _ = torch.cuda.mem_get_info(0)
        if free_b >= (128 << 20):
            from exllamav3.modules.loop_adapter import _triton_loop_cd_hidden
            for dt, atol in ((torch.float32, 2e-5), (torch.float16, 2e-3)):
                mc = m_cur[:2, :, :, :].to(device = "cuda:0", dtype = dt)
                mr = m_ref[:2, :, :, :].to(device = "cuda:0", dtype = dt)
                # Also shape (2, 17, 4, 64) for wider coverage
                g_mc = torch.cat([mc] * 4, dim = 1)[:, :17].contiguous()
                g_mr = torch.cat([mr] * 4, dim = 1)[:, :17].contiguous()
                ref_cpu = apply_loop_cd_hidden(
                    g_mc.cpu(), g_mr.cpu(), 0.2, rms_match = True, outlier_rms_thresh = 8.0,
                    delta_min = 0.05, delta_max = 0.40,
                    row_omega_scale = torch.tensor([0.0, 1.0], dtype = torch.float32),
                )
                tri_gpu = _triton_loop_cd_hidden(
                    g_mc, g_mr, 0.2, rms_match = True, outlier_rms_thresh = 8.0,
                    delta_min = 0.05, delta_max = 0.40,
                    row_omega_scale = torch.tensor([0.0, 1.0], device = "cuda:0", dtype = torch.float32),
                )
                assert tri_gpu is not None
                torch.testing.assert_close(tri_gpu.cpu().float(), ref_cpu.float(), atol = atol, rtol = atol)


def test_adaptive_t1_forward_and_skip_coda():
    hidden, hc, rank = 32, 4, 8
    tensors = _build_synthetic_ckpt(hidden = hidden, hc_count = hc, rank = rank, core_len = 2, coda_len = 1)

    class _DummyMod:
        caps = {}
        device = torch.device("cpu")
        def __init__(self, layer_idx: int):
            self.layer_idx = layer_idx
            self.calls: list[tuple[int, bool, bool]] = []
        def prepare_for_device(self, x, params):
            return x
        def forward(self, x, params):
            self.calls.append((
                params["layer_instance"],
                params.get("loop_loras") is not None,
                bool(params.get("loop_skip_coda")),
            ))
            return x + 0.01

    class _DummyLS(Model_LSMixin):
        def get_layer_instances(self, layer_idx):
            return [(layer_idx, 0)]

    for skip_coda in (False, True):
        cfg = LoopAdapterConfig(
            ckpt_path = "synthetic", num_passes = 2, core_start = 0, core_end = 2,
            coda_lora_layers = 1, lora_alpha = 8.0, fp32_lora_eval = False, fp32_mixer = True,
            entry_rank = rank, mixer_rank = rank, loop_cd_omega = 0.25, t1_skip_coda = skip_coda,
        )
        adapter = LoopAdapter(cfg, hidden_size = hidden, hc_count = hc, tensors = tensors)
        m0, m1, m2 = _DummyMod(0), _DummyMod(1), _DummyMod(2)
        m = _DummyLS()
        m.config = SimpleNamespace(moe_cpu_hosts = {})
        m.loop_adapter = adapter
        m.fwd_modules = [(m0, 0, 0), (m1, 0, 1), (m0, 1, 0), (m1, 1, 1), (m2, 0, 2)]
        m.fwd_modules_t1 = [e for e in m.fwd_modules if e[1] == 0]

        x = torch.randn(1, 3, hc, hidden)
        out_t1 = m.forward_ls(x.clone(), {"loop_passes": 1})
        # T=1 runs each block strictly once (instance 0), never calls CD, and skips coda LoRA when configured
        assert len(m0.calls) == 1 and m0.calls[0][0] == 0
        assert len(m1.calls) == 1 and m1.calls[0][0] == 0
        assert len(m2.calls) == 1 and m2.calls[0] == (0, not skip_coda, skip_coda)
        torch.testing.assert_close(out_t1, x + 0.03)

        # T=2 still runs all 5 block passes
        out_t2 = m.forward_ls(x.clone(), {"loop_passes": 2})
        assert len(m0.calls) == 3 and m0.calls[-1][0] == 1
        assert len(m1.calls) == 3 and m1.calls[-1][0] == 1
        assert len(m2.calls) == 2 and m2.calls[-1] == (0, True, False)
        assert out_t2.shape == x.shape


def test_thinking_state_and_disjoint_t1_hashes():
    from exllamav3.generator.generator import Generator
    from exllamav3.generator.pagetable import Sequence, _T1_ROOT_HASH

    THINK_S, THINK_E, IM_S = 248068, 248069, 248045

    def _mk_gen(*, adaptive_think = True, adaptive_post_think = True, cd_think_only = True):
        gen = Generator.__new__(Generator)
        gen._loop_adapter = SimpleNamespace(
            cfg = LoopAdapterConfig(
                ckpt_path = "synthetic", num_passes = 2, loop_cd_omega = 0.15,
                loop_cd_think_only = cd_think_only,
                adaptive_think = adaptive_think,
                adaptive_post_think = adaptive_post_think,
            )
        )
        gen._think_start_token_id = THINK_S
        gen._think_end_token_id = THINK_E
        gen._im_start_token_id = IM_S
        return gen

    gen = _mk_gen()

    # 1. enable_thinking=False chat template ends with <think>\n\n</think>\n\n
    ids_nothink = torch.tensor([[IM_S, 10, 11, THINK_S, 271, THINK_E, 271]], dtype = torch.long)
    seq_nt = Sequence(ids_nothink, ids_nothink)
    gen._init_sequence_loop_state(seq_nt)
    assert seq_nt.loop_passes == 1 and not seq_nt.in_thinking and seq_nt.think_closed
    assert seq_nt.loop_root_hash == _T1_ROOT_HASH

    # 2. Multi-turn enable_thinking=True: prior turn had </think>, current turn opens <think>
    ids_think = torch.tensor([[IM_S, 10, THINK_S, 11, THINK_E, 12, IM_S, 20, THINK_S, 198]], dtype = torch.long)
    seq_t = Sequence(ids_think, ids_think)
    gen._init_sequence_loop_state(seq_t)
    assert seq_t.loop_passes == 2 and seq_t.in_thinking and not seq_t.think_closed
    assert seq_t.loop_root_hash is None

    # Transition on closing </think> token
    gen._on_seq_token(seq_t, 100)
    assert seq_t.loop_passes == 2 and seq_t.in_thinking
    gen._on_seq_token(seq_t, THINK_E)
    assert seq_t.loop_passes == 1 and not seq_t.in_thinking and seq_t.think_closed and seq_t.loop_t1_uncached

    # 3. Raw prompt (no <think> markers) stays full T=2
    ids_raw = torch.tensor([[1, 2, 3, 4, 5]], dtype = torch.long)
    seq_raw = Sequence(ids_raw, ids_raw)
    gen._init_sequence_loop_state(seq_raw)
    assert seq_raw.loop_passes == 2 and not seq_raw.in_thinking and seq_raw.loop_root_hash is None

    # 4. Prefix-cache hashes for identical token IDs are identical within T=1, disjoint from T=2
    prompt = torch.randint(10, 5000, (1, 520), dtype = torch.long)
    s_t2 = Sequence(prompt, prompt)
    s_t2.loop_root_hash = None
    h2, _ = s_t2.prepare(False, 32)

    s_t1_a = Sequence(prompt, prompt)
    s_t1_a.loop_root_hash = _T1_ROOT_HASH
    h1a, _ = s_t1_a.prepare(False, 32)

    s_t1_b = Sequence(prompt, prompt)
    s_t1_b.loop_root_hash = _T1_ROOT_HASH
    h1b, _ = s_t1_b.prepare(False, 32)

    assert h1a == h1b
    assert h1a.isdisjoint(h2)


def _ref_rms_match_per_stream(src: torch.Tensor, ref: torch.Tensor, hc_count: int, eps: float = 1e-6) -> torch.Tensor:
    s4 = src.float().reshape(*src.shape[:-1], hc_count, -1)
    r4 = ref.float().reshape(*ref.shape[:-1], hc_count, -1)
    s_rms = torch.sqrt(torch.mean(s4 * s4, dim = -1, keepdim = True) + eps)
    r_rms = torch.sqrt(torch.mean(r4 * r4, dim = -1, keepdim = True) + eps)
    return (s4 * (r_rms / s_rms)).reshape_as(src)


def _build_v4_sparse_ckpt(
    *,
    hidden: int = 32,
    hc_count: int = 4,
    core_start: int = 12,
    core_end: int = 20,
    mixer_layers: tuple[int, ...] = (15, 19),
    rank: int = 8,
    n_slots: int = 7,
    zero_loras: bool = True,
    canonical_v4: bool = False,
    seed: int = 99,
) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    hc_h = hidden * hc_count
    t: dict[str, torch.Tensor] = {}

    def _norm(name: str):
        w0 = 0.1 * torch.randn(hc_count, hidden, generator = g)
        if canonical_v4:
            t[name] = w0
        else:
            t[name] = (1.0 + w0).reshape(hc_h)

    def _gate(name: str, shape_4d: tuple[int, ...], scale: float = 0.15):
        v = scale * torch.randn(*shape_4d, generator = g)
        t[name] = v if canonical_v4 else v.reshape(*(shape_4d[:-2] + (hc_h,)))

    _norm("workspace_entry.norm_s.weight")
    _norm("workspace_entry.norm_a.weight")
    t["workspace_entry.entry_a"] = 0.05 * torch.randn(rank, hc_h * 2, generator = g)
    t["workspace_entry.entry_b"] = 0.05 * torch.randn(hc_h, rank, generator = g)
    _gate("workspace_entry.g_state_base", (hc_count, hidden))
    _gate("workspace_entry.g_mix_base", (hc_count, hidden))
    for suffix in ("g_state_pass", "g_state_rem", "g_mix_pass", "g_mix_rem"):
        _gate(f"workspace_entry.{suffix}", (n_slots, hc_count, hidden), scale = 0.05)

    for lid in mixer_layers:
        pfx = f"cross_pass_mixers.{lid}." if canonical_v4 else f"core_steps.{lid - core_start}.mixer."
        _norm(f"{pfx}norm.weight")
        t[f"{pfx}mix_a"] = 0.05 * torch.randn(rank, hc_h, generator = g)
        t[f"{pfx}mix_b"] = 0.05 * torch.randn(hc_h, rank, generator = g)
        _gate(f"{pfx}gamma", (hc_count, hidden))
        _gate(f"{pfx}delta_kappa", (hc_count, hidden))
        for suffix in ("gamma_pass", "gamma_rem", "dkappa_pass", "dkappa_rem"):
            _gate(f"{pfx}{suffix}", (n_slots, hc_count, hidden), scale = 0.05)

    # Include zero LoRA pairs (including router gate) to verify skip behavior & canonical mapping
    for lid in range(core_start, core_end):
        for submod, d_in, d_out in (
            ("self_attn.o_proj", hidden, hidden),
            ("mlp.gate.lora_proj" if canonical_v4 else "mlp.gate", hidden, 16),
        ):
            pfx = f"layers.{lid}.{submod}" if canonical_v4 else f"core_steps.{lid - core_start}.layer.{submod}"
            t[f"{pfx}.lora_a"] = 0.05 * torch.randn(4, d_in, generator = g)
            t[f"{pfx}.lora_b"] = torch.zeros(d_out, 4) if zero_loras else 0.05 * torch.randn(d_out, 4, generator = g)
            t[f"{pfx}.pass_delta"] = 0.05 * torch.randn(n_slots, 4, generator = g)
            t[f"{pfx}.rem_delta"] = 0.05 * torch.randn(n_slots, 4, generator = g)
    return t


def test_v4_workspace_entry_and_sparse_mixer_exact_parity():
    hidden, hc, cs, ce, rank, T = 32, 4, 12, 20, 8, 3
    mixer_layers = (15, 19)
    tensors = _build_v4_sparse_ckpt(
        hidden = hidden, hc_count = hc, core_start = cs, core_end = ce,
        mixer_layers = mixer_layers, rank = rank, canonical_v4 = False,
    )
    cfg = LoopAdapterConfig(
        ckpt_path = "synthetic",
        num_passes = T,
        core_start = cs,
        core_end = ce,
        coda_lora_layers = 0,
        fp32_mixer = True,
        mixer_rank = rank,
        entry_rank = rank,
        mixer_layers = mixer_layers,
        s_hat_mode = "rms_match",
        delta_rms_match = True,
        t_max = 3,
    )
    adapter = LoopAdapter(cfg, hidden_size = hidden, hc_count = hc, tensors = tensors)
    adapter.to("cpu")

    assert len(adapter.layer_loras) == 0
    assert adapter.mixer_step_map == {3: 0, 7: 1}
    assert len(adapter.cross_pass_mixers[0]) == 2

    anchor = torch.randn(2, 3, hc * hidden, dtype = torch.float32)
    s_prev = torch.randn(2, 3, hc * hidden, dtype = torch.float32)

    p = 2
    p_idx = min(p - 1, 1)  # clamped to max_slot = T_max - 2 = 1
    rem_idx = min(T - 1 - p, 1)

    out_we, s_unit = adapter.apply_workspace_entry_with_unit(p, anchor, s_prev)
    ns = _ref_grouped_norm(s_prev, tensors["workspace_entry.norm_s.weight"], hc)
    na = _ref_grouped_norm(anchor, tensors["workspace_entry.norm_a.weight"], hc)
    s_hat = _ref_rms_match_per_stream(ns, anchor, hc)
    delta_we = (torch.cat([ns, na], dim = -1) @ tensors["workspace_entry.entry_a"].T) @ tensors["workspace_entry.entry_b"].T
    delta_we_matched = _ref_rms_match_per_stream(delta_we, anchor, hc)
    gs = torch.tanh(tensors["workspace_entry.g_state_base"] + tensors["workspace_entry.g_state_pass"][p_idx] + tensors["workspace_entry.g_state_rem"][rem_idx])
    gm = torch.tanh(tensors["workspace_entry.g_mix_base"] + tensors["workspace_entry.g_mix_pass"][p_idx] + tensors["workspace_entry.g_mix_rem"][rem_idx])
    ref_we = anchor + gs * (s_hat - anchor) + gm * delta_we_matched
    torch.testing.assert_close(out_we, ref_we, atol = 1e-5, rtol = 1e-5)

    h_all = adapter.prepare_pass_mixers(p, s_unit)
    # Non-mixer layer step must be an exact identity no-op
    assert adapter.apply_cross_pass_mixer_prepared(p, 0, out_we, h_all) is out_we
    assert adapter.apply_cross_pass_mixer(p, 4, out_we, s_prev) is out_we

    # Active sparse mixer step (lid=19 -> step_idx=7) must match delta_rms_match formula
    out_mx = adapter.apply_cross_pass_mixer_prepared(p, 7, out_we, h_all)
    pfx = "core_steps.7.mixer."
    u = _ref_grouped_norm(s_prev, tensors[f"{pfx}norm.weight"], hc)
    delta_mx = (u @ tensors[f"{pfx}mix_a"].T) @ tensors[f"{pfx}mix_b"].T
    delta_mx_matched = _ref_rms_match_per_stream(delta_mx, out_we, hc)
    g_eff = torch.tanh(tensors[f"{pfx}gamma"] + tensors[f"{pfx}gamma_pass"][p_idx] + tensors[f"{pfx}gamma_rem"][rem_idx])
    dk_eff = torch.tanh(tensors[f"{pfx}delta_kappa"] + tensors[f"{pfx}dkappa_pass"][p_idx] + tensors[f"{pfx}dkappa_rem"][rem_idx])
    ref_mx = out_we * (1.0 + dk_eff) + g_eff * delta_mx_matched
    torch.testing.assert_close(out_mx, ref_mx, atol = 1e-5, rtol = 1e-5)


def test_v4_both_ckpt_formats_identical():
    hidden, hc, cs, ce, rank, T = 32, 4, 12, 20, 8, 3
    mixer_layers = (15, 19)
    t_alesha = _build_v4_sparse_ckpt(
        hidden = hidden, hc_count = hc, core_start = cs, core_end = ce,
        mixer_layers = mixer_layers, rank = rank, canonical_v4 = False, seed = 77,
    )
    t_canon = _build_v4_sparse_ckpt(
        hidden = hidden, hc_count = hc, core_start = cs, core_end = ce,
        mixer_layers = mixer_layers, rank = rank, canonical_v4 = True, seed = 77,
    )
    cfg = LoopAdapterConfig(
        ckpt_path = "synthetic",
        num_passes = T,
        core_start = cs,
        core_end = ce,
        coda_lora_layers = 0,
        fp32_mixer = True,
        mixer_rank = rank,
        entry_rank = rank,
        mixer_layers = mixer_layers,
        s_hat_mode = "rms_match",
        delta_rms_match = True,
        t_max = 3,
    )
    a1 = LoopAdapter(cfg, hidden_size = hidden, hc_count = hc, tensors = t_alesha)
    a2 = LoopAdapter(cfg, hidden_size = hidden, hc_count = hc, tensors = t_canon)
    assert len(a1.layer_loras) == 0 and len(a2.layer_loras) == 0

    anchor = torch.randn(2, 4, hc * hidden)
    m_prev = torch.randn(2, 4, hc * hidden)
    for p in range(1, T):
        o1, u1 = a1.apply_workspace_entry_with_unit(p, anchor, m_prev)
        o2, u2 = a2.apply_workspace_entry_with_unit(p, anchor, m_prev)
        torch.testing.assert_close(o1, o2, atol = 1e-5, rtol = 1e-5)
        h1 = a1.prepare_pass_mixers(p, u1)
        h2 = a2.prepare_pass_mixers(p, u2)
        for st in range(ce - cs):
            o1 = a1.apply_cross_pass_mixer_prepared(p, st, o1, h1)
            o2 = a2.apply_cross_pass_mixer_prepared(p, st, o2, h2)
        torch.testing.assert_close(o1, o2, atol = 1e-5, rtol = 1e-5)


def test_loop_cd_per_stream_cpu_and_triton():
    torch.manual_seed(321)
    B, S, H, D = 2, 7, 4, 64
    m_cur = torch.randn(B, S, H * D, dtype = torch.float32)
    m_ref = torch.randn(B, S, H * D, dtype = torch.float32)
    rs = torch.tensor([1.0, 0.25], dtype = torch.float32)

    got = apply_loop_cd_hidden(
        m_cur, m_ref, 0.15, rms_match = True, outlier_rms_thresh = 0.0,
        row_omega_scale = rs, rms_mode = "per_stream", hc_count = H,
    )
    mf4 = m_cur.reshape(B, S, H, D)
    rf4 = m_ref.reshape(B, S, H, D)
    ext4 = mf4 + (0.15 * rs.reshape(B, 1, 1, 1)) * (mf4 - rf4)
    s_rms = torch.sqrt(torch.mean(ext4 * ext4, dim = -1, keepdim = True) + 1e-6)
    r_rms = torch.sqrt(torch.mean(mf4 * mf4, dim = -1, keepdim = True) + 1e-6)
    ref = (ext4 * (r_rms / s_rms)).reshape(B, S, H * D)
    torch.testing.assert_close(got, ref, atol = 1e-5, rtol = 1e-5)

    if torch.cuda.is_available():
        free_b, _ = torch.cuda.mem_get_info(0)
        if free_b >= (128 << 20):
            for dt, atol in ((torch.float32, 2e-5), (torch.float16, 2e-3)):
                got_gpu = apply_loop_cd_hidden(
                    m_cur.to(device = "cuda:0", dtype = dt),
                    m_ref.to(device = "cuda:0", dtype = dt),
                    0.15,
                    rms_match = True,
                    outlier_rms_thresh = 0.0,
                    row_omega_scale = rs.to(device = "cuda:0"),
                    rms_mode = "per_stream",
                    hc_count = H,
                )
                torch.testing.assert_close(got_gpu.cpu().float(), ref, atol = atol, rtol = atol)


def test_from_env_parses_v4_json(tmp_path, monkeypatch):
    import json
    ckpt_p = tmp_path / "ckpt_best_alesha_v3.safetensors"
    json_p = tmp_path / "ckpt_best_alesha_v3.json"
    ckpt_p.write_bytes(b"")
    json_p.write_text(json.dumps({
        "version": 3,
        "T_max": 3,
        "loop_config": {
            "mode": "gated_workspace",
            "core_start": 12,
            "core_end": 28,
            "num_passes": 3,
            "max_trained_passes": 3,
            "entry_rank": 128,
            "mixer_rank": 128,
            "coda_lora_layers": 0,
            "delta_rms_match": True,
            "loop_cd_omega": 0.0,
            "loop_cd_ref": "first",
            "loop_cd_rms_match": True,
            "loop_cd_rms_mode": "per_stream",
            "mixer_layers": [15, 19, 23, 27],
            "s_hat_mode": "rms_match",
        },
    }))
    monkeypatch.setenv("EXL3_LOOP_ADAPTER", str(ckpt_p))
    monkeypatch.setenv("EXL3_LOOP_PASSES", "3")
    monkeypatch.delenv("EXL3_LOOP_CD_OMEGA", raising = False)
    monkeypatch.delenv("EXL3_LOOP_CD_REF", raising = False)
    monkeypatch.delenv("EXL3_LOOP_CD_OUTLIER_THRESH", raising = False)

    cfg = LoopAdapterConfig.from_env()
    assert cfg is not None
    assert cfg.core_start == 12 and cfg.core_end == 28 and cfg.num_passes == 3
    assert cfg.mixer_layers == (15, 19, 23, 27)
    assert cfg.s_hat_mode == "rms_match"
    assert cfg.delta_rms_match is True
    assert cfg.loop_cd_ref == "first"
    assert cfg.loop_cd_rms_mode == "per_stream"
    assert cfg.loop_cd_outlier_thresh == 0.0
    assert cfg.t_max == 3
