from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from exllamav3.cache.recurrent_util import prepare_for_recurrence
from exllamav3.generator import generator as gen_mod
from exllamav3.generator.generator import Generator
from exllamav3.model.model import Model
from exllamav3.model.model_ls import Model_LSMixin
from exllamav3.modules.attn import prepare_for_attn
from exllamav3.modules.loop_adapter import LoopAdapter, LoopAdapterConfig


def _build_full_ckpt(
    *,
    hidden: int = 16,
    hc_count: int = 4,
    rank: int = 8,
    lora_rank: int = 4,
    core_start: int = 2,
    core_end: int = 4,
    coda_len: int = 1,
    n_slots: int = 7,
    seed: int = 17,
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

    for s in range(core_end - core_start):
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

        lpfx = f"core_steps.{s}.layer.self_attn.o_proj"
        t[f"{lpfx}.lora_a"] = 0.05 * torch.randn(lora_rank, hc_h, generator = g)
        t[f"{lpfx}.lora_b"] = 0.05 * torch.randn(hc_h, lora_rank, generator = g)
        t[f"{lpfx}.pass_delta"] = 0.05 * torch.randn(n_slots, lora_rank, generator = g)
        t[f"{lpfx}.rem_delta"] = 0.05 * torch.randn(n_slots, lora_rank, generator = g)

    for j in range(coda_len):
        lpfx = f"coda.{j}.self_attn.o_proj"
        t[f"{lpfx}.lora_a"] = 0.05 * torch.randn(lora_rank, hc_h, generator = g)
        t[f"{lpfx}.lora_b"] = 0.05 * torch.randn(hc_h, lora_rank, generator = g)
    return t


class _FakeEmbed:
    caps = {}
    layer_idx = None
    device = torch.device("cpu")

    def __init__(self, emb_table: torch.Tensor, calls: list):
        self.emb_table = emb_table
        self.calls = calls

    def prepare_for_device(self, x, params):
        return x

    def forward(self, input_ids: torch.Tensor, params: dict) -> torch.Tensor:
        self.calls.append(("embed", int(input_ids.shape[0]), int(input_ids.shape[1]), params.get("layer_instance")))
        return self.emb_table[input_ids].clone()


class _FakeBlock:
    caps = {}
    device = torch.device("cpu")

    def __init__(self, layer_idx: int, scale_vec: torch.Tensor, slot_states: dict, calls: list):
        self.layer_idx = layer_idx
        self.scale_vec = scale_vec
        self.slot_states = slot_states
        self.calls = calls

    def prepare_for_device(self, x, params):
        return x

    def forward(self, x: torch.Tensor, params: dict) -> torch.Tensor:
        bsz, seqlen, dim = x.shape
        inst = int(params.get("layer_instance", 0))
        self.calls.append((self.layer_idx, inst, bsz, seqlen))

        bt = params["block_table"]
        cs = params["cache_seqlens"]
        pos = params["positions"]
        rslots = params["recurrent_slots"]
        rs = params["recurrent_states"]
        assert bt.shape[0] == bsz
        assert cs.shape == (bsz,)
        assert pos.shape == (bsz,)
        assert rslots.shape == (bsz,)
        assert len(rs) == bsz

        replay_slots = params.get("replay_slots")
        if params.get("recurrent_history"):
            assert replay_slots is not None and replay_slots.shape == (bsz,)

        out = x.clone()
        for r in range(bsz):
            slot = int(rslots[r].item())
            assert slot == rs[r].slot
            assert int(pos[r].item()) == int(cs[r].item())
            assert int(pos[r].item()) == int(rs[r].position)
            rp = int(replay_slots[r].item()) if replay_slots is not None else -1

            # Combine per-row inputs so wrong row-slicing breaks output parity immediately
            bt_sig = float(bt[r, 0].item()) * 0.013 + float(bt[r, -1].item()) * 0.007
            pos_sig = float(pos[r].item()) * 0.011 + bt_sig + float(rp) * 0.003
            row_val = out[r] * self.scale_vec + pos_sig

            # Deterministic per-element LoRA contribution (diagonal outer weight product avoids BLAS M-tiling drift)
            ll = params.get("loop_loras")
            if ll and "self_attn.o_proj" in ll and not params.get("loop_skip_coda"):
                a_t, b_eff_t, _ = ll["self_attn.o_proj"]
                w_diag = (a_t.float() * b_eff_t.float().t()).sum(dim = -1)
                row_val = row_val + out[r] * (w_diag * 0.01)

            out[r] = row_val
            state_key = (self.layer_idx, inst, slot)
            self.slot_states[state_key] = (
                row_val.mean(dim = -1).detach().clone(),
                rp,
            )

        if self.layer_idx == 5:
            out_exp = params.setdefault("export_states", [])
            out_exp.append(out.mean(dim = -1, keepdim = True).clone())
        return out


class _FakeLMHead:
    caps = {"logits_output": True}
    layer_idx = None
    device = torch.device("cpu")

    def __init__(self, proj_vec: torch.Tensor, calls: list):
        self.proj_vec = proj_vec
        self.calls = calls

    def prepare_for_device(self, x, params):
        return x

    def forward(self, x: torch.Tensor, params: dict) -> torch.Tensor:
        self.calls.append(("lm_head", int(x.shape[0]), int(x.shape[1]), params.get("layer_instance")))
        return x * self.proj_vec


class _SyntheticLoopModel(Model_LSMixin):
    def __init__(self, adapter: LoopAdapter, seed: int = 123):
        self.config = SimpleNamespace(moe_cpu_hosts = {})
        self.loop_adapter = adapter
        self.loaded_tp = False
        self._get_prefetch_layers = []
        self.caps = {"recurrent_states": True}
        self.calls: list = []
        self.slot_states: dict[tuple[int, int, int], tuple[torch.Tensor, int]] = {}

        hc_h = adapter.hc_count * adapter.hidden_size
        g = torch.Generator().manual_seed(seed)
        emb = _FakeEmbed(0.2 * torch.randn(64, hc_h, generator = g), self.calls)
        blocks = [
            _FakeBlock(lid, 0.8 + 0.05 * lid + 0.1 * torch.randn(hc_h, generator = g), self.slot_states, self.calls)
            for lid in range(6)
        ]
        head = _FakeLMHead(0.9 + 0.05 * torch.randn(hc_h, generator = g), self.calls)
        self.modules = [emb, *blocks, head]
        self.last_kv_module_idx = len(self.modules) - 2
        self.last_kv_module_idx_instance = (self.last_kv_module_idx, 0)
        self.prepare_layer_map()

    def get_layer_instances(self, layer_idx):
        if layer_idx is not None and self.loop_adapter.cfg.core_start <= layer_idx < self.loop_adapter.cfg.core_end:
            return [(layer_idx, p) for p in range(self.loop_adapter.cfg.num_passes)]
        return [(layer_idx, 0)]

    def prepare_layer_map(self):
        cs, ce, T = self.loop_adapter.cfg.core_start, self.loop_adapter.cfg.core_end, self.loop_adapter.cfg.num_passes
        pre, core, post = [], [], []
        for orig_idx, m in enumerate(self.modules):
            lid = getattr(m, "layer_idx", None)
            if lid is not None and lid >= 0:
                if lid < cs:
                    pre.append((m, 0, orig_idx))
                elif lid < ce:
                    core.append((orig_idx, m))
                else:
                    post.append((m, 0, orig_idx))
            elif not core and not post:
                pre.append((m, 0, orig_idx))
            else:
                post.append((m, 0, orig_idx))
        relayered = list(pre)
        for p in range(T):
            for orig_idx, m in core:
                relayered.append((m, p, orig_idx))
        relayered.extend(post)
        self.fwd_modules = relayered
        self.fwd_modules_t1 = [e for e in relayered if e[1] == 0]

    def prepare_inputs(self, input_ids: torch.Tensor, params: dict) -> torch.Tensor:
        input_ids = prepare_for_attn(input_ids, params)
        prepare_for_recurrence(input_ids, params, self)
        return input_ids

    _forward_impl = Model._forward_impl
    forward = Model.forward


class _DummyRecurrentState:
    def __init__(self, slot: int, position: int, replay_slot: int | None = None):
        self.slot = slot
        self.position = position
        if replay_slot is not None:
            self.replay_slot = replay_slot
        self.last_history = 0
        self.cache = SimpleNamespace()
        self.post_advances = 0

    def post_advance(self):
        self.post_advances += 1

    def clone_fresh(self):
        rs = getattr(self, "replay_slot", None)
        return _DummyRecurrentState(self.slot, self.position, replay_slot = rs)


def _make_generator_for(model: _SyntheticLoopModel) -> Generator:
    gen = Generator.__new__(Generator)
    gen.model = model
    gen._loop_adapter = model.loop_adapter
    return gen


def _build_batch_inputs(
    row_passes: list[int],
    row_think: list[bool],
    *,
    seqlen: int = 1,
    recurrent_history: bool = False,
    seed: int = 7,
    set_replay_slot: bool = True,
):
    bsz = len(row_passes)
    g = torch.Generator().manual_seed(seed)
    batch_ids = torch.randint(0, 64, (bsz, seqlen), generator = g, dtype = torch.long)
    block_table = torch.tensor(
        [[100 + r * 10 + c for c in range(4)] for r in range(bsz)],
        dtype = torch.int32,
    )
    seqlens_list = [5 + r * 3 for r in range(bsz)]
    cache_seqlens = torch.tensor(seqlens_list, dtype = torch.int32)
    states = [
        _DummyRecurrentState(
            slot = 10 + r,
            position = seqlens_list[r],
            replay_slot = (20 + r) if set_replay_slot else None,
        )
        for r in range(bsz)
    ]
    jobs = [
        SimpleNamespace(
            sequences = [SimpleNamespace(loop_passes = pv, in_thinking = th)]
        )
        for pv, th in zip(row_passes, row_think)
    ]
    params = {
        "attn_mode": "flash_attn",
        "block_table": block_table,
        "cache_seqlens": cache_seqlens,
        "recurrent_states": states,
        "recurrent_history": recurrent_history,
        "pinned_staging": True,
    }
    return batch_ids, params, jobs


def _clone_params_with_fresh_states(params: dict) -> dict:
    p = dict(params)
    p["block_table"] = params["block_table"].clone()
    p["cache_seqlens"] = params["cache_seqlens"].clone()
    p["recurrent_states"] = [st.clone_fresh() for st in params["recurrent_states"]]
    return p


def test_fused_mixed_t1_t2_bit_exact_and_layer_count(monkeypatch):
    ckpt = _build_full_ckpt(core_start = 2, core_end = 4, coda_len = 1)
    cfg = LoopAdapterConfig(
        ckpt_path = "synthetic",
        num_passes = 2,
        core_start = 2,
        core_end = 4,
        coda_lora_layers = 1,
        lora_alpha = 8.0,
        fp32_lora_eval = True,
        fp32_mixer = True,
        entry_rank = 8,
        mixer_rank = 8,
        loop_cd_omega = 0.15,
        loop_cd_ref = "first",
        loop_cd_think_only = True,
        adaptive_think = True,
        adaptive_post_think = True,
        t1_skip_coda = False,
    )
    adapter = LoopAdapter(cfg, hidden_size = 16, hc_count = 4, tensors = ckpt)
    adapter.to("cpu")

    row_passes = [1, 2, 1, 2, 2]
    row_think = [False, True, False, False, True]
    batch_ids, base_params, jobs = _build_batch_inputs(row_passes, row_think, seqlen = 1)

    m_split = _SyntheticLoopModel(adapter)
    g_split = _make_generator_for(m_split)
    p_split = _clone_params_with_fresh_states(base_params)
    monkeypatch.setattr(gen_mod, "_loop_fused_mixed", False)
    logits_split = g_split._forward_adaptive_loop(batch_ids, p_split, jobs)

    m_fused = _SyntheticLoopModel(adapter)
    g_fused = _make_generator_for(m_fused)
    p_fused = _clone_params_with_fresh_states(base_params)
    monkeypatch.setattr(gen_mod, "_loop_fused_mixed", True)
    logits_fused = g_fused._forward_adaptive_loop(batch_ids, p_fused, jobs)

    # Floating ops inside LoopAdapter matmuls are identical for the forked sub-batch (size 3)
    # and use elementwise per-row ops on the shared base passes, yielding exact equality.
    assert torch.equal(logits_fused, logits_split)
    assert len(p_fused["export_states"]) == len(p_split["export_states"]) == 1
    assert torch.equal(p_fused["export_states"][0], p_split["export_states"][0])

    # Every recurrent state position and per-(layer, instance, slot) write matches identically
    for st_f, st_s in zip(p_fused["recurrent_states"], p_split["recurrent_states"]):
        assert st_f.position == st_s.position
        assert st_f.post_advances == st_s.post_advances == 1

    assert set(m_fused.slot_states.keys()) == set(m_split.slot_states.keys())
    for k in m_split.slot_states:
        assert torch.equal(m_fused.slot_states[k][0], m_split.slot_states[k][0])
        assert m_fused.slot_states[k][1] == m_split.slot_states[k][1]

    # T=1 slots (10, 12) never enter core pass instance=1; T=2 slots (11, 13, 14) do
    for lid in (2, 3):
        assert (lid, 1, 10) not in m_fused.slot_states
        assert (lid, 1, 12) not in m_fused.slot_states
        for slot in (11, 13, 14):
            assert (lid, 1, slot) in m_fused.slot_states

    # Layer execution count: fused runs embed + 6 pass-0/coda/tail + 2 forked core + head = 10 calls once;
    # split runs T=1 group (8 calls) + T=2 group (10 calls) = 18 calls (2x prelude/core0/coda/tail/head)
    assert len(m_fused.calls) == 10
    assert len(m_split.calls) == 18
    # Forked core layers ran strictly on the 3 T=2 rows
    core_p1 = [c for c in m_fused.calls if isinstance(c[0], int) and c[1] == 1]
    assert core_p1 == [(2, 1, 3, 1), (3, 1, 3, 1)]
    # Post-core coda/tail ran once on the full batch of 5 rows
    coda_tail = [c for c in m_fused.calls if c[0] in (4, 5)]
    assert coda_tail == [(4, 0, 5, 1), (5, 0, 5, 1)]
    # Transient loop params cleaned up from caller params
    assert "loop_loras" not in p_fused and "loop_skip_coda" not in p_fused and "resid_defer" not in p_fused


@pytest.mark.parametrize("cd_ref", ["first", "prev"])
def test_fused_mixed_t1_t3_bit_exact(monkeypatch, cd_ref: str):
    ckpt = _build_full_ckpt(core_start = 2, core_end = 4, coda_len = 1)
    cfg = LoopAdapterConfig(
        ckpt_path = "synthetic",
        num_passes = 3,
        core_start = 2,
        core_end = 4,
        coda_lora_layers = 1,
        lora_alpha = 8.0,
        fp32_lora_eval = True,
        fp32_mixer = True,
        entry_rank = 8,
        mixer_rank = 8,
        loop_cd_omega = 0.15,
        loop_cd_ref = cd_ref,
        loop_cd_think_only = True,
        t_max = 3,
    )
    adapter = LoopAdapter(cfg, hidden_size = 16, hc_count = 4, tensors = ckpt)
    adapter.to("cpu")

    row_passes = [1, 3, 1, 3]
    row_think = [False, True, False, True]
    batch_ids, base_params, jobs = _build_batch_inputs(row_passes, row_think, seqlen = 1)

    m_split = _SyntheticLoopModel(adapter)
    p_split = _clone_params_with_fresh_states(base_params)
    monkeypatch.setattr(gen_mod, "_loop_fused_mixed", False)
    logits_split = _make_generator_for(m_split)._forward_adaptive_loop(batch_ids, p_split, jobs)

    m_fused = _SyntheticLoopModel(adapter)
    p_fused = _clone_params_with_fresh_states(base_params)
    monkeypatch.setattr(gen_mod, "_loop_fused_mixed", True)
    logits_fused = _make_generator_for(m_fused)._forward_adaptive_loop(batch_ids, p_fused, jobs)

    assert torch.equal(logits_fused, logits_split)
    assert torch.equal(p_fused["export_states"][0], p_split["export_states"][0])
    assert [c for c in m_fused.calls if isinstance(c[0], int) and c[1] >= 1] == [
        (2, 1, 2, 1),
        (3, 1, 2, 1),
        (2, 2, 2, 1),
        (3, 2, 2, 1),
    ]


@pytest.mark.parametrize("set_replay_slot", [True, False])
def test_fused_mixed_mtp_seqlen_gt1_preserves_replay_slots(monkeypatch, set_replay_slot: bool):
    ckpt = _build_full_ckpt(core_start = 2, core_end = 4, coda_len = 1)
    cfg = LoopAdapterConfig(
        ckpt_path = "synthetic",
        num_passes = 2,
        core_start = 2,
        core_end = 4,
        coda_lora_layers = 1,
        lora_alpha = 8.0,
        fp32_lora_eval = True,
        fp32_mixer = True,
        entry_rank = 8,
        mixer_rank = 8,
        loop_cd_omega = 0.15,
        loop_cd_ref = "first",
        loop_cd_think_only = True,
    )
    adapter = LoopAdapter(cfg, hidden_size = 16, hc_count = 4, tensors = ckpt)
    adapter.to("cpu")

    row_passes = [1, 2, 1, 2, 2]
    row_think = [False, True, False, False, True]
    batch_ids, base_params, jobs = _build_batch_inputs(
        row_passes,
        row_think,
        seqlen = 4,
        recurrent_history = True,
        set_replay_slot = set_replay_slot,
    )

    m_fused = _SyntheticLoopModel(adapter)
    p_fused = _clone_params_with_fresh_states(base_params)
    monkeypatch.setattr(gen_mod, "_loop_fused_mixed", True)
    logits_fused = _make_generator_for(m_fused)._forward_adaptive_loop(batch_ids, p_fused, jobs)

    # Forked rows [1, 3, 4] must retain their original replay_slots (21,23,24 when set; 1,3,4 fallback)
    expected_rps = (21, 23, 24) if set_replay_slot else (1, 3, 4)
    for r_orig, expected_rp in zip((1, 3, 4), expected_rps):
        slot = 10 + r_orig
        assert m_fused.slot_states[(2, 0, slot)][1] == expected_rp
        assert m_fused.slot_states[(2, 1, slot)][1] == expected_rp
        assert m_fused.slot_states[(3, 1, slot)][1] == expected_rp
        assert torch.equal(
            torch.tensor([m_fused.slot_states[(2, 1, slot)][1]]),
            torch.tensor([m_fused.slot_states[(2, 0, slot)][1]]),
        )

    if set_replay_slot:
        m_split = _SyntheticLoopModel(adapter)
        p_split = _clone_params_with_fresh_states(base_params)
        monkeypatch.setattr(gen_mod, "_loop_fused_mixed", False)
        logits_split = _make_generator_for(m_split)._forward_adaptive_loop(batch_ids, p_split, jobs)
        assert torch.equal(logits_fused, logits_split)


def test_fused_mixed_core_start_zero(monkeypatch):
    ckpt = _build_full_ckpt(core_start = 0, core_end = 2, coda_len = 1)
    cfg = LoopAdapterConfig(
        ckpt_path = "synthetic",
        num_passes = 2,
        core_start = 0,
        core_end = 2,
        coda_lora_layers = 1,
        lora_alpha = 8.0,
        fp32_lora_eval = True,
        fp32_mixer = True,
        entry_rank = 8,
        mixer_rank = 8,
        loop_cd_omega = 0.15,
        loop_cd_ref = "first",
        loop_cd_think_only = True,
    )
    adapter = LoopAdapter(cfg, hidden_size = 16, hc_count = 4, tensors = ckpt)
    adapter.to("cpu")

    row_passes = [2, 1, 2, 1]
    row_think = [True, False, False, False]
    batch_ids, base_params, jobs = _build_batch_inputs(row_passes, row_think, seqlen = 1)

    m_split = _SyntheticLoopModel(adapter)
    p_split = _clone_params_with_fresh_states(base_params)
    monkeypatch.setattr(gen_mod, "_loop_fused_mixed", False)
    logits_split = _make_generator_for(m_split)._forward_adaptive_loop(batch_ids, p_split, jobs)

    m_fused = _SyntheticLoopModel(adapter)
    p_fused = _clone_params_with_fresh_states(base_params)
    monkeypatch.setattr(gen_mod, "_loop_fused_mixed", True)
    logits_fused = _make_generator_for(m_fused)._forward_adaptive_loop(batch_ids, p_fused, jobs)

    assert torch.equal(logits_fused, logits_split)
    assert [c for c in m_fused.calls if isinstance(c[0], int) and c[1] == 1] == [(0, 1, 2, 1), (1, 1, 2, 1)]


@pytest.mark.parametrize("case", ["t1_skip_coda", "env_off"])
def test_fused_mixed_fallbacks_t1_skip_coda_and_env_off(monkeypatch, case: str):
    ckpt = _build_full_ckpt(core_start = 2, core_end = 4, coda_len = 1)
    t1_skip = case == "t1_skip_coda"
    cfg = LoopAdapterConfig(
        ckpt_path = "synthetic",
        num_passes = 2,
        core_start = 2,
        core_end = 4,
        coda_lora_layers = 1,
        lora_alpha = 8.0,
        fp32_lora_eval = True,
        fp32_mixer = True,
        entry_rank = 8,
        mixer_rank = 8,
        loop_cd_omega = 0.15,
        loop_cd_ref = "first",
        loop_cd_think_only = True,
        t1_skip_coda = t1_skip,
    )
    adapter = LoopAdapter(cfg, hidden_size = 16, hc_count = 4, tensors = ckpt)
    adapter.to("cpu")

    row_passes = [1, 2, 1, 2]
    row_think = [False, True, False, False]
    batch_ids, base_params, jobs = _build_batch_inputs(row_passes, row_think, seqlen = 1)

    m = _SyntheticLoopModel(adapter)
    p = _clone_params_with_fresh_states(base_params)
    monkeypatch.setattr(gen_mod, "_loop_fused_mixed", case != "env_off")
    logits = _make_generator_for(m)._forward_adaptive_loop(batch_ids, p, jobs)

    # Both fallback paths run 2 separate model.forward calls (2 embed + 2 lm_head = 18 calls)
    assert logits.shape == (4, 1, 64)
    assert len([c for c in m.calls if c[0] == "embed"]) == 2
    assert len([c for c in m.calls if c[0] == "lm_head"]) == 2
    assert len(m.calls) == 18
