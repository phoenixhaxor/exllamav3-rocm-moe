"""Unit and RX 7900 XTX GPU parity tests for 3-layer [GDN, GDN, GDN] Segment HIP Graph."""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from exllamav3.ext import exllamav3_ext as ext
from exllamav3.model import model_ls as model_ls_mod
from exllamav3.model.model_ls import Model_LSMixin
from exllamav3.modules import GatedResidual, TransformerBlock
from exllamav3.modules.mlp import MLP
from exllamav3.util.tensor import g_tensor_cache


class _FakeGDNMod:
    pass
_FakeGDNMod.__name__ = "GatedDeltaNet"


class _FakeAttnMod:
    pass
_FakeAttnMod.__name__ = "Attention"


class _StubModel(Model_LSMixin):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace()
        self.caps = {}

    def get_layer_instances(self, layer_idx):
        return ()


def _make_stub_block(layer_idx: int, is_gdn: bool, dev: torch.device, cpu_offload: bool = False):
    blk = TransformerBlock.__new__(TransformerBlock)
    blk.layer_idx = layer_idx
    blk.device = dev
    blk.attn = _FakeGDNMod() if is_gdn else _FakeAttnMod()
    blk.attn.tp_reduce = False
    blk.mlp = SimpleNamespace(cpu_offload=cpu_offload, cpu_split_first=None, tp_reduce=False)
    blk.attn_hc = None
    blk.mlp_hc = None
    return blk


def test_get_gdn_segments_discovery_and_loop_boundaries():
    dev = torch.device("cuda:0")
    m = _StubModel()
    # [GDN0, GDN1, GDN2, QSA3, GDN4(offload), GDN5, GDN6, GDN7(core-1), GDN8(core), GDN9, GDN10, GDN11(core_end-1)]
    mods = [
        (_make_stub_block(0, True, dev), 0, 0),
        (_make_stub_block(1, True, dev), 0, 1),
        (_make_stub_block(2, True, dev), 0, 2),
        (_make_stub_block(3, False, dev), 0, 3),
        (_make_stub_block(4, True, dev, cpu_offload=True), 0, 4),
        (_make_stub_block(5, True, dev), 0, 5),
        (_make_stub_block(6, True, dev), 0, 6),
        (_make_stub_block(7, True, dev), 0, 7),
        (_make_stub_block(8, True, dev), 1, 8),   # cs=8, inst=1
        (_make_stub_block(9, True, dev), 1, 9),
        (_make_stub_block(10, True, dev), 1, 10),
        (_make_stub_block(11, True, dev), 1, 11), # ce-1=11
    ]
    adapter = SimpleNamespace(cfg=SimpleNamespace(core_start=8, core_end=12))
    seg_map = m._get_gdn_segments(mods, adapter)
    # Segment 0: [0..3), Segment 1: [5..7) (stops before lid=7==cs-1), Segment 2: [8..11) (stops before lid=11==ce-1)
    assert seg_map == {0: (3, 0), 5: (7, 1), 8: (11, 2)}


class _RealBCGatedDeltaNet:
    """Minimal GatedDeltaNet-named wrapper calling real BC_GatedDeltaNetSplit.run_bszN inside capture."""

    def __init__(self, layer_idx: int, bc, out_dtype=torch.half):
        self.layer_idx = layer_idx
        self.bc = bc
        self.out_dtype = out_dtype
        self.tp_reduce = False

    def forward(self, x: torch.Tensor, params: dict, out_dtype=None):
        bsz, seqlen, _ = x.shape
        save_history = bool(params.get("recurrent_history", False))
        rsg = params["recurrent_states"]
        rsl = rsg[0].cache.get_recurrent_layer((self.layer_idx, params.get("layer_instance", 0)))
        conv_state, recurrent_state = rsl.get_state_tensors()
        from exllamav3.util.tensor import get_for_device
        slots = get_for_device(params, "recurrent_slots", x.device)
        replay = getattr(rsl, "replay", None) if save_history else None
        replay_snap = getattr(rsl, "replay_snap", None) if save_history else None
        replay_slots = get_for_device(params, "replay_slots", x.device) if (save_history and replay_snap is not None) else None
        if self.bc.needs_configure(bsz, seqlen, save_history):
            f = rsl.conv_dim
            nv, hv = rsl.nv, rsl.dv
            h = x.shape[-1]
            self.bc.configure_slot(
                bsz, seqlen, save_history,
                g_tensor_cache.get(x.device, (bsz, seqlen, f), torch.float, "sg_qkv"),
                g_tensor_cache.get(x.device, (bsz, seqlen, nv, hv), torch.float, "sg_z"),
                g_tensor_cache.get(x.device, (bsz, seqlen, 2 * nv), torch.float, "sg_ba"),
                g_tensor_cache.get(x.device, (bsz, seqlen, nv), torch.bfloat16, "sg_beta"),
                g_tensor_cache.get(x.device, (bsz, seqlen, nv), torch.float, "sg_g"),
                g_tensor_cache.get(x.device, (bsz, f, seqlen), torch.bfloat16, "sg_mqkv"),
                g_tensor_cache.get(x.device, (bsz, seqlen, f), torch.bfloat16, "sg_conv"),
                g_tensor_cache.get(x.device, (bsz, seqlen, nv, hv), torch.bfloat16, "sg_cao"),
                g_tensor_cache.get(x.device, (bsz, seqlen, nv * hv), torch.half, "sg_caof"),
                g_tensor_cache.get(x.device, (bsz, seqlen, h), torch.half, "sg_qkv_xh"),
                g_tensor_cache.get(x.device, (bsz, seqlen, h), torch.half, "sg_z_xh"),
                g_tensor_cache.get(x.device, (bsz, seqlen, nv * hv), torch.half, "sg_o_xh"),
            )
        y = torch.empty_like(x, dtype=self.out_dtype)
        self.bc.run_bszN(x, y, conv_state, recurrent_state, slots, save_history, replay, replay_snap, replay_slots)
        return y

_RealBCGatedDeltaNet.__name__ = "GatedDeltaNet"


class _TinyGateUpMLP(torch.nn.Module):
    def __init__(self, hidden: int, dev: torch.device, seed: int):
        super().__init__()
        self.cpu_offload = False
        self.cpu_split_first = None
        self.tp_reduce = False
        g = torch.Generator(device="cpu").manual_seed(seed)
        self.w = (torch.randn((hidden, hidden), generator=g) * 0.02).half().to(dev)

    def forward(self, y: torch.Tensor, params: dict, out_dtype=None):
        return (y @ self.w).half()


def _build_real_3gdn_model(dev: torch.device, seed_base: int = 10):
    H, D, LR = 4, 256, 64
    nk, nv, dk, dv = 2, 4, 128, 128
    fdim = (2 * nk + nv) * dk  # 1024
    vdim = nv * dv  # 512
    max_bsz, cap, max_seq = 4, 6, 4
    tok_bytes = nk * 128 * 4 + nv * 128 * 2 + nv * 8

    def _rand_exl3(in_f: int, out_f: int, s: int):
        K = 4
        rng = torch.Generator(device="cpu").manual_seed(s)
        trellis = torch.randint(-32768, 32767, (in_f // 16, out_f // 16, 16 * K), generator=rng, dtype=torch.int16).to(dev)
        suh = torch.ones((in_f,), dtype=torch.half, device=dev)
        svh = (torch.randn((out_f,), generator=rng) * 0.05).half().to(dev)
        xh = torch.zeros((4, in_f), dtype=torch.half, device=dev)
        return ext.BC_LinearEXL3(trellis, suh, svh, K, None, False, True, xh)

    rsl_map = {}
    mods = []
    for lid in range(3):
        s = seed_base + lid * 17
        rng = torch.Generator(device="cpu").manual_seed(s)
        qkv_bc = _rand_exl3(D, fdim, s + 1)
        z_bc = _rand_exl3(D, vdim, s + 2)
        o_bc = _rand_exl3(vdim, D, s + 3)
        gn_w = (torch.randn((128,), generator=rng) * 0.1).float().to(dev)
        norm_bc = ext.BC_GatedRMSNorm(gn_w, 1e-6, 1.0, 1, False, 1)
        ba_w_t = (torch.randn((2 * nv, D), generator=rng) * 0.05).half().to(dev)
        conv_w = (torch.randn((fdim, 4), generator=rng) * 0.05).bfloat16().to(dev)
        dt_bias = torch.zeros((nv,), dtype=torch.bfloat16, device=dev)
        a_log = torch.zeros((nv,), dtype=torch.float32, device=dev)

        gdn_bc = ext.BC_GatedDeltaNetSplit(
            qkv_bc, z_bc, o_bc, ba_w_t, None, dt_bias, a_log,
            nk, nv, dk, dv, conv_w, None, norm_bc, 1.0,
        )

        blk = TransformerBlock(None, f"l{lid}", layer_idx=lid)
        blk.device = dev

        def _mk_gr(gs):
            gr = GatedResidual(None, f"l{lid}.gr.{gs}", H, D, 1e-6, use_combine=True)
            gr.norm_w_raw = (torch.randn((H * D,), generator=rng) * 0.05).half().to(dev)
            gr._prepare(
                (torch.randn((LR, H * D), generator=rng) * 0.03).half().to(dev),
                (torch.randn((H * D, LR), generator=rng) * 0.03).half().to(dev),
                (torch.randn((H, H * D), generator=rng) * 0.03).half().to(dev),
                keep_source_weights=False,
            )
            return gr

        blk.attn_hc = _mk_gr(0)
        blk.mlp_hc = _mk_gr(1)
        blk.attn = _RealBCGatedDeltaNet(lid, gdn_bc)
        blk.mlp = _TinyGateUpMLP(D, dev, s + 4)

        conv_s = torch.zeros((max_bsz, fdim, 8), dtype=torch.bfloat16, device=dev)
        rec_s = torch.randn((max_bsz, 1, nv, dk, dv), generator=rng, dtype=torch.float32).to(dev) * 0.05
        rep_s = torch.zeros((cap, max_seq, tok_bytes), dtype=torch.uint8, device=dev)
        rep_snap = torch.zeros((cap, nv, dk, dv), dtype=torch.float32, device=dev)
        rsl = SimpleNamespace(
            conv_dim=fdim, nv=nv, dv=dv,
            conv_s=conv_s, rec_s=rec_s,
            replay=rep_s, replay_snap=rep_snap,
            get_state_tensors=lambda c=conv_s, r=rec_s: (c, r),
        )
        rsl_map[(lid, 0)] = rsl
        mods.append((blk, 0, lid))

    cache_obj = SimpleNamespace(get_recurrent_layer=lambda li: rsl_map[li])
    rs_handle = SimpleNamespace(cache=cache_obj, exported=False)
    model = _StubModel()
    model.fwd_modules = mods
    return model, rs_handle, rsl_map


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
def test_gpu_seg_graph_capture_and_replay_parity(monkeypatch):
    dev = torch.device("cuda:0")
    torch.manual_seed(123)

    # Disable per-GDN inner graph too? No: test WITH inner GDN graph enabled to verify cudaStreamIsCapturing bypass!
    m_ref, rs_ref, rsl_ref = _build_real_3gdn_model(dev, seed_base=50)
    m_dut, rs_dut, rsl_dut = _build_real_3gdn_model(dev, seed_base=50)

    # Sequence of steps: 6 single-token steps across varying recurrent_slots, then 5 history=True steps with varying replay_slots
    g = torch.Generator(device="cpu").manual_seed(999)
    steps_seq1 = [
        (torch.randn((1, 1, 4, 256), generator=g).float().to(dev), [0]),
        (torch.randn((1, 1, 4, 256), generator=g).float().to(dev), [1]),
        (torch.randn((1, 1, 4, 256), generator=g).float().to(dev), [2]),  # capture step on m_dut
        (torch.randn((1, 1, 4, 256), generator=g).float().to(dev), [0]),  # replay step
        (torch.randn((1, 1, 4, 256), generator=g).float().to(dev), [3]),  # replay step (slot changed!)
        (torch.randn((1, 1, 4, 256), generator=g).float().to(dev), [2]),  # replay step
    ]
    steps_hist = [
        (torch.randn((1, 3, 4, 256), generator=g).float().to(dev), [0], [0]),
        (torch.randn((1, 3, 4, 256), generator=g).float().to(dev), [1], [1]),
        (torch.randn((1, 3, 4, 256), generator=g).float().to(dev), [2], [2]),  # capture step with save_history=True
        (torch.randn((1, 3, 4, 256), generator=g).float().to(dev), [0], [4]),  # replay with new replay_slot!
        (torch.randn((1, 3, 4, 256), generator=g).float().to(dev), [3], [5]),
    ]

    monkeypatch.setattr(model_ls_mod, "_seg_graph_enable", False)
    ref_outs1 = [
        m_ref.forward_ls(x.clone(), {
            "recurrent_states": [rs_ref],
            "recurrent_slots": torch.tensor(slots, dtype=torch.int32, device=dev),
        }).clone()
        for x, slots in steps_seq1
    ]
    ref_outs_h = [
        m_ref.forward_ls(x.clone(), {
            "recurrent_states": [rs_ref],
            "recurrent_slots": torch.tensor(slots, dtype=torch.int32, device=dev),
            "recurrent_history": True,
            "replay_slots": torch.tensor(rslots, dtype=torch.int32, device=dev),
        }).clone()
        for x, slots, rslots in steps_hist
    ]

    monkeypatch.setattr(model_ls_mod, "_seg_graph_enable", True)
    dut_outs1 = [
        m_dut.forward_ls(x.clone(), {
            "recurrent_states": [rs_dut],
            "recurrent_slots": torch.tensor(slots, dtype=torch.int32, device=dev),
        }).clone()
        for x, slots in steps_seq1
    ]
    dut_outs_h = [
        m_dut.forward_ls(x.clone(), {
            "recurrent_states": [rs_dut],
            "recurrent_slots": torch.tensor(slots, dtype=torch.int32, device=dev),
            "recurrent_history": True,
            "replay_slots": torch.tensor(rslots, dtype=torch.int32, device=dev),
        }).clone()
        for x, slots, rslots in steps_hist
    ]

    assert not getattr(m_dut, "_seg_graph_failed", False)
    assert len(getattr(m_dut, "_seg_graphs", {})) == 2
    assert all(slot["ready"] for slot in m_dut._seg_graphs.values())

    for i, (ro, do) in enumerate(zip(ref_outs1, dut_outs1)):
        err = (ro - do).abs().max().item()
        assert err < 1e-4, f"seq1 step {i} mismatch: {err}"
    for i, (ro, do) in enumerate(zip(ref_outs_h, dut_outs_h)):
        err = (ro - do).abs().max().item()
        assert err < 1e-4, f"hist step {i} mismatch: {err}"

    # Verify recurrent state, replay ring, and replay_snap match bit/float-for-float
    for li in rsl_ref:
        assert (rsl_ref[li].rec_s - rsl_dut[li].rec_s).abs().max().item() < 1e-4
        assert (rsl_ref[li].replay_snap - rsl_dut[li].replay_snap).abs().max().item() < 1e-4
        assert torch.equal(rsl_ref[li].replay, rsl_dut[li].replay)

    m_dut._seg_graph_clear()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
def test_gpu_seg_graph_activates_after_2d_embedding_prefix(monkeypatch):
    """Ensure forward_ls activates Segment HIP Graph even when called with 2D CPU input_ids before Embedding + Expand."""
    dev = torch.device("cuda:0")
    torch.manual_seed(77)

    m_ref, rs_ref, _ = _build_real_3gdn_model(dev, seed_base=90)
    m_dut, rs_dut, _ = _build_real_3gdn_model(dev, seed_base=90)

    emb_table = torch.randn((32, 4, 256), dtype=torch.float32, device=dev)

    class _StubEmbExpand:
        def __init__(self):
            self.caps = {}
            self.device = torch.device("cpu")

        def prepare_for_device(self, x, params):
            return x

        def forward(self, x, params):
            # 2D CPU input_ids -> 4D CUDA residual stream stack
            return emb_table[x.to(dev)]

    prefix = (_StubEmbExpand(), 0, -1)
    m_ref.fwd_modules = [prefix] + m_ref.fwd_modules
    m_dut.fwd_modules = [prefix] + m_dut.fwd_modules

    steps = [
        (torch.tensor([[1]], dtype=torch.long), [0]),
        (torch.tensor([[3]], dtype=torch.long), [1]),
        (torch.tensor([[5]], dtype=torch.long), [2]),  # triggers capture
        (torch.tensor([[7]], dtype=torch.long), [0]),  # replays captured segment graph
    ]

    monkeypatch.setattr(model_ls_mod, "_seg_graph_enable", False)
    ref_outs = [
        m_ref.forward_ls(ids.clone(), {
            "recurrent_states": [rs_ref],
            "recurrent_slots": torch.tensor(slots, dtype=torch.int32, device=dev),
        }).clone()
        for ids, slots in steps
    ]

    monkeypatch.setattr(model_ls_mod, "_seg_graph_enable", True)
    dut_outs = [
        m_dut.forward_ls(ids.clone(), {
            "recurrent_states": [rs_dut],
            "recurrent_slots": torch.tensor(slots, dtype=torch.int32, device=dev),
        }).clone()
        for ids, slots in steps
    ]

    assert not getattr(m_dut, "_seg_graph_failed", False)
    assert len(getattr(m_dut, "_seg_graphs", {})) == 1
    assert all(slot["ready"] for slot in m_dut._seg_graphs.values())
    for i, (ro, do) in enumerate(zip(ref_outs, dut_outs)):
        assert (ro - do).abs().max().item() < 1e-4, f"2d prefix step {i} mismatch"
    m_dut._seg_graph_clear()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
def test_gpu_seg_graph_loop_anchor_not_mutated_in_place(monkeypatch):
    """Ensure T=2 LoopAdapter anchor preserves pre-core hidden state despite in-place hc_apply updates."""
    dev = torch.device("cuda:0")
    torch.manual_seed(321)

    m_ref, rs_ref, rsl_ref = _build_real_3gdn_model(dev, seed_base=140)
    m_dut, rs_dut, rsl_dut = _build_real_3gdn_model(dev, seed_base=140)

    # Remap blocks to layer_idx 11 (cs-1), 12 (cs), 13 (cs+1) -> seg covers [12, 13] inside core [12, 15)
    def _wire_loop(model, rs_handle, rsl_map):
        pre_blk, c0, c1 = model.fwd_modules[0][0], model.fwd_modules[1][0], model.fwd_modules[2][0]
        pre_blk.layer_idx, pre_blk.attn.layer_idx = 11, 11
        c0.layer_idx, c0.attn.layer_idx = 12, 12
        c1.layer_idx, c1.attn.layer_idx = 13, 13
        r0, r1, r2 = rsl_map[(0, 0)], rsl_map[(1, 0)], rsl_map[(2, 0)]
        rsl_map.clear()
        rsl_map[(11, 0)] = r0
        rsl_map[(12, 0)] = r1
        rsl_map[(13, 0)] = r2
        # Instance 1 needs its own recurrent state layer entries
        for lid, src in [(12, r1), (13, r2)]:
            cs = src.conv_s.clone()
            rs = src.rec_s.clone()
            rsl_map[(lid, 1)] = SimpleNamespace(
                conv_dim=src.conv_dim, nv=src.nv, dv=src.dv,
                conv_s=cs, rec_s=rs,
                replay=src.replay.clone(), replay_snap=src.replay_snap.clone(),
                get_state_tensors=lambda c=cs, r=rs: (c, r),
            )
        exit_blk = TransformerBlock(None, "l14", layer_idx=14)
        exit_blk.device = dev
        exit_blk.forward = lambda x, params: x
        model.fwd_modules = [
            (pre_blk, 0, 0),
            (c0, 0, 1),
            (c1, 0, 2),
            (exit_blk, 0, 3),
            (c0, 1, 1),
            (c1, 1, 2),
            (exit_blk, 1, 3),
        ]

    _wire_loop(m_ref, rs_ref, rsl_ref)
    _wire_loop(m_dut, rs_dut, rsl_dut)

    recorded_anchors = {"ref": [], "dut": []}
    s_unit_const = torch.ones((1, 4 * 256), dtype=torch.float32, device=dev) * 0.1
    mix_proj = torch.ones((4 * 256, 0), dtype=torch.float16, device=dev)

    class _FakeAdapter:
        cfg = SimpleNamespace(core_start=12, core_end=15, num_passes=2, loop_cd_omega=0.0, t1_skip_coda=False)

        def __init__(self, key):
            self.key = key

        def get_layer_loras(self, lid, inst):
            return None

        def apply_workspace_entry_with_unit(self, inst, anchor, m_prev):
            recorded_anchors[self.key].append(anchor.clone())
            return 0.5 * (anchor + m_prev), s_unit_const

        def prepare_pass_mixers(self, inst, s_unit):
            return s_unit[:, :0]

        def apply_cross_pass_mixer_prepared(self, inst, step_idx, x, h_all):
            return x

    m_ref.loop_adapter = _FakeAdapter("ref")
    m_dut.loop_adapter = _FakeAdapter("dut")

    g = torch.Generator(device="cpu").manual_seed(555)
    steps = [
        (torch.randn((1, 1, 4, 256), generator=g).float().to(dev), [0]),
        (torch.randn((1, 1, 4, 256), generator=g).float().to(dev), [1]),
        (torch.randn((1, 1, 4, 256), generator=g).float().to(dev), [2]),  # capture
        (torch.randn((1, 1, 4, 256), generator=g).float().to(dev), [3]),  # replay
    ]

    monkeypatch.setattr(model_ls_mod, "_seg_graph_enable", False)
    ref_outs = [
        m_ref.forward_ls(x.clone(), {
            "recurrent_states": [rs_ref],
            "recurrent_slots": torch.tensor(slots, dtype=torch.int32, device=dev),
            "loop_passes": 2,
        }).clone()
        for x, slots in steps
    ]

    monkeypatch.setattr(model_ls_mod, "_seg_graph_enable", True)
    dut_outs = [
        m_dut.forward_ls(x.clone(), {
            "recurrent_states": [rs_dut],
            "recurrent_slots": torch.tensor(slots, dtype=torch.int32, device=dev),
            "loop_passes": 2,
        }).clone()
        for x, slots in steps
    ]

    assert not getattr(m_dut, "_seg_graph_failed", False)
    assert len(recorded_anchors["ref"]) == len(steps)
    for i, (ra, da) in enumerate(zip(recorded_anchors["ref"], recorded_anchors["dut"])):
        assert (ra - da).abs().max().item() < 1e-4, f"anchor mismatch at step {i}"
    for i, (ro, do) in enumerate(zip(ref_outs, dut_outs)):
        assert (ro - do).abs().max().item() < 1e-4, f"loop out mismatch at step {i}"
    m_dut._seg_graph_clear()
