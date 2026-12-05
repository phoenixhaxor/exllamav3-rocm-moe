"""Unit and ROCm GPU parity tests for 3-zone dynamic MTP and capped GDNState replay pool."""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _l2norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + eps)


def _torch_gdn_step(
    mixed_qkv: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    state_init: torch.Tensor,
    num_k_heads: int,
    num_v_heads: int,
    k_head_dim: int,
    v_head_dim: int,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Step-by-step reference GDN returning outputs and per-step states [after step 0..T-1]."""
    bsz, seqlen, _ = mixed_qkv.shape
    group = num_v_heads // num_k_heads
    k_dim = num_k_heads * k_head_dim
    v_dim = num_v_heads * v_head_dim
    scale = k_head_dim ** -0.5

    q, k, v = torch.split(mixed_qkv, [k_dim, k_dim, v_dim], dim=-1)
    q = _l2norm(q.float().view(bsz, seqlen, num_k_heads, k_head_dim))
    k = _l2norm(k.float().view(bsz, seqlen, num_k_heads, k_head_dim))
    v = v.float().view(bsz, seqlen, num_v_heads, v_head_dim)
    g_exp = g.float().exp()
    beta_f = beta.float()

    out = torch.empty((bsz, seqlen, num_v_heads, v_head_dim), dtype=torch.bfloat16, device=mixed_qkv.device)
    state = state_init.clone().float()
    snapshots: list[torch.Tensor] = []

    for t in range(seqlen):
        next_state = torch.empty_like(state)
        for bi in range(bsz):
            for vh in range(num_v_heads):
                kh = vh // group
                kv_mem = (state[bi, vh] * k[bi, t, kh].unsqueeze(-1)).sum(dim=-2)
                v_t = v[bi, t, vh] - kv_mem * g_exp[bi, t, vh]
                next_state[bi, vh] = (
                    state[bi, vh] * g_exp[bi, t, vh]
                    + k[bi, t, kh].unsqueeze(-1) * v_t.unsqueeze(-2) * beta_f[bi, t, vh]
                )
                out[bi, t, vh] = (
                    (next_state[bi, vh] * q[bi, t, kh].unsqueeze(-1)).sum(dim=-2) * scale
                ).bfloat16()
        state = next_state
        snapshots.append(state.clone())

    return out, snapshots


def test_gdn_layer_state_capped_replay_shapes_and_memory(monkeypatch):
    from exllamav3.modules import gated_delta_net as gdn_mod

    monkeypatch.setattr(gdn_mod, "_gdn_replay", True)
    monkeypatch.setenv("EXL3_GDN_REPLAY_SLOTS", "6")

    GatedDeltaNet = type("GatedDeltaNet", (), {})
    fake_mod = GatedDeltaNet()
    fake_mod.fdim_qkv = 8192
    fake_mod.conv_kernel_size = 4
    fake_mod.kda = False
    fake_mod.k_head_dim = 128
    fake_mod.v_head_dim = 128
    fake_mod.num_k_heads = 16
    fake_mod.num_v_heads = 32
    capped = gdn_mod.GDNLayerState(fake_mod, max_batch_size=15, max_history=3, cache_id=1)
    assert capped.replay_slots_cap == 6
    assert capped.recurrent_state.shape == (15, 1, 32, 128, 128)
    assert capped.replay_snap is not None
    assert capped.replay_snap.shape == (6, 32, 128, 128)
    assert capped.replay is not None
    assert capped.replay.shape[0] == 6

    monkeypatch.setenv("EXL3_GDN_REPLAY_SLOTS", "0")
    uncapped = gdn_mod.GDNLayerState(fake_mod, max_batch_size=15, max_history=3, cache_id=2)
    assert uncapped.replay_slots_cap == 0
    assert uncapped.recurrent_state.shape == (15, 2, 32, 128, 128)
    assert uncapped.replay_snap is None
    assert uncapped.replay.shape[0] == 15

    # Across 42 GDN instances (30 base + 12 Looped T=2 instances), cap=6 saves > 700 MiB
    saved_bytes_42 = 42 * (uncapped.storage_size() - capped.storage_size())
    assert saved_bytes_42 > 700 * 1024 * 1024


def _make_stub_generator(batch_size: int, replay_cap: int):
    from exllamav3.generator.generator import Generator

    gen = Generator.__new__(Generator)
    gen.num_draft_tokens = 3
    gen.mtp_lookup_min = 0
    gen.mtp_lookup_max = 0
    gen.mtp_lookup_minlen = 4
    gen.lookup_thresh = 0
    gen.lookup_stats = [0, 0, 0]
    gen.draft_calibrator = None
    gen._loop_adapter = None
    gen.staging_buffers = {}
    gen._carry_round = None
    gen._draft_conf_round = None
    gen._batch_lookup = None
    gen.draft_input_ids_pinned = torch.zeros((32, 1), dtype=torch.long)
    gen.draft_ids_pinned = torch.zeros((32, 8), dtype=torch.long)
    gen.model = SimpleNamespace(
        modules=[SimpleNamespace(device=torch.device("cpu"), prepare_for_device=lambda x, params: x)],
        loaded_tp=False,
        logit_layer_idx=-1,
    )
    gen.draft_cache = None

    observed_steps = []

    class _FakeDraftModel:
        def forward(self, input_ids, params):
            observed_steps.append(params["mtp_step_idx"])
            return torch.zeros((input_ids.shape[0], 1, 256))

        def sample_from_state(self, state, params):
            return torch.ones((state.shape[0], 1), dtype=torch.long)

    gen.draft_model = _FakeDraftModel()
    gen.cache = SimpleNamespace(
        get_all_recurrent_layers=lambda: {
            0: SimpleNamespace(replay_slots_cap=replay_cap),
        }
    )
    gen.recurrent_cache = None

    jobs = []
    for _ in range(batch_size):
        seq = SimpleNamespace(
            kv_position=16,
            block_index_tensor=torch.zeros((1, 16), dtype=torch.int32),
            sequence_ids=SimpleNamespace(torch=lambda: torch.full((1, 16), 42, dtype=torch.long)),
        )
        job = SimpleNamespace(
            sequences=[seq],
            mtp_last_hidden=torch.zeros((1, 1, 256)),
            time_first_token=1.0,
            sam=None,
            is_prefill_done=lambda: True,
            get_max_seq_len=lambda: 16,
            get_input_ids_list=lambda: [torch.tensor([[42]], dtype=torch.long)],
        )
        jobs.append(job)
    gen.active_jobs = jobs
    return gen, observed_steps


def test_3zone_dynamic_mtp_and_auto_cap(monkeypatch):
    from exllamav3.generator import generator as gen_mod

    monkeypatch.setattr(gen_mod, "_mtp_batch_min", 3)
    monkeypatch.setattr(gen_mod, "_mtp_batch_drafts", 1)
    monkeypatch.setattr(gen_mod, "_mtp_batch_off_min", 7)
    monkeypatch.setattr(gen_mod, "_mtp_coupled", False)
    monkeypatch.setattr(gen_mod, "_mtp_coupled_conf", False)
    monkeypatch.setattr(gen_mod, "_mtp_lookup_batch", False)

    # Zone 1: bsz 1..2 -> full MTP (window=3)
    for bsz in (1, 2):
        gen, steps = _make_stub_generator(bsz, replay_cap=6)
        out = gen.iterate_draftmodel_mtp_gen([])
        assert out is not None and out.shape == (32, 3)
        assert steps == [0, 1, 2]
        assert gen._carry_round is None

    # Zone 2: bsz 3..6 -> light batched MTP (window=1)
    for bsz in (3, 4, 6):
        gen, steps = _make_stub_generator(bsz, replay_cap=6)
        out = gen.iterate_draftmodel_mtp_gen([])
        assert out is not None and out.shape == (32, 1)
        assert steps == [0]
        assert gen._carry_round is None

    # Zone 3: bsz >= 7 -> MTP auto-OFF (_carry_round set, returns None)
    for bsz in (7, 15):
        gen, steps = _make_stub_generator(bsz, replay_cap=6)
        out = gen.iterate_draftmodel_mtp_gen([])
        assert out is None
        assert steps == []
        assert gen._carry_round is not None
        assert gen._carry_round.shape[0] == bsz

    # Auto-cap guard even when EXL3_MTP_BATCH_OFF_MIN=0: bsz > replay_cap -> OFF
    monkeypatch.setattr(gen_mod, "_mtp_batch_off_min", 0)
    gen, steps = _make_stub_generator(7, replay_cap=6)
    out = gen.iterate_draftmodel_mtp_gen([])
    assert out is None
    assert steps == []
    assert gen._carry_round is not None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA/ROCm GPU required")
@pytest.mark.parametrize("bsz,slots_list", [
    (1, [14]),          # tests cuda_recurrent_gated_delta_rule_kernel_128_reg (v_split=4)
    (3, [14, 9, 12]),   # tests cuda_recurrent_gated_delta_rule_kernel_128 (v_split=1)
])
def test_gpu_capped_gdn_replay_parity_and_rewind(bsz: int, slots_list: list[int]):
    from exllamav3.ext import exllamav3_ext as ext

    torch.manual_seed(42 + bsz)
    dev = torch.device("cuda:0")
    max_batch_size = 15
    cap = 6
    seqlen = 4
    nk, nv, dk, dv = 4, 8, 128, 128
    qkv_dim = (2 * nk + nv) * dk
    tok_bytes = nk * 128 * 4 + nv * 128 * 2 + nv * 8

    mixed_qkv = torch.randn((bsz, seqlen, qkv_dim), device=dev, dtype=torch.bfloat16) * 0.25
    g = -torch.rand((bsz, seqlen, nv), device=dev, dtype=torch.float32) * 0.5
    beta = torch.rand((bsz, seqlen, nv), device=dev, dtype=torch.bfloat16)

    init_full = torch.randn((max_batch_size, 2, nv, dk, dv), device=dev, dtype=torch.float32) * 0.1
    init_cap = init_full[:, :1].clone()
    slots = torch.tensor(slots_list, device=dev, dtype=torch.int32)
    replay_slots = torch.arange(bsz, device=dev, dtype=torch.int32)

    state_size = nv * dk * dv * 4

    # Reference step-by-step on selected slots
    init_selected = torch.stack([init_full[s, 0] for s in slots_list], dim=0)
    ref_out, ref_snaps = _torch_gdn_step(mixed_qkv, g, beta, init_selected, nk, nv, dk, dv)

    # Test rewind for accepted = 1..4 (reject = 3..0)
    for num_rejected in range(seqlen):
        accepted = seqlen - num_rejected  # last_history = seqlen - 1 -> accepted = seqlen - num_rejected
        st_uncap = init_full.clone()
        rep_uncap = torch.zeros((max_batch_size, seqlen, tok_bytes), device=dev, dtype=torch.uint8)
        out_uncap = torch.empty((bsz, seqlen, nv, dv), device=dev, dtype=torch.bfloat16)

        st_cap = init_cap.clone()
        snap_cap = torch.zeros((cap, nv, dk, dv), device=dev, dtype=torch.float32)
        rep_cap = torch.zeros((cap, seqlen, tok_bytes), device=dev, dtype=torch.uint8)
        out_cap = torch.empty((bsz, seqlen, nv, dv), device=dev, dtype=torch.bfloat16)

        ext.cuda_recurrent_gated_delta_rule(
            mixed_qkv, g, beta, st_uncap, out_uncap, nk, nv, dk, dv, slots, True, rep_uncap
        )
        ext.cuda_recurrent_gated_delta_rule(
            mixed_qkv, g, beta, st_cap, out_cap, nk, nv, dk, dv, slots, True,
            rep_cap, snap_cap, replay_slots,
        )
        torch.cuda.synchronize()

        assert torch.equal(out_uncap, out_cap)
        assert (out_cap.float() - ref_out.float()).abs().max().item() < 2e-2

        if num_rejected > 0:
            jobs_uncap = [
                ext.StateReplayJob(
                    st_uncap.data_ptr() + s * st_uncap.stride(0) * 4,
                    rep_uncap.data_ptr() + s * rep_uncap.stride(0),
                    accepted, nk, nv, tok_bytes, 0,
                )
                for s in slots_list
            ]
            jobs_cap = [
                ext.StateReplayJob(
                    st_cap.data_ptr() + s * st_cap.stride(0) * 4,
                    rep_cap.data_ptr() + rs * rep_cap.stride(0),
                    accepted, nk, nv, tok_bytes,
                    snap_cap.data_ptr() + rs * snap_cap.stride(0) * 4,
                )
                for s, rs in zip(slots_list, range(bsz))
            ]
            ext.batched_state_replay(jobs_uncap, 0)
            ext.batched_state_replay(jobs_cap, 0)
            torch.cuda.synchronize()

        for bi, s in enumerate(slots_list):
            max_diff = (st_cap[s, 0] - st_uncap[s, 0]).abs().max().item()
            assert max_diff == 0.0, f"slot={s}, rejected={num_rejected}: max_diff={max_diff}"
            ref_err = (st_cap[s, 0] - ref_snaps[accepted - 1][bi]).abs().max().item()
            assert ref_err < 1e-4, f"slot={s}, accepted={accepted}: ref_err={ref_err}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA/ROCm GPU required")
def test_gpu_capped_gdn_replay_mixed_subbatches_no_clobber():
    """Simulate T=1/T=2 sub-batch splitting sharing one capped replay/snap pool without clobbering."""
    from exllamav3.ext import exllamav3_ext as ext

    torch.manual_seed(99)
    dev = torch.device("cuda:0")
    max_batch_size, cap, seqlen = 15, 6, 4
    nk, nv, dk, dv = 4, 8, 128, 128
    qkv_dim = (2 * nk + nv) * dk
    tok_bytes = nk * 128 * 4 + nv * 128 * 2 + nv * 8

    # 4 active jobs with global replay_slots [0, 1, 2, 3], split into sub-batch A=[0, 2] and B=[1, 3]
    all_slots = [14, 13, 11, 8]
    mixed_qkv = torch.randn((4, seqlen, qkv_dim), device=dev, dtype=torch.bfloat16) * 0.25
    g = -torch.rand((4, seqlen, nv), device=dev, dtype=torch.float32) * 0.5
    beta = torch.rand((4, seqlen, nv), device=dev, dtype=torch.bfloat16)

    init_cap = torch.randn((max_batch_size, 1, nv, dk, dv), device=dev, dtype=torch.float32) * 0.1
    st_cap = init_cap.clone()
    snap_cap = torch.zeros((cap, nv, dk, dv), device=dev, dtype=torch.float32)
    rep_cap = torch.zeros((cap, seqlen, tok_bytes), device=dev, dtype=torch.uint8)

    # Run sub-batch A (indices 0, 2) and sub-batch B (indices 1, 3) sequentially into shared pool
    for sub in ([0, 2], [1, 3]):
        idx_t = torch.tensor(sub, dtype=torch.long, device=dev)
        slots_sub = torch.tensor([all_slots[i] for i in sub], dtype=torch.int32, device=dev)
        rslots_sub = torch.tensor(sub, dtype=torch.int32, device=dev)
        out_sub = torch.empty((len(sub), seqlen, nv, dv), device=dev, dtype=torch.bfloat16)
        ext.cuda_recurrent_gated_delta_rule(
            mixed_qkv[idx_t].contiguous(),
            g[idx_t].contiguous(),
            beta[idx_t].contiguous(),
            st_cap, out_sub, nk, nv, dk, dv,
            slots_sub, True, rep_cap, snap_cap, rslots_sub,
        )
    torch.cuda.synchronize()

    # Rewind all 4 slots to distinct accepted counts [1, 2, 3, 2]
    accepted_counts = [1, 2, 3, 2]
    jobs = [
        ext.StateReplayJob(
            st_cap.data_ptr() + s * st_cap.stride(0) * 4,
            rep_cap.data_ptr() + rs * rep_cap.stride(0),
            acc, nk, nv, tok_bytes,
            snap_cap.data_ptr() + rs * snap_cap.stride(0) * 4,
        )
        for rs, (s, acc) in enumerate(zip(all_slots, accepted_counts))
    ]
    ext.batched_state_replay(jobs, 0)
    torch.cuda.synchronize()

    init_sel = torch.stack([init_cap[s, 0] for s in all_slots], dim=0)
    _, ref_snaps = _torch_gdn_step(mixed_qkv, g, beta, init_sel, nk, nv, dk, dv)
    for bi, (s, acc) in enumerate(zip(all_slots, accepted_counts)):
        err = (st_cap[s, 0] - ref_snaps[acc - 1][bi]).abs().max().item()
        assert err < 1e-4, f"sub-batch slot={s}, r_slot={bi}, acc={acc}: err={err}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA/ROCm GPU required")
def test_gpu_capped_gdn_core_mk_high_slot():
    """Verify gdn_core_mk (via BC_GatedDeltaNetSplit.run_bszN) works with capped replay_snap on slot 14."""
    from exllamav3.ext import exllamav3_ext as ext

    torch.manual_seed(7)
    dev = torch.device("cuda:0")
    bsz, seqlen = 1, 4
    hidden = 128
    nk, nv, dk, dv = 2, 4, 128, 128
    fdim = (2 * nk + nv) * dk  # 1024
    vdim = nv * dv  # 512
    max_batch_size, cap = 15, 6
    slot = 14
    tok_bytes = nk * 128 * 4 + nv * 128 * 2 + nv * 8

    def _dummy_exl3(in_f: int, out_f: int):
        K = 4
        trellis = torch.zeros((in_f // 16, out_f // 16, 16 * K), dtype=torch.int16, device=dev)
        suh = torch.ones((in_f,), dtype=torch.half, device=dev)
        svh = torch.ones((out_f,), dtype=torch.half, device=dev)
        xh = torch.zeros((4, in_f), dtype=torch.half, device=dev)
        return ext.BC_LinearEXL3(trellis, suh, svh, K, None, False, True, xh)

    qkv_bc = _dummy_exl3(hidden, fdim)
    z_bc = _dummy_exl3(hidden, vdim)
    o_bc = _dummy_exl3(vdim, hidden)
    gn_w = torch.zeros((128,), dtype=torch.float32, device=dev)
    norm_bc = ext.BC_GatedRMSNorm(gn_w, 1e-6, 1.0, 1, False, 1)

    ba_w_t = torch.randn((2 * nv, hidden), dtype=torch.half, device=dev) * 0.05
    conv_w = torch.randn((fdim, 4), dtype=torch.bfloat16, device=dev) * 0.05
    dt_bias = torch.zeros((nv,), dtype=torch.bfloat16, device=dev)
    a_log = torch.zeros((nv,), dtype=torch.float32, device=dev)

    gdn_bc = ext.BC_GatedDeltaNetSplit(
        qkv_bc, z_bc, o_bc, ba_w_t, None, dt_bias, a_log,
        nk, nv, dk, dv, conv_w, None, norm_bc, 1.0,
    )
    gdn_bc.configure_slot(
        bsz, seqlen, True,
        torch.empty((bsz, seqlen, fdim), dtype=torch.float32, device=dev),
        torch.empty((bsz, seqlen, nv, dv), dtype=torch.float32, device=dev),
        torch.empty((bsz, seqlen, 2 * nv), dtype=torch.float32, device=dev),
        torch.empty((bsz, seqlen, nv), dtype=torch.bfloat16, device=dev),
        torch.empty((bsz, seqlen, nv), dtype=torch.float32, device=dev),
        torch.empty((bsz, fdim, seqlen), dtype=torch.bfloat16, device=dev),
        torch.empty((bsz, seqlen, fdim), dtype=torch.bfloat16, device=dev),
        torch.empty((bsz, seqlen, nv, dv), dtype=torch.bfloat16, device=dev),
        torch.empty((bsz, seqlen, vdim), dtype=torch.half, device=dev),
        torch.empty((bsz, seqlen, hidden), dtype=torch.half, device=dev),
        torch.empty((bsz, seqlen, hidden), dtype=torch.half, device=dev),
        torch.empty((bsz, seqlen, vdim), dtype=torch.half, device=dev),
    )

    conv_state = torch.zeros((max_batch_size, fdim, 8), dtype=torch.bfloat16, device=dev)
    rec_uncap = torch.randn((max_batch_size, 2, nv, dk, dv), dtype=torch.float32, device=dev) * 0.1
    rec_cap = rec_uncap[:, :1].clone()
    snap_cap = torch.zeros((cap, nv, dk, dv), dtype=torch.float32, device=dev)
    rep_uncap = torch.zeros((max_batch_size, seqlen, tok_bytes), dtype=torch.uint8, device=dev)
    rep_cap = torch.zeros((cap, seqlen, tok_bytes), dtype=torch.uint8, device=dev)

    x = torch.randn((bsz, seqlen, hidden), dtype=torch.half, device=dev) * 0.1
    y_uncap = torch.empty_like(x)
    y_cap = torch.empty_like(x)
    slots = torch.tensor([slot], dtype=torch.int32, device=dev)
    rslots = torch.tensor([0], dtype=torch.int32, device=dev)

    gdn_bc.run_bszN(x, y_uncap, conv_state.clone(), rec_uncap, slots, True, rep_uncap)
    gdn_bc.run_bszN(x, y_cap, conv_state.clone(), rec_cap, slots, True, rep_cap, snap_cap, rslots)
    torch.cuda.synchronize()

    assert torch.equal(y_uncap, y_cap)
    assert torch.equal(snap_cap[0], torch.zeros_like(snap_cap[0])) is False
    assert (rec_cap[slot, 0] - rec_uncap[slot, 0]).abs().max().item() == 0.0

    # Rewind accepted=2 tokens and confirm exact match
    ext.batched_state_replay(
        [
            ext.StateReplayJob(
                rec_uncap.data_ptr() + slot * rec_uncap.stride(0) * 4,
                rep_uncap.data_ptr() + slot * rep_uncap.stride(0),
                2, nk, nv, tok_bytes, 0,
            ),
            ext.StateReplayJob(
                rec_cap.data_ptr() + slot * rec_cap.stride(0) * 4,
                rep_cap.data_ptr(),
                2, nk, nv, tok_bytes,
                snap_cap.data_ptr(),
            ),
        ],
        0,
    )
    torch.cuda.synchronize()
    assert (rec_cap[slot, 0] - rec_uncap[slot, 0]).abs().max().item() == 0.0
