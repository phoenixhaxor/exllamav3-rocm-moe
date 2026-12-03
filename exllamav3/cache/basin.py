from __future__ import annotations

from dataclasses import dataclass
import math
import os
from typing import TYPE_CHECKING

import numpy as np
import torch
from typing_extensions import override

from ..constants import PAGE_SIZE
from .quant import CacheLayer_quant

if TYPE_CHECKING:
    from ..modules import Attention


@dataclass(frozen=True)
class BasinKVConfig:
    """Runtime configuration for BasinKV-style training-free sparse KV offloading."""

    enabled: bool = False
    min_tokens: int = 65536
    block_size: int = 16
    budget_tokens: int = 4096
    sink_tokens: int = 64
    local_tokens: int = 512
    alpha: float = 0.25
    cofetch: bool = True
    stream: bool = True
    slots: int = 8192
    prefill_dense_min: int = 17


def basin_kv_enabled() -> bool:
    """Return whether opt-in BasinKV sparse KV offloading is enabled."""
    return os.environ.get("EXL3_BASIN_KV", "0") != "0"


def basin_kv_config() -> BasinKVConfig:
    """Read BasinKV settings dynamically from environment variables."""
    block_size = int(os.environ.get("EXL3_BASIN_KV_BLOCK", 16))
    assert PAGE_SIZE % block_size == 0, f"PAGE_SIZE ({PAGE_SIZE}) must be divisible by EXL3_BASIN_KV_BLOCK ({block_size})"
    assert block_size % 4 == 0, f"EXL3_BASIN_KV_BLOCK ({block_size}) must be a multiple of 4 for KVStream"
    alpha = float(os.environ.get("EXL3_BASIN_KV_ALPHA", 0.25))
    if not math.isfinite(alpha) or not (0.0 <= alpha <= 1.0):
        raise ValueError(f"EXL3_BASIN_KV_ALPHA must be in [0.0, 1.0], got {alpha}")
    return BasinKVConfig(
        enabled=basin_kv_enabled(),
        min_tokens=int(os.environ.get("EXL3_BASIN_KV_MIN", 65536)),
        block_size=block_size,
        budget_tokens=int(os.environ.get("EXL3_BASIN_KV_BUDGET", 4096)),
        sink_tokens=int(os.environ.get("EXL3_BASIN_KV_SINK", 64)),
        local_tokens=int(os.environ.get("EXL3_BASIN_KV_LOCAL", 512)),
        alpha=alpha,
        cofetch=os.environ.get("EXL3_BASIN_KV_COFETCH", "1") != "0",
        stream=os.environ.get("EXL3_BASIN_KV_STREAM", "1") != "0",
        slots=int(os.environ.get("EXL3_BASIN_KV_SLOTS", 8192)),
        prefill_dense_min=int(os.environ.get("EXL3_BASIN_KV_PREFILL_DENSE_MIN", 17)),
    )


def _quantize_bound(x: torch.Tensor, round_fn) -> tuple[torch.Tensor, torch.Tensor]:
    xf = x.float()
    # Small upward margin keeps |x / scale| below 127 so floor/ceil never clip bounds.
    scale = (xf.abs().amax(dim=-1, keepdim=True) * ((1.0 + 2.0 ** -20) / 127.0)).clamp(min=1e-30)
    q = round_fn(xf / scale).clamp_(-127, 127).to(torch.int8)
    return q, scale


def quantize_quest_int8(
    k_min: torch.Tensor,
    k_max: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Conservatively quantize Quest block min/max vectors to INT8 with FP32 scales.

    Guarantees dequant(q_min, s_min) <= k_min and dequant(q_max, s_max) >= k_max per
    channel (up to FP32 rounding) without clipping.
    """
    q_min, s_min = _quantize_bound(k_min, torch.floor)
    q_max, s_max = _quantize_bound(k_max, torch.ceil)
    return q_min, s_min, q_max, s_max


def dequantize_quest_int8(q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Dequantize an INT8 Quest summary tensor using its FP32 per-vector scale."""
    return q.float() * scale.float()


@torch.no_grad()
def propagate_successor_scores(scores: torch.Tensor) -> torch.Tensor:
    """Propagate each eligible block's score strictly one hop to block `b + 1`.

    Preserves priority of block `b` via `nextafter(score[b], -inf)` and never activates
    `-inf` or `NaN` blocks.
    """
    if scores.ndim < 1 or scores.shape[-1] <= 1:
        return scores
    prev = scores[..., :-1]
    cur = scores[..., 1:]
    valid_both = torch.isfinite(prev) & torch.isfinite(cur)
    neg_inf = torch.full((), float("-inf"), dtype=scores.dtype, device=scores.device)
    prop = torch.nextafter(prev, neg_inf)
    out = scores.clone()
    out[..., 1:] = torch.where(valid_both, torch.maximum(cur, prop), cur)
    return out


class BasinIndexer:
    """Training-free Quest INT8 (partial-RoPE shrunk box) block indexer + co-fetch selector."""

    def __init__(self, cfg: BasinKVConfig):
        self.cfg = cfg
        self.block_size = cfg.block_size
        self.sink_blocks = max(0, cfg.sink_tokens // self.block_size)
        self.local_blocks = max(1, (cfg.local_tokens + self.block_size - 1) // self.block_size)
        min_budget = max(self.block_size, (self.sink_blocks + self.local_blocks) * self.block_size)
        budget_blocks = max(
            (max(cfg.budget_tokens, min_budget) + self.block_size - 1) // self.block_size,
            self.sink_blocks + self.local_blocks,
        )
        self.budget_blocks = budget_blocks
        self.budget_tokens = budget_blocks * self.block_size
        align = max(32, self.block_size)
        self.k_pad = ((self.budget_tokens + align - 1) // align) * align
        self.alpha = cfg.alpha
        self.cofetch = cfg.cofetch

    def sparse_threshold(self) -> int:
        """Maximum context length where dense attention reads <= budget_tokens."""
        return self.budget_tokens

    def _gather_seq_blocks(
        self,
        bt_row: torch.Tensor,
        logical_blks: torch.Tensor,
        bpp: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B = self.block_size
        pages = bt_row.index_select(0, (logical_blks * B) // PAGE_SIZE)
        blk_in_page = logical_blks % bpp
        return pages, blk_in_page

    @torch.no_grad()
    def update_planes(
        self,
        layer,
        k: torch.Tensor,
        block_table: torch.Tensor,
        cache_seqlens_cpu: torch.Tensor,
    ) -> None:
        """Update conservative INT8 min/max Quest summaries for newly appended K tokens."""
        bsz, seqlen = k.shape[:2]
        if seqlen == 0:
            return
        B = self.block_size
        bpp = layer.basin_bpp
        dev = layer.k_min_q.device
        bt = block_table.to(device=dev, dtype=torch.long)

        for b in range(bsz):
            pos0 = int(cache_seqlens_cpu[b].item())
            end = pos0 + seqlen
            k_b = k[b].to(device=dev)
            bt_row = bt[b]
            cursor = pos0

            # 1. Merge into an existing partial block when pos0 is not block-aligned.
            if pos0 % B != 0:
                lead_end = min(end, ((pos0 // B) + 1) * B)
                n_lead = lead_end - pos0
                blk_idx = pos0 // B
                p = bt_row[(blk_idx * B) // PAGE_SIZE]
                bip = blk_idx % bpp

                k_slice = k_b[:n_lead].float()
                s_mn = k_slice.amin(dim=0)
                s_mx = k_slice.amax(dim=0)
                prev_mn = dequantize_quest_int8(layer.k_min_q[p, bip], layer.k_min_s[p, bip])
                prev_mx = dequantize_quest_int8(layer.k_max_q[p, bip], layer.k_max_s[p, bip])
                q_mn, sc_mn, q_mx, sc_mx = quantize_quest_int8(
                    torch.minimum(prev_mn, s_mn),
                    torch.maximum(prev_mx, s_mx),
                )
                layer.k_min_q[p, bip] = q_mn
                layer.k_min_s[p, bip] = sc_mn
                layer.k_max_q[p, bip] = q_mx
                layer.k_max_s[p, bip] = sc_mx
                cursor = lead_end

            if cursor >= end:
                continue

            # 2. Write all complete B-token blocks starting at cursor (overwriting stale data).
            rem = end - cursor
            n_full = rem // B
            if n_full > 0:
                off = cursor - pos0
                k_full = k_b[off : off + n_full * B].float().view(n_full, B, k.shape[2], k.shape[3])
                q_mn, sc_mn, q_mx, sc_mx = quantize_quest_int8(k_full.amin(dim=1), k_full.amax(dim=1))
                first_blk = cursor // B
                blks = torch.arange(first_blk, first_blk + n_full, device=dev, dtype=torch.long)
                pages, bips = self._gather_seq_blocks(bt_row, blks, bpp)
                layer.k_min_q[pages, bips] = q_mn
                layer.k_min_s[pages, bips] = sc_mn
                layer.k_max_q[pages, bips] = q_mx
                layer.k_max_s[pages, bips] = sc_mx
                cursor += n_full * B

            # 3. Write trailing partial block starting cleanly at block offset 0.
            if cursor < end:
                off = cursor - pos0
                blk_idx = cursor // B
                p = bt_row[(blk_idx * B) // PAGE_SIZE]
                bip = blk_idx % bpp
                k_tail = k_b[off:].float()
                q_mn, sc_mn, q_mx, sc_mx = quantize_quest_int8(k_tail.amin(dim=0), k_tail.amax(dim=0))
                layer.k_min_q[p, bip] = q_mn
                layer.k_min_s[p, bip] = sc_mn
                layer.k_max_q[p, bip] = q_mx
                layer.k_max_s[p, bip] = sc_mx

    @torch.no_grad()
    def _score_candidate_blocks(
        self,
        layer,
        q_seq: torch.Tensor,
        bt_row: torch.Tensor,
        cand_start: int,
        cand_end: int,
        score_chunk_blocks: int,
    ) -> torch.Tensor:
        """Compute Shrunk-Box Quest scores over logical blocks [cand_start, cand_end)."""
        seq, h_q, d = q_seq.shape
        h_kv = layer.k_min_q.shape[2]
        g = h_q // h_kv
        bpp = layer.basin_bpp
        dev = q_seq.device

        # Group queries into (H_kv, seq * G, D) so decode, GQA, and MTP verify share one scoring op.
        q_f = q_seq.float().view(seq, h_kv, g, d).permute(1, 0, 2, 3).reshape(h_kv, seq * g, d)
        q_abs = q_f.abs()
        q_hi = 0.5 * (q_f + self.alpha * q_abs)
        q_lo = 0.5 * (q_f - self.alpha * q_abs)

        chunks = []
        for c0 in range(cand_start, cand_end, score_chunk_blocks):
            c1 = min(c0 + score_chunk_blocks, cand_end)
            blks = torch.arange(c0, c1, device=dev, dtype=torch.long)
            pages, bips = self._gather_seq_blocks(bt_row, blks, bpp)

            # Gather INT8 summaries -> (H_kv, C, D) in FP32
            kmn = dequantize_quest_int8(
                layer.k_min_q[pages, bips],
                layer.k_min_s[pages, bips],
            ).permute(1, 0, 2)
            kmx = dequantize_quest_int8(
                layer.k_max_q[pages, bips],
                layer.k_max_s[pages, bips],
            ).permute(1, 0, 2)

            sc = torch.bmm(q_hi, kmx.transpose(1, 2))
            sc.add_(torch.bmm(q_lo, kmn.transpose(1, 2)))
            # Max across GQA/MTP query rows, then max across KV heads to match shared-slot KVStream rows.
            chunks.append(sc.amax(dim=1).amax(dim=0))

        return torch.cat(chunks, dim=0) if len(chunks) > 1 else chunks[0]

    @torch.no_grad()
    def select_indices_paged(
        self,
        layer,
        q: torch.Tensor,
        block_table: torch.Tensor,
        cache_seqlens_cpu: torch.Tensor,
        score_chunk_blocks: int = 4096,
    ) -> torch.Tensor:
        """Select causal, disjoint cache token positions `(bsz * seq, K_pad)` int32 (-1 padded)."""
        bsz, seq = q.shape[:2]
        B = self.block_size
        dev = q.device
        bt = block_table.to(device=dev, dtype=torch.long)
        out = torch.full((bsz, seq, self.k_pad), -1, dtype=torch.int32, device=dev)
        blk_offsets = torch.arange(B, device=dev, dtype=torch.int32)
        seq_offsets = torch.arange(seq, device=dev, dtype=torch.int32).unsqueeze(1)

        for b in range(bsz):
            pos0 = int(cache_seqlens_cpu[b].item())
            end_pos = pos0 + seq
            if end_pos <= 0:
                continue

            n_total_blks = (end_pos + B - 1) // B
            sink_end = min(self.sink_blocks, n_total_blks)
            local_start = max(sink_end, n_total_blks - self.local_blocks)
            n_cand = local_start - sink_end
            k_sel = max(0, self.budget_blocks - sink_end - (n_total_blks - local_start))

            parts = []
            if sink_end > 0:
                parts.append(torch.arange(0, sink_end, device=dev, dtype=torch.long))
            if n_cand > 0 and k_sel > 0:
                if n_cand <= k_sel:
                    parts.append(torch.arange(sink_end, local_start, device=dev, dtype=torch.long))
                else:
                    cand_scores = self._score_candidate_blocks(
                        layer, q[b], bt[b], sink_end, local_start, score_chunk_blocks
                    )
                    if self.cofetch:
                        cand_scores = propagate_successor_scores(cand_scores)
                    top_idx = torch.topk(cand_scores, k=k_sel, dim=0, largest=True, sorted=False).indices
                    mid_blks = (top_idx + sink_end).sort().values
                    parts.append(mid_blks)
            if local_start < n_total_blks:
                parts.append(torch.arange(local_start, n_total_blks, device=dev, dtype=torch.long))

            if not parts:
                continue
            sel_blks = torch.cat(parts, dim=0) if len(parts) > 1 else parts[0]
            tok = (sel_blks.to(torch.int32).unsqueeze(1) * B + blk_offsets.unsqueeze(0)).reshape(1, -1)
            qpos = pos0 + seq_offsets  # (seq, 1)
            tok_rows = torch.where(tok <= qpos, tok, -1)
            n_toks = min(tok.shape[1], self.k_pad)
            out[b, :, :n_toks] = tok_rows[:, :n_toks]

        return out.view(bsz * seq, self.k_pad).contiguous()

    def dense_indices(
        self,
        bsz: int,
        seq: int,
        cache_seqlens_cpu: torch.Tensor,
        device: torch.device,
    ) -> torch.Tensor:
        """Build exact dense causal index matrix when total context fits within budget."""
        max_end = int(cache_seqlens_cpu.max().item()) + seq
        k_pad = max(32, ((max_end + 31) // 32) * 32)
        pos = cache_seqlens_cpu.to(device=device, dtype=torch.int32).view(bsz, 1) + \
            torch.arange(seq, device=device, dtype=torch.int32).view(1, seq)
        ar = torch.arange(k_pad, device=device, dtype=torch.int32).view(1, -1)
        return torch.where(ar <= pos.view(-1, 1), ar, -1).contiguous()

    def sparse_attend(
        self,
        layer,
        attn: Attention,
        q: torch.Tensor,
        block_table: torch.Tensor,
        cache_seqlens_cpu: torch.Tensor,
        dense: bool = False,
    ) -> torch.Tensor:
        """Run gathered GQA attention over BasinKV-selected positions (streamed or resident)."""
        from ..modules.attention_fn.qsa_triton import qsa_sparse_attend_rows

        bsz, seq = q.shape[:2]
        if dense:
            indices = self.dense_indices(bsz, seq, cache_seqlens_cpu, q.device)
        else:
            indices = self.select_indices_paged(layer, q, block_table, cache_seqlens_cpu)

        R = bsz * seq
        q_rows = q.reshape(R, attn.num_q_heads, attn.head_dim).contiguous()
        qk, sk, qv, sv, kb, vb = layer.get_qkv()

        kvs = getattr(layer, "kv_stream", None)
        if kvs is not None:
            bt_rows = None
            if kvs.slot_fits(bsz, indices.shape[1]):
                rows = kvs.resolve(indices, block_table, seq)
                o = qsa_sparse_attend_rows(
                    q_rows, kvs.s_qk, kvs.s_qv, rows, attn.sm_scale,
                    qc=(kvs.s_sk, kvs.s_sv, kb, vb), n_kv_heads=attn.num_kv_heads,
                )
            else:
                if getattr(kvs, "compact_stage", False):
                    (st_qk, st_qv, st_sk, st_sv), bt_st = kvs.stage_compact(block_table, cache_seqlens_cpu, seq)
                else:
                    st_qk, st_qv, st_sk, st_sv = kvs.stage(block_table, cache_seqlens_cpu, seq)
                    bt_st = block_table
                bt_rows_st = bt_st.int().unsqueeze(1).expand(bsz, seq, -1).reshape(R, -1).contiguous()
                o = qsa_sparse_attend_rows(
                    q_rows, st_qk, st_qv, indices, attn.sm_scale,
                    block_table=bt_rows_st, page_size=st_qk.shape[1],
                    qc=(st_sk, st_sv, kb, vb), n_kv_heads=attn.num_kv_heads,
                )
                if not getattr(kvs, "compact_stage", False):
                    bt_rows = bt_rows_st
            if kvs.verify:
                if bt_rows is None:
                    bt_rows = block_table.int().unsqueeze(1).expand(bsz, seq, -1).reshape(R, -1).contiguous()
                o_ref = qsa_sparse_attend_rows(
                    q_rows, qk, qv, indices, attn.sm_scale,
                    block_table=bt_rows, page_size=qk.shape[1],
                    qc=(sk, sv, kb, vb), n_kv_heads=attn.num_kv_heads,
                )
                kvs.verify_result(o, o_ref, R)
            return o.view(bsz, seq, attn.num_q_heads, attn.head_dim)

        bt_rows = block_table.int().unsqueeze(1).expand(bsz, seq, -1).reshape(R, -1).contiguous()
        o = qsa_sparse_attend_rows(
            q_rows, qk, qv, indices, attn.sm_scale,
            block_table=bt_rows, page_size=qk.shape[1],
            qc=(sk, sv, kb, vb), n_kv_heads=attn.num_kv_heads,
        )
        return o.view(bsz, seq, attn.num_q_heads, attn.head_dim)


class BasinPlanes:
    """Mixin adding Quest INT8 min/max block-index planes to a quantized cache layer."""

    def _init_basin_planes(self, attention: Attention | None, max_num_tokens: int, cfg: BasinKVConfig):
        self.basin_cfg = cfg
        self.indexer = BasinIndexer(cfg)
        self.basin_block_size = cfg.block_size
        self.basin_bpp = PAGE_SIZE // cfg.block_size
        num_pages = max_num_tokens // PAGE_SIZE
        if attention is not None:
            h_kv = attention.num_kv_heads
            d = attention.head_dim
            self.k_idx_shape = (num_pages, self.basin_bpp, h_kv, d)
            self.k_scale_shape = (num_pages, self.basin_bpp, h_kv, 1)
        else:
            self.k_idx_shape = None
            self.k_scale_shape = None
        self.k_min_q = None
        self.k_min_s = None
        self.k_max_q = None
        self.k_max_s = None

    def alloc_planes(self, device: torch.device):
        if self.k_idx_shape is None:
            return
        self.k_min_q = torch.zeros(self.k_idx_shape, dtype=torch.int8, device=device)
        self.k_max_q = torch.zeros(self.k_idx_shape, dtype=torch.int8, device=device)
        self.k_min_s = torch.ones(self.k_scale_shape, dtype=torch.float32, device=device)
        self.k_max_s = torch.ones(self.k_scale_shape, dtype=torch.float32, device=device)

    def free_planes(self):
        self.k_min_q = None
        self.k_min_s = None
        self.k_max_q = None
        self.k_max_s = None

    def copy_basin_page(self, source: BasinPlanes, from_page: int, to_page: int, num_tokens: int):
        if self.k_min_q is None:
            return
        nb = (num_tokens + self.basin_block_size - 1) // self.basin_block_size
        self.k_min_q[to_page, :nb].copy_(source.k_min_q[from_page, :nb], non_blocking=True)
        self.k_min_s[to_page, :nb].copy_(source.k_min_s[from_page, :nb], non_blocking=True)
        self.k_max_q[to_page, :nb].copy_(source.k_max_q[from_page, :nb], non_blocking=True)
        self.k_max_s[to_page, :nb].copy_(source.k_max_s[from_page, :nb], non_blocking=True)

    def planes_tensors(self):
        return [self.k_min_q, self.k_min_s, self.k_max_q, self.k_max_s]

    def planes_storage_size(self) -> int:
        if self.k_idx_shape is None:
            return 0
        return (
            2 * int(np.prod(self.k_idx_shape)) * torch.int8.itemsize +
            2 * int(np.prod(self.k_scale_shape)) * torch.float32.itemsize
        )


class CacheLayer_basin_quant(BasinPlanes, CacheLayer_quant):
    """Quantized KV cache layer with Quest INT8 block-index planes and optional KVStream host offload."""

    def __init__(
        self,
        config,
        attention: Attention,
        cache_id: int,
        max_num_tokens: int,
        k_bits: int,
        v_bits: int,
        compand_a: float = 0.0,
    ):
        super().__init__(config, attention, cache_id, max_num_tokens, k_bits, v_bits, compand_a)
        self._init_basin_planes(attention, max_num_tokens, basin_kv_config())
        self.kv_stream = None

    @override
    def alloc(self, device: torch.device):
        cfg = self.basin_cfg
        stream_active = (
            cfg.stream
            and self.shape is not None
            and self.compand_a == 0.0
            and self.max_num_tokens >= cfg.min_tokens
        )
        if not stream_active:
            super().alloc(device)
            self.kv_stream = None
            self.alloc_planes(device)
            return

        from exllamav3.ext import exllamav3_ext as ext
        from .kv_stream import KVStream

        self.device = device
        di = torch.device(device).index
        self.qk = ext.kv_host_alloc(list(self.qshape_k), torch.int, di)
        self.qv = ext.kv_host_alloc(list(self.qshape_v), torch.int, di)
        self.sk = ext.kv_host_alloc(list(self.qshape_s), torch.half, di)
        self.sv = ext.kv_host_alloc(list(self.qshape_s), torch.half, di)
        self.kv_stream = KVStream(self, device, n_slots=cfg.slots)
        self.alloc_planes(device)

    @override
    def free(self):
        super().free()
        self.free_planes()
        self.kv_stream = None

    @override
    def update_kv_direct(self, cache_seqlens, block_table, k, v, length):
        super().update_kv_direct(cache_seqlens, block_table, k, v, length)
        if self.kv_stream is not None:
            self.kv_stream.invalidate(cache_seqlens, block_table, length)

    @override
    def update_kv(self, cache_seqlens, block_table, k, v, length):
        super().update_kv(cache_seqlens, block_table, k, v, length)
        if self.kv_stream is not None:
            self.kv_stream.invalidate(cache_seqlens, block_table, length)

    @override
    def copy_page(self, source: CacheLayer_basin_quant, from_page: int, to_page: int, num_tokens: int):
        super().copy_page(source, from_page, to_page, num_tokens)
        self.copy_basin_page(source, from_page, to_page, num_tokens)
        if self.kv_stream is not None:
            self.kv_stream.invalidate_page(to_page)

    @override
    def get_tensors(self):
        return super().get_tensors() + self.planes_tensors()

    def _will_stream(self) -> bool:
        if self.kv_stream is not None:
            return True
        cfg = self.basin_cfg
        return (
            cfg.stream
            and self.shape is not None
            and self.compand_a == 0.0
            and self.max_num_tokens >= cfg.min_tokens
        )

    def _stream_slot_vram_size(self) -> int:
        from .kv_stream import BLOCK_TOKENS

        if not self.qshape_k:
            return 0
        ns = self.basin_cfg.slots
        rows = ns * BLOCK_TOKENS
        num_blocks = self.qshape_k[0] * (PAGE_SIZE // BLOCK_TOKENS)
        return (
            rows * self.qshape_k[2] * torch.int.itemsize +
            rows * self.qshape_v[2] * torch.int.itemsize +
            2 * rows * self.qshape_s[2] * torch.half.itemsize +
            num_blocks * torch.int.itemsize
        )

    @override
    def storage_size(self):
        if self.kv_stream is not None:
            vram_bytes = sum(t.numel() * t.element_size() for t in self.kv_stream.vram_tensors())
            return vram_bytes + self.planes_storage_size()
        if self._will_stream():
            return self._stream_slot_vram_size() + self.planes_storage_size()
        return super().storage_size() + self.planes_storage_size()

    @override
    def overhead_size(self):
        if self._will_stream():
            return max(super().overhead_size(), super().storage_size())
        return super().overhead_size()

    @override
    def tp_export(self, plan):
        return {
            "cls": CacheLayer_basin_quant,
            "args": {
                "cache_id": self.cache_id,
                "max_num_tokens": self.max_num_tokens,
                "k_bits": self.k_bits,
                "v_bits": self.v_bits,
            },
        }
