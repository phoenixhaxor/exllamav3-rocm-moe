"""
Batched reconstruct path for hot MoE experts at prefill.

Experts with more assigned rows than the fused kernel's temp-row capacity run through the
reconstruct path: dequantize the expert's matrices to fp16, run cuBLAS GEMMs. This module groups
experts (up to EXL3_MOE_RECON_BATCH per group, sorted by row count so the padding is small) and
runs each group with a fixed number of launches:

  - one pointer-table reconstruct per projection over all B matrices
  - the rows of each expert are gathered into a [B, cmax, k] slab (padding rows read a zero row
    and target a sink row of the output, so no masking is needed) and multiplied with one
    strided-batched fp16 GEMM per projection (fp32 accumulation, same as hgemm)
  - the Hadamard transforms run once per slab (had_r_128_batch: per-expert suh / svh rows
    picked from stacked [E, dim] tables, fp32 output for the down projection), which is the
    same arithmetic as the per-expert path: the rotated-basis weights are exact in fp16, only
    the activations round. EXL3_MOE_RECON_FOLDED=1 instead folds both transforms into the weights
    (reconstruct_had, the dense Linear prefill formulation): fewer launches, but the folded
    weights round to fp16, roughly doubling the relative error of the expert output
  - the activation runs over the whole slab, and one index_add_ folds the weighted results into
    the accumulator

Weights that would not fit the reconstruct scratch budget (EXL3_MOE_RECON_MB) shrink the group.
"""

from __future__ import annotations
import os
import numpy as np
import torch
from ..ext import exllamav3_ext as ext

RECON_BATCH = max(1, int(os.environ.get("EXL3_MOE_RECON_BATCH", 16)))
# Padded rows per group (B * cmax): bounds the gathered input / intermediate slabs
RECON_ROWS = max(1, int(os.environ.get("EXL3_MOE_RECON_ROWS", 16384)))
# Dequantized weight scratch budget (two live projections at a time)
RECON_MB = max(1, int(os.environ.get("EXL3_MOE_RECON_MB", 256)))
# Folded reconstruct (suh / Hadamard / svh applied to the dequantized weights, the dense
# Linear prefill formulation) vs Hadamards on the activation slabs. Default on
RECON_FOLDED = os.environ.get("EXL3_MOE_RECON_FOLDED", "1") != "0"
# Batching pays while a single expert's GEMM cannot fill the GPU: with 128x128 output tiles an
# m x n GEMM launches ceil(m/128) * ceil(n/128) blocks, and below roughly the SM count the
# strided-batched kernel wins by a wide margin. EXL3_MOE_RECON_TILES sets the budget
# (0 = batch everything); EXL3_MOE_RECON_MAX_ROWS caps rows directly
RECON_TILES = int(os.environ.get("EXL3_MOE_RECON_TILES", 64))
RECON_MAX_ROWS = int(os.environ.get("EXL3_MOE_RECON_MAX_ROWS", 0))
# Give up on adding a smaller expert to a group once padded rows would exceed this multiple of
# the real rows: a group of very uneven experts wastes GEMM work on zeros.
PAD_MAX = float(os.environ.get("EXL3_MOE_RECON_PAD", 1.1))
# Accumulation when the tier is not writing into the layer's slot scratch (the streamed CPU
# tier, and the GPU path with EXL3_MOE_FUSED_DET=0): one index_add_ per expert (bit-
# reproducible, up to B launches per group) or a single atomic index_add_ over the padded slab.
# Follows EXL3_MOE_FUSED_DET (default on = 1) unless EXL3_MOE_RECON_DET is set explicitly
DETERMINISTIC = os.environ.get("EXL3_MOE_RECON_DET", os.environ.get("EXL3_MOE_FUSED_DET", "1")) != "0"
# Down projection of the non-slot (index_add) mode in fp16, weights applied in fp32 (EXL3_MOE_RECON_DOWN_HALF=0: fp32 GEMM)
DOWN_HALF = os.environ.get("EXL3_MOE_RECON_DOWN_HALF", "1") != "0"
# Native RDNA3 fused EXL3-WMMA batched linear (zero global reconstructed weight slabs)
FUSED_BMM = os.environ.get("EXL3_RDNA3_FUSED_BMM", "1" if torch.version.hip else "0") != "0"
FUSED_BMM_MAX_M = int(os.environ.get("EXL3_RDNA3_FUSED_BMM_MAX_M", 256))


def _fused_bmm_supported(K, cb):
    mcg, mul1 = cb
    if mul1 and not mcg:
        return K in (1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 7, 8)
    if mcg and not mul1:
        return K in (2, 3, 4, 5, 6)
    return False

# act(g, u) -> a kernels; gateless relu2 rides relu_mul(u, u, a) = relu2(u)
_ACT_CALLS_GATED = {
    "silu": ext.silu_mul,
    "gelu": ext.gelu_mul,
    "swiglu_oai": ext.silu_oai_mul,
    "relu2": ext.relu2_mul,
}
_ACT_CALLS_GATELESS = {"relu2": ext.relu_mul}
# MoeCpuHost spec["activation"] indices
_ACT_IDX = {0: "silu", 1: "gelu", 2: "relu2", 3: "swiglu_oai"}


def plan_groups(experts, count_of, batch_max = None):
    """Split `experts` (ids) into groups for run_group, largest first, so each group's padding
    stays small. count_of: id -> row count."""
    batch_max = batch_max or RECON_BATCH
    order = sorted(experts, key = lambda e: -count_of(e))
    groups, cur, cmax, real = [], [], 0, 0
    for e in order:
        c = count_of(e)
        if cur:
            nb = len(cur) + 1
            if nb > batch_max or nb * cmax > RECON_ROWS or nb * cmax > PAD_MAX * (real + c):
                groups.append(cur)
                cur = []
        if not cur:
            cmax, real = c, 0
        cur.append(e)
        real += c
    if cur:
        groups.append(cur)
    return groups


def _addr_table(t, device):
    """[E] int64 device tensor of per-expert row addresses: rows of a stacked [E, dim] tensor
    or the data pointers of a list of per-expert vectors"""
    if torch.is_tensor(t):
        assert t.dim() == 2 and t.is_contiguous()
        step = t.shape[1] * t.element_size()
        return t.data_ptr() + torch.arange(t.shape[0], dtype = torch.long, device = device) * step
    return torch.tensor([x.data_ptr() for x in t], dtype = torch.long, device = device)


def _stacked(t):
    return t.contiguous() if torch.is_tensor(t) else torch.stack(list(t)).contiguous()


def batch_cap(dims_g, dims_u, dims_d):
    """Largest group the weight scratch budget allows for these projection shapes (gate and up
    are live together, down reuses the gate scratch)"""
    kg, ng = (dims_g[0], dims_g[1]) if dims_g else (0, 0)
    per = 2 * (max(kg * ng, dims_d[0] * dims_d[1]) + dims_u[0] * dims_u[1])
    return max(1, min(RECON_BATCH, (RECON_MB << 20) // per))


class BatchReconLayer:
    """Per-layer constants for the batched path: projection dims, codebook flags, activation,
    and the stacked per-expert sign vectors. Trellis pointer tables are supplied per call (they
    differ between GPU-resident and streamed experts)."""

    def __init__(self, dims_g, dims_u, dims_d, cb_g, cb_u, cb_d, activation, act_limit, device,
                 scales, folded = None, interm_fp32 = False, swizzled = False):
        # dims: (k, n, K); cb: (mcg, mul1); scales: per projection ("g", "u", "d") a pair of
        # lists of per-expert suh (k) and svh (n) half tensors, stacked here into [E, dim]
        # tables
        self.gated = dims_g is not None
        self.dims_g, self.dims_u, self.dims_d = dims_g, dims_u, dims_d
        self.cb_g, self.cb_u, self.cb_d = cb_g, cb_u, cb_d
        act = _ACT_IDX[activation] if isinstance(activation, int) else activation
        self.act_call = (_ACT_CALLS_GATED if self.gated else _ACT_CALLS_GATELESS)[act]
        self.act_limit = float(act_limit or 0.0)
        self.device = device
        self.cap = batch_cap(dims_g, dims_u, dims_d)
        if RECON_MAX_ROWS > 0:
            self.max_rows = RECON_MAX_ROWS
        elif RECON_TILES > 0:
            n_min = min(dims_u[1], dims_d[1])
            self.max_rows = max(128, (RECON_TILES * 128 * 128) // n_min)
        else:
            self.max_rows = 1 << 30
        # Static per-expert trellis pointer tables ([E] int64, device) when the experts are
        # resident: the per-group tables are then a device-side gather by expert id instead of
        # a host-built list. Streamed experts (VRAM slot addresses) pass pointers per call.
        self.ptr_tables = None
        self.folded = RECON_FOLDED if folded is None else folded
        # fp32 gate / up outputs (models whose intermediates overflow fp16, e.g. gemma4): the
        # activation kernels take fp32 in and write the fp16 activation the down GEMM consumes
        self.interm_fp32 = interm_fp32
        self.swizzled = swizzled
        # Per-expert sign vectors. Folded (default): [E] int64 address tables pointing into the
        # caller's own suh/svh tensors, no copy (expert swaps copy_ in place, so the addresses
        # stay valid; a stacked copy cost ~7.5 MiB per 512-expert layer, 180 MiB per device on
        # Qwen3.8). Unfolded: stacked [E, dim] tables for had_r_128_batch, shared when the
        # caller's tables are already stacked
        self.scales = {}
        self.scale_ptrs = {}
        for p in ("g", "u", "d") if self.gated else ("u", "d"):
            suh, svh = scales[p]
            self.scale_ptrs[p] = (_addr_table(suh, device), _addr_table(svh, device))
            if not self.folded:
                self.scales[p] = (_stacked(suh), _stacked(svh))

    def worst_case_bytes(self, assignments: int, slot_mode: bool) -> int:
        """Upper bound on one group's per-call temporaries (weight slabs, gathered input,
        gate / up slabs, activation, and the fp32 down slab unless it lands in the caller's slot
        scratch) for `assignments` routed rows in total: the autosplit loader's worst-case
        measure. Group rows are bounded by the batch cap, the row cap and the padding budget"""
        ku, nu, _ = self.dims_u
        kd, nd, _ = self.dims_d
        kg, ng = (self.dims_g[0], self.dims_g[1]) if self.gated else (0, 0)
        cmax = min(self.max_rows, assignments)
        rows = min(self.cap * cmax, RECON_ROWS, int(assignments * PAD_MAX) + cmax)
        total = 2 * self.cap * (max(kg * ng, kd * nd) + ku * nu)        # scratch1 + Wu
        total += rows * ku * 2                                           # gathered input
        idt = 4 if self.interm_fp32 else 2
        total += rows * nu * idt * (2 if self.gated else 1)              # u (+ g)
        if self.interm_fp32:
            total += rows * nu * 2                                       # fp16 activation
        if not slot_mode:
            total += rows * nd * 4                                       # down slab
        return total

    def _linear(self, x, W, p, ids, out_n, out_dtype = torch.half, out = None):
        """x: [B, cmax, k] input slab, W: [B, k, n] -> [B, cmax, n]. Unfolded: the same
        arithmetic as the per-expert path (had_r_128 with fp16 pre-scale in, fp16/fp32 post-
        scale out), with the per-expert scale rows picked from the stacked tables"""
        B, cmax, k = x.shape
        if not self.folded:
            suh, svh = self.scales[p]
            xh = torch.empty_like(x)
            ext.had_r_128_batch(x.view(B * cmax, k), xh.view(B * cmax, k), suh, None, ids, cmax, 1.0)
            x = xh
        y = out if out is not None else torch.empty((B, cmax, out_n), dtype = out_dtype, device = x.device)
        ext.hgemm_batched(x, W, y)
        if not self.folded:
            y2 = y.view(B * cmax, out_n)
            ext.had_r_128_batch(y2, y2, None, svh, ids, cmax, 1.0)
        return y

    def _fused_linear(self, x, ptrs, p, ids_d, out_n, K, cb, out_dtype = torch.half, out = None, xh = None, inplace_x = False):
        """Fused EXL3-WMMA batched linear with zero global weight slab and pointer-table Hadamards"""
        B, cmax, k = x.shape
        suh_p, svh_p = self.scale_ptrs[p]
        xh_buf = x if inplace_x else (xh if xh is not None else torch.empty_like(x))
        ext.had_r_128_batch_ptrs(
            x.view(B * cmax, k), xh_buf.view(B * cmax, k),
            suh_p.index_select(0, ids_d), None, cmax, 1.0,
        )
        y = out if out is not None else torch.empty((B, cmax, out_n), dtype = out_dtype, device = x.device)
        swz = self.swizzled and int(K) != 8
        ok = ext.exl3_rdna3_fused_bmm(xh_buf, ptrs.contiguous(), y, K, *cb, swz)
        if not ok:
            raise RuntimeError(f"exl3_rdna3_fused_bmm rejected shape {(B, cmax, k, out_n)} K={K} cb={cb}")
        y2 = y.view(B * cmax, out_n)
        ext.had_r_128_batch_ptrs(y2, y2, None, svh_p.index_select(0, ids_d), cmax, 1.0)
        return y

    def _recon(self, W, ptrs, p, ids_d, K, cb):
        ptrs = ptrs.contiguous()
        swz = self.swizzled and int(K) != 8
        if self.folded:
            # Per-matrix suh/svh addresses, gathered by expert id
            suh_p, svh_p = self.scale_ptrs[p]
            ext.reconstruct_had_batch(
                W, ptrs, suh_p.index_select(0, ids_d), svh_p.index_select(0, ids_d), K, *cb, swz)
        else:
            ext.reconstruct_batch(W, ptrs, K, *cb, swz)

    def set_static_pointers(self, ptrs_g, ptrs_u, ptrs_d):
        """Resident experts: [E] int64 device tensors of trellis addresses per projection"""
        self.ptr_tables = (ptrs_g, ptrs_u, ptrs_d)

    def run_group(
        self,
        y_ext: torch.Tensor,       # (rows + 1, k_in) half; last row zero, k_in == dims_u[0]
        out_ext: torch.Tensor,     # (rows + 1, ho) float; last row is the padding sink
        tok_ext: torch.Tensor,     # (A + 1,) long: expert-sorted token ids, trailing sentinel = rows
        w_ext: torch.Tensor,       # (A + 1,) half: matching routing weights, trailing 0
        ids: list[int],            # expert ids of the group (index into scale / pointer tables)
        starts: list[int],         # per expert: segment start in tok_ext
        counts: list[int],         # per expert: rows
        ptrs: tuple | None = None, # streamed experts: per projection (g, u, d) lists of B
                                   # trellis addresses; None = gather from set_static_pointers
        out_slab: torch.Tensor | None = None,  # (B * cmax, ho) fp32 view of the layer's slot
                                   # scratch: the down projection is written there unweighted and
                                   # nothing is accumulated here (exl3_moe_gather sums the slots)
        ks: tuple | None = None,   # optional (Kg, Ku, Kd) bitwidth override for mixed-K streamed groups
    ):
        B = len(counts)
        assert B <= self.cap
        cmax = max(counts)
        A = tok_ext.shape[0] - 1
        dev = y_ext.device
        ku, nu, Ku = self.dims_u
        kd, nd, Kd = self.dims_d
        Kg = self.dims_g[2] if self.gated else None
        if ks is not None:
            Kg, Ku, Kd = ks

        # One host->device copy per group: [ids | starts | counts | ptr_g | ptr_u | ptr_d]. The
        # source is a fresh pageable tensor: CUDA stages those immediately without waiting on
        # the stream (measured: the host returns in ~0.2 ms with 300 ms of work queued), and
        # nothing here is read back. Everything else is derived on the device.
        meta_h = np.zeros((6, B), dtype = np.int64)
        meta_h[0] = ids
        meta_h[1] = starts
        meta_h[2] = counts
        if ptrs is not None:
            for i, pl in enumerate(ptrs):
                if pl is not None:
                    meta_h[3 + i] = pl
        meta = torch.from_numpy(meta_h).to(dev, non_blocking = True)
        ids_d = meta[0]
        if ptrs is not None:
            ptr_g, ptr_u, ptr_d = meta[3], meta[4], meta[5]
        else:
            tg, tu, td = self.ptr_tables
            ptr_g = tg.index_select(0, ids_d) if tg is not None else None
            ptr_u = tu.index_select(0, ids_d)
            ptr_d = td.index_select(0, ids_d)

        # Gather index into the sorted assignment list, [B, cmax]; pads read the sentinel
        ar = torch.arange(cmax, device = dev)
        src = meta[1].unsqueeze(1) + ar.unsqueeze(0)
        src = torch.where(ar.unsqueeze(0) < meta[2].unsqueeze(1), src, A).view(-1)
        tok = tok_ext.index_select(0, src)
        w = w_ext.index_select(0, src)
        x = y_ext.index_select(0, tok).view(B, cmax, ku)

        # Gate / up. When FUSED_BMM is active for this shape & codebook, skip allocating Wu/scratch1
        # entirely and fuse EXL3 dequant directly into Wave32 WMMA register fragments.
        kg, ng = (self.dims_g[0], self.dims_g[1]) if self.gated else (0, 0)
        idt = torch.float if self.interm_fp32 else torch.half
        use_fused = (
            FUSED_BMM
            and (FUSED_BMM_MAX_M <= 0 or cmax <= FUSED_BMM_MAX_M)
            and (ku & 127) == 0 and (nu & 127) == 0 and (kd & 127) == 0 and (nd & 127) == 0
            and _fused_bmm_supported(Ku, self.cb_u)
            and (not self.gated or _fused_bmm_supported(Kg, self.cb_g))
            and _fused_bmm_supported(Kd, self.cb_d)
        )
        if use_fused:
            xh = torch.empty_like(x)
            u = self._fused_linear(x, ptr_u, "u", ids_d, nu, Ku, self.cb_u, out_dtype = idt, xh = xh)
            if self.gated:
                g = self._fused_linear(x, ptr_g, "g", ids_d, ng, Kg, self.cb_g, out_dtype = idt, xh = xh)
                g2, u2 = g.view(B * cmax, ng), u.view(B * cmax, nu)
            else:
                g2 = u2 = u.view(B * cmax, nu)
            del xh
        else:
            scratch1 = torch.empty(B * max(kg * ng, kd * nd), dtype = torch.half, device = dev)
            Wu = torch.empty((B, ku, nu), dtype = torch.half, device = dev)
            self._recon(Wu, ptr_u, "u", ids_d, Ku, self.cb_u)
            u = self._linear(x, Wu, "u", ids_d, nu, out_dtype = idt)
            del Wu
            if self.gated:
                Wg = scratch1[:B * kg * ng].view(B, kg, ng)
                self._recon(Wg, ptr_g, "g", ids_d, Kg, self.cb_g)
                g = self._linear(x, Wg, "g", ids_d, ng, out_dtype = idt)
                g2, u2 = g.view(B * cmax, ng), u.view(B * cmax, nu)
            else:
                g2 = u2 = u.view(B * cmax, nu)
        if self.interm_fp32:
            a = torch.empty((B * cmax, nu), dtype = torch.half, device = dev)
            self.act_call(g2, u2, a, self.act_limit)
            u = a.view(B, cmax, nu)
        else:
            self.act_call(g2, u2, u2, self.act_limit)      # in place into u
        if self.gated:
            del g

        # Down: fp32 output, as the per-expert DQ path (hgemm into fp32, fp32 output Hadamard)
        if not use_fused:
            Wd = scratch1[:B * kd * nd].view(B, kd, nd)
            self._recon(Wd, ptr_d, "d", ids_d, Kd, self.cb_d)
        # Slot mode: the down projection lands straight in the layer scratch, unweighted; the
        # caller's exl3_moe_gather sums each token's slots in k order (deterministic, one launch
        # per layer, no copy). Otherwise accumulate here
        if out_slab is not None:
            assert nd == out_slab.shape[1], "slot scratch width must match the down projection"
            if use_fused:
                self._fused_linear(u, ptr_d, "d", ids_d, nd, Kd, self.cb_d, out_dtype = torch.float, out = out_slab.view(B, cmax, nd), inplace_x = True)
            else:
                self._linear(u, Wd, "d", ids_d, nd, out_dtype = torch.float, out = out_slab.view(B, cmax, nd))
            return
        if DOWN_HALF and not DETERMINISTIC:
            # fp16 down output (the per-expert DQ path's precision): rocBLAS picks matrix-core kernels for the
            # half-output GEMM, not the SIMD one it uses for fp32 output (1.3-2.6x at these shapes); the routing
            # weight multiply promotes to fp32 for the accumulation
            d = (
                self._fused_linear(u, ptr_d, "d", ids_d, nd, Kd, self.cb_d, out_dtype = torch.half, inplace_x = True)
                if use_fused else
                self._linear(u, Wd, "d", ids_d, nd, out_dtype = torch.half)
            )
            d2 = d.view(B * cmax, nd)
            ho = out_ext.shape[1]
            out_ext.index_add_(0, tok, d2[:, :ho] * w.float().unsqueeze(1))
            return
        d = (
            self._fused_linear(u, ptr_d, "d", ids_d, nd, Kd, self.cb_d, out_dtype = torch.float, inplace_x = True)
            if use_fused else
            self._linear(u, Wd, "d", ids_d, nd, out_dtype = torch.float)
        )
        d2 = d.view(B * cmax, nd)
        ho = out_ext.shape[1]
        if DETERMINISTIC:
            # One index_add_ per expert (unique indices per launch, so bit-reproducible; up to B
            # launches per group). The GPU path uses slot mode instead
            d2[:, :ho].mul_(w.float().unsqueeze(1))
            for b, c in enumerate(counts):
                r0 = b * cmax
                out_ext.index_add_(0, tok[r0 : r0 + c], d2[r0 : r0 + c, :ho])
        else:
            # Single atomic index_add_ (a token appears once per expert of the group): fastest,
            # but the arrival order of the atomics makes it non-reproducible
            d2[:, :ho].mul_(w.float().unsqueeze(1))
            out_ext.index_add_(0, tok, d2[:, :ho])
