from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn

if TYPE_CHECKING:
    from ..model.config import Config
    from ..model.model import Model


_CORE_SUBMOD_NAMES = (
    "linear_attn.in_proj_qkv",
    "linear_attn.in_proj_z",
    "linear_attn.in_proj_b",
    "linear_attn.in_proj_a",
    "linear_attn.out_proj",
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate",
    "mlp.shared_expert.gate_proj",
    "mlp.shared_expert.up_proj",
    "mlp.shared_expert.down_proj",
)

_INTERNAL_PACK_KEYS = (
    "_gdn_qkvz_pack",
    "_attn_qkv_pack",
    "_se_gu_pack",
)

_triton_mod = None
_triton_checked = False
_triton_kernels: dict[str, Any] = {}


def _get_triton():
    global _triton_mod, _triton_checked
    if not _triton_checked:
        _triton_checked = True
        if os.environ.get("EXL3_LOOP_TRITON", "1") != "0":
            try:
                import triton
                import triton.language as tl
                _triton_mod = (triton, tl)
            except Exception:
                _triton_mod = None
    return _triton_mod


def _triton_stream_unit_rms(
    sf: torch.Tensor,
    af: torch.Tensor,
    hc_count: int,
    stream_dim: int,
    eps: float = 1e-6,
    out_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute unit-RMS normalized 4-stream vectors packed into ua_cat (R, 2*H*D) and rms_a (R, H)."""
    R = sf.shape[0]
    hc_hidden = hc_count * stream_dim
    target_dtype = out_dtype if out_dtype is not None else sf.dtype
    ua_cat = torch.empty((R, 2 * hc_hidden), dtype = target_dtype, device = sf.device)
    rms_a = torch.empty((R, hc_count), dtype = torch.float32, device = sf.device)

    tr = _get_triton()
    if tr is None or not sf.is_cuda:
        sf_g = sf.float().reshape(R, hc_count, stream_dim)
        af_g = af.float().reshape(R, hc_count, stream_dim)
        rrms_s = torch.rsqrt(torch.mean(sf_g * sf_g, dim = -1, keepdim = True) + eps)
        ms_a = torch.mean(af_g * af_g, dim = -1, keepdim = True) + eps
        ua_cat[:, :hc_hidden].copy_((sf_g * rrms_s).to(target_dtype).reshape(R, hc_hidden))
        ua_cat[:, hc_hidden:].copy_((af_g * torch.rsqrt(ms_a)).to(target_dtype).reshape(R, hc_hidden))
        rms_a.copy_(torch.sqrt(ms_a).squeeze(-1))
        return ua_cat, rms_a

    triton, tl = tr
    if "stream_unit_rms" not in _triton_kernels:
        @triton.jit
        def _k_stream_unit_rms(
            sf_ptr, af_ptr, ua_ptr, rmsa_ptr,
            H: tl.constexpr, D: tl.constexpr, eps: tl.constexpr, BLOCK: tl.constexpr,
        ):
            r = tl.program_id(0)
            h = tl.program_id(1)
            row_off = (r * H + h) * D
            sum_s = tl.zeros((BLOCK,), dtype = tl.float32)
            sum_a = tl.zeros((BLOCK,), dtype = tl.float32)
            for off in range(0, D, BLOCK):
                cols = off + tl.arange(0, BLOCK)
                m = cols < D
                sv = tl.load(sf_ptr + row_off + cols, mask = m, other = 0.0).to(tl.float32)
                av = tl.load(af_ptr + row_off + cols, mask = m, other = 0.0).to(tl.float32)
                sum_s += sv * sv
                sum_a += av * av
            ms_s = tl.sum(sum_s, axis = 0) / D + eps
            ms_a = tl.sum(sum_a, axis = 0) / D + eps
            rrms_s = tl.rsqrt(ms_s)
            rrms_a = tl.rsqrt(ms_a)
            tl.store(rmsa_ptr + r * H + h, tl.sqrt(ms_a))
            s_out_base = r * (2 * H * D) + h * D
            a_out_base = s_out_base + H * D
            for off in range(0, D, BLOCK):
                cols = off + tl.arange(0, BLOCK)
                m = cols < D
                sv = tl.load(sf_ptr + row_off + cols, mask = m, other = 0.0).to(tl.float32)
                av = tl.load(af_ptr + row_off + cols, mask = m, other = 0.0).to(tl.float32)
                tl.store(ua_ptr + s_out_base + cols, (sv * rrms_s).to(ua_ptr.dtype.element_ty), mask = m)
                tl.store(ua_ptr + a_out_base + cols, (av * rrms_a).to(ua_ptr.dtype.element_ty), mask = m)

        _triton_kernels["stream_unit_rms"] = _k_stream_unit_rms

    BLOCK = min(1024, triton.next_power_of_2(max(32, stream_dim)))
    _triton_kernels["stream_unit_rms"][(R, hc_count)](
        sf, af, ua_cat, rms_a, hc_count, stream_dim, eps, BLOCK = BLOCK, num_warps = 8 if BLOCK >= 512 else 4,
    )
    return ua_cat, rms_a


def _triton_workspace_epilogue(
    af: torch.Tensor,
    s_unit: torch.Tensor,
    rms_a: torch.Tensor,
    delta: torch.Tensor,
    one_minus_gs: torch.Tensor,
    gs_norm_s: torch.Tensor,
    gm_eff: torch.Tensor,
    hc_count: int,
    stream_dim: int,
) -> torch.Tensor:
    """Compute af * (1 - gs) + (gs * norm_s) * s_unit * rms_a + gm * delta in FP32 and store in af.dtype."""
    R = af.shape[0]
    tr = _get_triton()
    if tr is None or not af.is_cuda:
        ra = rms_a.unsqueeze(-1).expand(R, hc_count, stream_dim).reshape(R, hc_count * stream_dim)
        res = af.float() * one_minus_gs + (gs_norm_s * s_unit.float()) * ra + gm_eff * delta.float()
        return res.to(af.dtype)

    triton, tl = tr
    out = torch.empty_like(af)
    if "ws_epilogue" not in _triton_kernels:
        @triton.jit
        def _k_ws_epilogue(
            af_ptr, su_ptr, rmsa_ptr, delta_ptr, omg_ptr, gns_ptr, gm_ptr, out_ptr,
            H: tl.constexpr, D: tl.constexpr, BLOCK: tl.constexpr,
        ):
            r = tl.program_id(0)
            h = tl.program_id(1)
            c = tl.program_id(2)
            cols = c * BLOCK + tl.arange(0, BLOCK)
            m = cols < D
            hd_off = h * D + cols
            row_off = r * (H * D) + hd_off
            su_off = r * (2 * H * D) + hd_off
            ra = tl.load(rmsa_ptr + r * H + h)
            av = tl.load(af_ptr + row_off, mask = m, other = 0.0).to(tl.float32)
            su = tl.load(su_ptr + su_off, mask = m, other = 0.0).to(tl.float32)
            dv = tl.load(delta_ptr + row_off, mask = m, other = 0.0).to(tl.float32)
            omg = tl.load(omg_ptr + hd_off, mask = m, other = 0.0)
            gns = tl.load(gns_ptr + hd_off, mask = m, other = 0.0)
            gm = tl.load(gm_ptr + hd_off, mask = m, other = 0.0)
            res = av * omg + (gns * su) * ra + gm * dv
            tl.store(out_ptr + row_off, res.to(out_ptr.dtype.element_ty), mask = m)

        _triton_kernels["ws_epilogue"] = _k_ws_epilogue

    BLOCK = min(512, triton.next_power_of_2(max(32, stream_dim)))
    _triton_kernels["ws_epilogue"][(R, hc_count, triton.cdiv(stream_dim, BLOCK))](
        af, s_unit, rms_a, delta, one_minus_gs, gs_norm_s, gm_eff, out,
        hc_count, stream_dim, BLOCK = BLOCK, num_warps = 4,
    )
    return out


def _triton_scale_add(
    x: torch.Tensor,
    scale_x: torch.Tensor,
    g_eff: torch.Tensor,
    delta: torch.Tensor,
) -> torch.Tensor:
    """Compute x * scale_x + g_eff * delta in FP32 and store in x.dtype for CrossPassMixer."""
    tr = _get_triton()
    if tr is None or not x.is_cuda:
        return (x.float() * scale_x + g_eff * delta.float()).to(x.dtype)

    triton, tl = tr
    R, D = x.shape
    out = torch.empty_like(x)
    if "scale_add" not in _triton_kernels:
        @triton.jit
        def _k_scale_add(x_ptr, s_ptr, g_ptr, d_ptr, out_ptr, D: tl.constexpr, BLOCK: tl.constexpr):
            r = tl.program_id(0)
            c = tl.program_id(1)
            cols = c * BLOCK + tl.arange(0, BLOCK)
            m = cols < D
            off = r * D + cols
            xv = tl.load(x_ptr + off, mask = m, other = 0.0).to(tl.float32)
            sv = tl.load(s_ptr + cols, mask = m, other = 0.0)
            gv = tl.load(g_ptr + cols, mask = m, other = 0.0)
            dv = tl.load(d_ptr + off, mask = m, other = 0.0).to(tl.float32)
            res = xv * sv + gv * dv
            tl.store(out_ptr + off, res.to(out_ptr.dtype.element_ty), mask = m)

        _triton_kernels["scale_add"] = _k_scale_add

    BLOCK = min(1024, triton.next_power_of_2(max(32, D)))
    _triton_kernels["scale_add"][(R, triton.cdiv(D, BLOCK))](
        x, scale_x, g_eff, delta, out, D, BLOCK = BLOCK, num_warps = 8 if BLOCK >= 512 else 4,
    )
    return out


def _triton_loop_cd_hidden(
    m_cur: torch.Tensor,
    m_ref: torch.Tensor,
    omega: float,
    *,
    rms_match: bool = True,
    outlier_rms_thresh: float = 8.0,
    delta_min: float = 0.0,
    delta_max: float = 0.0,
    row_omega_scale: torch.Tensor | None = None,
    rms_mode: str = "global",
    hc_count: int = 4,
    eps: float = 1e-6,
) -> torch.Tensor | None:
    """Fused single-launch Triton kernel for ratio-preserving & trust-region LoopCD-Hidden."""
    tr = _get_triton()
    if tr is None or not m_cur.is_cuda:
        return None

    orig_shape = m_cur.shape
    base_seq = 1 if len(orig_shape) == 2 else int(orig_shape[1])
    if rms_mode == "per_stream":
        hc = int(orig_shape[2]) if len(orig_shape) == 4 else int(hc_count)
        D_stream = int(orig_shape[3]) if len(orig_shape) == 4 else (int(orig_shape[-1]) // hc)
        seq_len = base_seq * hc
        m_2d = m_cur.reshape(-1, D_stream)
        r_2d = m_ref.reshape(-1, D_stream)
    elif len(orig_shape) == 4:
        seq_len = base_seq
        m_2d = m_cur.reshape(orig_shape[0] * orig_shape[1], orig_shape[2] * orig_shape[3])
        r_2d = m_ref.reshape(orig_shape[0] * orig_shape[1], orig_shape[2] * orig_shape[3])
    else:
        seq_len = base_seq
        D_last = orig_shape[-1]
        m_2d = m_cur.reshape(-1, D_last)
        r_2d = m_ref.reshape(-1, D_last)
    if not m_2d.is_contiguous():
        m_2d = m_2d.contiguous()
    if not r_2d.is_contiguous():
        r_2d = r_2d.contiguous()

    R, D = m_2d.shape
    out = torch.empty_like(m_2d)
    triton, tl = tr
    if "loop_cd_hidden" not in _triton_kernels:
        @triton.jit
        def _k_loop_cd_hidden(
            m_ptr, r_ptr, out_ptr, rs_ptr,
            omega_f, delta_min_f, delta_max_f, out_thresh_f, eps_f,
            seq_len_i,
            D: tl.constexpr,
            RMS_MATCH: tl.constexpr,
            USE_OUTLIER: tl.constexpr,
            HAS_ROW_SCALE: tl.constexpr,
            BLOCK: tl.constexpr,
        ):
            r = tl.program_id(0)
            row_off = r * D

            w_row = omega_f
            if HAS_ROW_SCALE:
                w_row = omega_f * tl.load(rs_ptr + (r // seq_len_i)).to(tl.float32)
                if w_row == 0.0:
                    for off in range(0, D, BLOCK):
                        cols = off + tl.arange(0, BLOCK)
                        m = cols < D
                        mv = tl.load(m_ptr + row_off + cols, mask = m, other = 0.0)
                        tl.store(out_ptr + row_off + cols, mv.to(out_ptr.dtype.element_ty), mask = m)
                    return

            if USE_OUTLIER:
                sum_m2 = tl.zeros((BLOCK,), dtype = tl.float32)
                for off in range(0, D, BLOCK):
                    cols = off + tl.arange(0, BLOCK)
                    mask = cols < D
                    mv = tl.load(m_ptr + row_off + cols, mask = mask, other = 0.0).to(tl.float32)
                    sum_m2 += mv * mv
                rms = tl.sqrt(tl.sum(sum_m2, axis = 0) / D + eps_f)
                abs_thresh = out_thresh_f * rms
            else:
                abs_thresh = 0.0

            cnt_v = tl.zeros((BLOCK,), dtype = tl.float32)
            ref_v = tl.zeros((BLOCK,), dtype = tl.float32)
            md_v = tl.zeros((BLOCK,), dtype = tl.float32)
            dd_v = tl.zeros((BLOCK,), dtype = tl.float32)
            for off in range(0, D, BLOCK):
                cols = off + tl.arange(0, BLOCK)
                mask = cols < D
                mv = tl.load(m_ptr + row_off + cols, mask = mask, other = 0.0).to(tl.float32)
                rv = tl.load(r_ptr + row_off + cols, mask = mask, other = 0.0).to(tl.float32)
                if USE_OUTLIER:
                    keep = mask & (tl.abs(mv) <= abs_thresh)
                else:
                    keep = mask
                kf = tl.where(keep, 1.0, 0.0)
                dv = mv - rv
                cnt_v += kf
                ref_v += tl.where(keep, mv * mv, 0.0)
                md_v += tl.where(keep, mv * dv, 0.0)
                dd_v += tl.where(keep, dv * dv, 0.0)

            cnt = tl.sum(cnt_v, axis = 0)
            ref_ss = tl.sum(ref_v, axis = 0)
            md_sum = tl.sum(md_v, axis = 0)
            dd_sum = tl.sum(dd_v, axis = 0)

            gate = 1.0
            if delta_min_f > 0.0 or delta_max_f > 0.0:
                rel_delta = tl.sqrt(dd_sum / tl.maximum(ref_ss, eps_f))
                if delta_min_f > 0.0:
                    gate = tl.minimum(gate, rel_delta / delta_min_f)
                if delta_max_f > 0.0:
                    gate = tl.where(rel_delta > delta_max_f, gate * (delta_max_f / tl.maximum(rel_delta, eps_f)), gate)
            w_eff = w_row * gate

            if RMS_MATCH:
                cnt_safe = tl.maximum(cnt, 1.0)
                src_ss = tl.maximum(ref_ss + 2.0 * w_eff * md_sum + w_eff * w_eff * dd_sum, 0.0)
                scale = tl.where(cnt > 0.0, tl.sqrt(ref_ss / cnt_safe + eps_f) / tl.sqrt(src_ss / cnt_safe + eps_f), 1.0)
            else:
                scale = 1.0

            for off in range(0, D, BLOCK):
                cols = off + tl.arange(0, BLOCK)
                mask = cols < D
                mv = tl.load(m_ptr + row_off + cols, mask = mask, other = 0.0).to(tl.float32)
                rv = tl.load(r_ptr + row_off + cols, mask = mask, other = 0.0).to(tl.float32)
                hv = (mv + w_eff * (mv - rv)) * scale
                if USE_OUTLIER:
                    keep_el = tl.abs(mv) <= abs_thresh
                    res = tl.where(keep_el, hv, mv)
                else:
                    res = hv
                tl.store(out_ptr + row_off + cols, res.to(out_ptr.dtype.element_ty), mask = mask)

        _triton_kernels["loop_cd_hidden"] = _k_loop_cd_hidden

    has_rs = row_omega_scale is not None
    rs_arg = row_omega_scale.to(device = m_2d.device, dtype = torch.float32).contiguous() if has_rs else m_2d
    BLOCK = min(1024, triton.next_power_of_2(max(32, D)))
    _triton_kernels["loop_cd_hidden"][(R,)](
        m_2d, r_2d, out, rs_arg,
        float(omega), float(delta_min), float(delta_max), float(outlier_rms_thresh), float(eps),
        seq_len,
        D = D,
        RMS_MATCH = bool(rms_match),
        USE_OUTLIER = bool(float(outlier_rms_thresh) > 0.0),
        HAS_ROW_SCALE = has_rs,
        BLOCK = BLOCK,
        num_warps = 8 if BLOCK >= 512 else 4,
    )
    return out.reshape(orig_shape)


def _clamp_slot(idx: int, n_slots: int, max_slot: int | None = None) -> int:
    cap = n_slots - 1
    if max_slot is not None:
        cap = min(cap, max(0, int(max_slot)))
    return max(0, min(int(idx), cap))


def rms_per_stream(x: torch.Tensor, hc_count: int, eps: float = 1e-6) -> torch.Tensor:
    """Per-(token, stream) RMS in FP32 broadcast across each stream of width D // hc_count."""
    d = x.shape[-1] // hc_count
    grouped = x.reshape(*x.shape[:-1], hc_count, d)
    rms = torch.sqrt(torch.mean(grouped * grouped, dim = -1, keepdim = True) + eps)
    return rms.expand_as(grouped).reshape(x.shape)


def rms_match_fp32(src: torch.Tensor, ref: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Match per-token RMS norm of src to ref in FP32."""
    sf = src.float()
    rf = ref.float()
    src_rms = torch.sqrt(torch.mean(sf * sf, dim = -1, keepdim = True) + float(eps))
    ref_rms = torch.sqrt(torch.mean(rf * rf, dim = -1, keepdim = True) + float(eps))
    return sf * (ref_rms / src_rms)


def apply_loop_cd_hidden(
    m_cur: torch.Tensor,
    m_ref: torch.Tensor,
    omega: float,
    *,
    rms_match: bool = True,
    outlier_rms_thresh: float = 8.0,
    delta_min: float = 0.0,
    delta_max: float = 0.0,
    row_omega_scale: torch.Tensor | None = None,
    rms_mode: str = "global",
    hc_count: int = 4,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Apply optional ratio-preserving & trust-region LoopCD-Hidden extrapolation across flattened streams."""
    if float(omega) == 0.0:
        return m_cur
    if not math.isfinite(float(omega)):
        raise ValueError(f"omega must be finite, got {omega!r}")

    orig_shape = m_cur.shape
    orig_dtype = m_cur.dtype
    if m_ref.shape != orig_shape:
        raise ValueError(f"Shape mismatch: m_cur={tuple(orig_shape)}, m_ref={tuple(m_ref.shape)}")

    if m_cur.is_cuda and m_ref.is_cuda:
        fused = _triton_loop_cd_hidden(
            m_cur,
            m_ref,
            omega,
            rms_match = rms_match,
            outlier_rms_thresh = outlier_rms_thresh,
            delta_min = delta_min,
            delta_max = delta_max,
            row_omega_scale = row_omega_scale,
            rms_mode = rms_mode,
            hc_count = hc_count,
            eps = eps,
        )
        if fused is not None:
            return fused

    if rms_mode == "per_stream":
        if len(orig_shape) == 4:
            mf = m_cur.float()
            rf = m_ref.float()
        else:
            d_s = orig_shape[-1] // hc_count
            mf = m_cur.reshape(*orig_shape[:-1], hc_count, d_s).float()
            rf = m_ref.reshape(*orig_shape[:-1], hc_count, d_s).float()
    elif len(orig_shape) == 4:
        mf = m_cur.reshape(orig_shape[0], orig_shape[1], orig_shape[2] * orig_shape[3]).float()
        rf = m_ref.reshape(orig_shape[0], orig_shape[1], orig_shape[2] * orig_shape[3]).float()
    else:
        mf = m_cur.float()
        rf = m_ref.float()

    rms = torch.sqrt(torch.mean(mf * mf, dim = -1, keepdim = True) + float(eps))
    if float(outlier_rms_thresh) > 0.0:
        keep_mask = torch.abs(mf) <= (float(outlier_rms_thresh) * rms)
    else:
        keep_mask = torch.ones_like(mf, dtype = torch.bool)

    delta = torch.where(keep_mask, mf - rf, torch.zeros_like(mf))

    w_eff: float | torch.Tensor = float(omega)
    if row_omega_scale is not None:
        rs = row_omega_scale.to(device = mf.device, dtype = torch.float32)
        while rs.ndim < mf.ndim:
            rs = rs.unsqueeze(-1)
        w_eff = w_eff * rs

    if float(delta_min) > 0.0 or float(delta_max) > 0.0:
        km = keep_mask.to(dtype = mf.dtype)
        ref_ss = torch.sum((mf * km) ** 2, dim = -1, keepdim = True)
        dd_sum = torch.sum(delta * delta, dim = -1, keepdim = True)
        rel_delta = torch.sqrt(dd_sum / ref_ss.clamp_min(float(eps)))
        gate = torch.ones_like(rel_delta)
        if float(delta_min) > 0.0:
            gate = torch.clamp_max(gate, rel_delta / float(delta_min))
        if float(delta_max) > 0.0:
            cap = float(delta_max) / rel_delta.clamp_min(float(eps))
            gate = torch.where(rel_delta > float(delta_max), gate * cap, gate)
        w_eff = w_eff * gate

    h_cd = mf + w_eff * delta

    if rms_match:
        if float(outlier_rms_thresh) == 0.0:
            h_cd = rms_match_fp32(h_cd, mf, eps = eps)
        else:
            km = keep_mask.to(dtype = mf.dtype)
            cnt = km.sum(dim = -1, keepdim = True)
            cnt_safe = cnt.clamp_min(1.0)
            src_ms = torch.sum((h_cd * km) ** 2, dim = -1, keepdim = True) / cnt_safe
            ref_ms = torch.sum((mf * km) ** 2, dim = -1, keepdim = True) / cnt_safe
            scale = torch.sqrt(ref_ms + float(eps)) / torch.sqrt(src_ms + float(eps))
            h_scaled = torch.where(cnt > 0.0, h_cd * scale, h_cd)
            h_cd = torch.where(keep_mask, h_scaled, mf)

    return h_cd.reshape(orig_shape).to(orig_dtype)


class GroupedRMSNormFP32(nn.Module):
    """Per-stream RMSNorm in FP32 matching GroupedRMSNorm(hc_count * hidden, hidden)."""

    def __init__(self, dims: int, group_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dims = int(dims)
        self.group_size = int(group_size)
        self.eps = float(eps)
        self.register_buffer("weight", torch.ones(self.dims, dtype = torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        grouped = x.reshape(*orig_shape[:-1], -1, self.group_size)
        normed = grouped * torch.rsqrt(torch.mean(grouped * grouped, dim = -1, keepdim = True) + self.eps)
        return normed.reshape(orig_shape) * self.weight


class HCWorkspaceEntry(nn.Module):
    """4-stream Hyper-Connection recurrent entry gate with load-time norm pre-folding."""

    def __init__(
        self,
        hidden_size: int,
        hc_count: int,
        rank: int,
        eps: float = 1e-6,
        weight_dtype: torch.dtype = torch.float32,
        s_hat_mode: str = "mul_ref_rms",
        delta_rms_match: bool = False,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.hc_count = int(hc_count)
        self.eps = float(eps)
        if s_hat_mode not in ("mul_ref_rms", "rms_match"):
            raise ValueError(f"Unsupported s_hat_mode={s_hat_mode!r}")
        self.s_hat_mode = str(s_hat_mode)
        self.delta_rms_match = bool(delta_rms_match)
        hc_hidden = self.hc_count * self.hidden_size
        eff_rank = min(int(rank), hc_hidden)

        # Algebraically folded matrices + FP32 per-channel vectors (zero duplicate buffers)
        self.register_buffer("entry_a_eff_t", torch.zeros(hc_hidden * 2, eff_rank, dtype = weight_dtype))
        self.register_buffer("entry_b_t", torch.zeros(eff_rank, hc_hidden, dtype = weight_dtype))
        self.register_buffer("one_minus_gs", torch.ones(hc_hidden, dtype = torch.float32))
        self.register_buffer("gs_norm_s", torch.zeros(hc_hidden, dtype = torch.float32))
        self.register_buffer("gm_eff", torch.zeros(hc_hidden, dtype = torch.float32))
        self.register_buffer("nw_s", torch.ones(hc_hidden, dtype = torch.float32))
        self.register_buffer("gs_tanh", torch.zeros(hc_hidden, dtype = torch.float32))

    @torch.no_grad()
    def load_from_ckpt(
        self,
        tensors: dict[str, torch.Tensor],
        *,
        p_idx: int,
        rem_idx: int,
        per_pass: bool,
        max_slot: int | None = None,
    ) -> None:
        gs = tensors["workspace_entry.g_state_base"].float().clone()
        gm = tensors["workspace_entry.g_mix_base"].float().clone()
        if per_pass and "workspace_entry.g_state_pass" in tensors:
            ns = tensors["workspace_entry.g_state_pass"].shape[0]
            pi, ri = _clamp_slot(p_idx, ns, max_slot), _clamp_slot(rem_idx, ns, max_slot)
            gs = gs + tensors["workspace_entry.g_state_pass"][pi].float() + tensors["workspace_entry.g_state_rem"][ri].float()
            gm = gm + tensors["workspace_entry.g_mix_pass"][pi].float() + tensors["workspace_entry.g_mix_rem"][ri].float()

        nw_s = tensors["workspace_entry.norm_s.weight"].float()
        nw_a = tensors["workspace_entry.norm_a.weight"].float()
        ea_t = tensors["workspace_entry.entry_a"].float().t().contiguous()
        eb_t = tensors["workspace_entry.entry_b"].float().t().contiguous()
        gs_tanh = torch.tanh(gs)

        nw_cat = torch.cat([nw_s, nw_a], dim = 0).unsqueeze(1)
        self.entry_a_eff_t.copy_((nw_cat * ea_t).to(self.entry_a_eff_t.dtype))
        # Keep gm_eff separate from entry_b_t to preserve full FP32 dynamic range in epilogue
        self.entry_b_t.copy_(eb_t.to(self.entry_b_t.dtype))
        self.one_minus_gs.copy_(1.0 - gs_tanh)
        self.gs_norm_s.copy_(gs_tanh * nw_s)
        self.gm_eff.copy_(torch.tanh(gm) if self.delta_rms_match else gm)
        self.nw_s.copy_(nw_s)
        self.gs_tanh.copy_(gs_tanh)

    def forward_with_unit(self, anchor: torch.Tensor, s_prev: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute updated 4-stream state and return (out, s_unit [R, H*D]) for mixer reuse."""
        orig_shape = anchor.shape
        hc_hidden = self.hc_count * self.hidden_size
        af = anchor.reshape(-1, hc_hidden)
        if not af.is_contiguous():
            af = af.contiguous()
        sf = s_prev.reshape(-1, hc_hidden)
        if not sf.is_contiguous():
            sf = sf.contiguous()

        ua_cat, rms_a = _triton_stream_unit_rms(
            sf, af, self.hc_count, self.hidden_size, eps = self.eps, out_dtype = self.entry_a_eff_t.dtype,
        )
        delta = (ua_cat @ self.entry_a_eff_t) @ self.entry_b_t
        s_unit = ua_cat[:, :hc_hidden]
        if self.s_hat_mode == "mul_ref_rms" and not self.delta_rms_match:
            out = _triton_workspace_epilogue(
                af, s_unit, rms_a, delta, self.one_minus_gs, self.gs_norm_s, self.gm_eff, self.hc_count, self.hidden_size,
            )
            return out.reshape(orig_shape), s_unit

        R = af.shape[0]
        H, D = self.hc_count, self.hidden_size
        af4 = af.float().reshape(R, H, D)
        ns4 = s_unit.float().reshape(R, H, D) * self.nw_s.reshape(1, H, D)
        ra4 = rms_a.reshape(R, H, 1)
        if self.s_hat_mode == "rms_match":
            ns_rms = torch.sqrt(torch.mean(ns4 * ns4, dim = -1, keepdim = True) + self.eps)
            s_hat4 = ns4 * (ra4 / ns_rms)
        else:
            s_hat4 = ns4 * ra4
        d4 = delta.float().reshape(R, H, D)
        if self.delta_rms_match:
            d_rms = torch.sqrt(torch.mean(d4 * d4, dim = -1, keepdim = True) + self.eps)
            d4 = d4 * (ra4 / d_rms)
        out4 = (
            af4
            + self.gs_tanh.reshape(1, H, D) * (s_hat4 - af4)
            + self.gm_eff.reshape(1, H, D) * d4
        )
        return out4.reshape(orig_shape).to(af.dtype), s_unit

    def forward(self, anchor: torch.Tensor, s_prev: torch.Tensor) -> torch.Tensor:
        out, _ = self.forward_with_unit(anchor, s_prev)
        return out


class HCCrossPassMixer(nn.Module):
    """4-stream Hyper-Connection cross-pass mixer with norm/gamma pre-folding."""

    def __init__(
        self,
        hidden_size: int,
        hc_count: int,
        rank: int,
        eps: float = 1e-6,
        weight_dtype: torch.dtype = torch.float32,
        delta_rms_match: bool = False,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.hc_count = int(hc_count)
        self.rank = min(int(rank), self.hc_count * self.hidden_size)
        self.eps = float(eps)
        self.delta_rms_match = bool(delta_rms_match)
        hc_hidden = self.hc_count * self.hidden_size

        # Algebraically folded matrices + FP32 vectors (mix_a_eff_t may be dropped into mix_a_all)
        self.register_buffer("mix_a_eff_t", torch.zeros(hc_hidden, self.rank, dtype = weight_dtype))
        self.register_buffer("mix_b_t", torch.zeros(self.rank, hc_hidden, dtype = weight_dtype))
        self.register_buffer("g_eff", torch.zeros(hc_hidden, dtype = torch.float32))
        self.register_buffer("scale_x", torch.ones(hc_hidden, dtype = torch.float32))
        self._mix_a_view: torch.Tensor | None = None

    @torch.no_grad()
    def load_from_ckpt(
        self,
        tensors: dict[str, torch.Tensor],
        *,
        step_idx: int,
        p_idx: int,
        rem_idx: int,
        per_pass: bool,
        max_slot: int | None = None,
    ) -> None:
        pfx = f"core_steps.{step_idx}.mixer."
        g = tensors[f"{pfx}gamma"].float().clone()
        dk = tensors[f"{pfx}delta_kappa"].float().clone()
        if per_pass and f"{pfx}gamma_pass" in tensors:
            ns = tensors[f"{pfx}gamma_pass"].shape[0]
            pi, ri = _clamp_slot(p_idx, ns, max_slot), _clamp_slot(rem_idx, ns, max_slot)
            g = g + tensors[f"{pfx}gamma_pass"][pi].float() + tensors[f"{pfx}gamma_rem"][ri].float()
            dk = dk + tensors[f"{pfx}dkappa_pass"][pi].float() + tensors[f"{pfx}dkappa_rem"][ri].float()

        nw = tensors[f"{pfx}norm.weight"].float()
        ma_t = tensors[f"{pfx}mix_a"].float().t().contiguous()
        mb_t = tensors[f"{pfx}mix_b"].float().t().contiguous()

        self.mix_a_eff_t.copy_((nw.unsqueeze(1) * ma_t).to(self.mix_a_eff_t.dtype))
        # Keep g_eff separate from mix_b_t to avoid FP16 underflow on small gamma
        self.mix_b_t.copy_(mb_t.to(self.mix_b_t.dtype))
        if self.delta_rms_match:
            self.g_eff.copy_(torch.tanh(g))
            self.scale_x.copy_(1.0 + torch.tanh(dk))
        else:
            self.g_eff.copy_(g)
            self.scale_x.copy_(1.0 + dk)

    def drop_mix_a(self, view: torch.Tensor) -> None:
        """Drop per-layer mix_a buffer after stacking into LoopAdapter.mix_a_all."""
        self._buffers.pop("mix_a_eff_t", None)
        self.mix_a_eff_t = None
        self._mix_a_view = view

    def forward_from_latent(self, x: torch.Tensor, h_step: torch.Tensor) -> torch.Tensor:
        """Apply mixer update using precomputed latent h_step = m_prev_unit @ mix_a_eff_t."""
        orig_shape = x.shape
        hc_hidden = self.hc_count * self.hidden_size
        x_2d = x.reshape(-1, hc_hidden)
        if not x_2d.is_contiguous():
            x_2d = x_2d.contiguous()
        delta = h_step @ self.mix_b_t
        if not self.delta_rms_match:
            out = _triton_scale_add(x_2d, self.scale_x, self.g_eff, delta)
            return out.reshape(orig_shape)
        R = x_2d.shape[0]
        H, D = self.hc_count, self.hidden_size
        x4 = x_2d.float().reshape(R, H, D)
        d4 = delta.float().reshape(R, H, D)
        rms_x = torch.sqrt(torch.mean(x4 * x4, dim = -1, keepdim = True) + self.eps)
        rms_d = torch.sqrt(torch.mean(d4 * d4, dim = -1, keepdim = True) + self.eps)
        d_scaled = d4 * (rms_x / rms_d)
        out = (
            x4 * self.scale_x.reshape(1, H, D)
            + self.g_eff.reshape(1, H, D) * d_scaled
        ).reshape(R, hc_hidden).to(x_2d.dtype)
        return out.reshape(orig_shape)

    def forward_with_mix_a(self, x: torch.Tensor, m_prev: torch.Tensor, mix_a_eff_t: torch.Tensor) -> torch.Tensor:
        hc_hidden = self.hc_count * self.hidden_size
        mf = m_prev.reshape(-1, hc_hidden).float()
        u = (mf / rms_per_stream(mf, self.hc_count, eps = self.eps)).to(mix_a_eff_t.dtype)
        h_step = u @ mix_a_eff_t
        return self.forward_from_latent(x, h_step)

    def forward(self, x: torch.Tensor, m_prev: torch.Tensor) -> torch.Tensor:
        ma = self.mix_a_eff_t if self.mix_a_eff_t is not None else self._mix_a_view
        if ma is None:
            raise RuntimeError("HCCrossPassMixer missing both mix_a_eff_t and _mix_a_view")
        return self.forward_with_mix_a(x, m_prev, ma)


def fold_lora_pair(
    tensors: dict[str, torch.Tensor],
    key_prefix: str,
    *,
    lora_alpha: float,
    p_idx: int | None,
    rem_idx: int | None,
    per_pass: bool,
    dtype: torch.dtype = torch.float16,
    max_slot: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Fold (lora_a, lora_b) + optional pass/rem conditioning into (a_t [in, r], b_eff_t [r, out])."""
    ka = f"{key_prefix}.lora_a"
    kb = f"{key_prefix}.lora_b"
    if ka not in tensors or kb not in tensors:
        return None
    a = tensors[ka].float()  # (r, in)
    b = tensors[kb].float()  # (out, r)
    rank = a.shape[0]
    scale = (lora_alpha / float(rank)) if (rank > 0 and lora_alpha > 0.0) else (1.0 if rank > 0 else 0.0)

    gate = torch.ones(rank, dtype = torch.float32)
    if per_pass and p_idx is not None and rem_idx is not None:
        kp = f"{key_prefix}.pass_delta"
        kr = f"{key_prefix}.rem_delta"
        if kp in tensors and kr in tensors:
            ns = tensors[kp].shape[0]
            pi, ri = _clamp_slot(p_idx, ns, max_slot), _clamp_slot(rem_idx, ns, max_slot)
            gate = gate + tensors[kp][pi].float() + tensors[kr][ri].float()

    b_eff = b * (gate * scale).unsqueeze(0)  # (out, r)
    if int(torch.count_nonzero(b_eff).item()) == 0:
        return None
    return a.t().to(dtype).contiguous(), b_eff.t().to(dtype).contiguous()


def _normalize_ckpt_tensors(
    tensors: dict[str, torch.Tensor],
    *,
    core_start: int,
    core_end: int,
    hc_count: int,
    hidden_size: int,
) -> dict[str, torch.Tensor]:
    """Normalize `looped-qwen4-exp-v1` (0-centered norms, cross_pass_mixers.*/layers.*) into canonical `alesha-v3` keys."""
    has_v4_keys = any(k.startswith("cross_pass_mixers.") or k.startswith("layers.") for k in tensors)
    ns_w = tensors.get("workspace_entry.norm_s.weight")
    if not has_v4_keys and (ns_w is None or ns_w.ndim == 1):
        return tensors

    hc_hidden = int(hc_count) * int(hidden_size)
    out: dict[str, torch.Tensor] = {}
    for k, t in tensors.items():
        if k in ("workspace_entry.norm_s.weight", "workspace_entry.norm_a.weight"):
            out[k] = (1.0 + t.float()).reshape(hc_hidden).contiguous()
        elif k in ("workspace_entry.g_state_base", "workspace_entry.g_mix_base"):
            out[k] = t.float().reshape(hc_hidden).contiguous()
        elif k in (
            "workspace_entry.g_state_pass",
            "workspace_entry.g_state_rem",
            "workspace_entry.g_mix_pass",
            "workspace_entry.g_mix_rem",
        ):
            out[k] = t.float().reshape(-1, hc_hidden).contiguous()
        elif k.startswith("cross_pass_mixers."):
            parts = k.split(".")
            lid = int(parts[1])
            rest = ".".join(parts[2:])
            pfx = f"core_steps.{lid - int(core_start)}.mixer."
            if rest == "norm.weight":
                out[pfx + rest] = (1.0 + t.float()).reshape(hc_hidden).contiguous()
            elif rest in ("gamma", "delta_kappa"):
                out[pfx + rest] = t.float().reshape(hc_hidden).contiguous()
            elif rest in ("gamma_pass", "gamma_rem", "dkappa_pass", "dkappa_rem"):
                out[pfx + rest] = t.float().reshape(-1, hc_hidden).contiguous()
            else:
                out[pfx + rest] = t
        elif k.startswith("layers."):
            parts = k.split(".")
            lid = int(parts[1])
            rest = ".".join(parts[2:])
            if rest.startswith("mlp.gate.lora_proj."):
                rest = "mlp.gate." + rest[len("mlp.gate.lora_proj."):]
            if int(core_start) <= lid < int(core_end):
                out[f"core_steps.{lid - int(core_start)}.layer.{rest}"] = t
            elif lid >= int(core_end):
                out[f"coda.{lid - int(core_end)}.{rest}"] = t
            else:
                out[k] = t
        else:
            out[k] = t
    return out


@dataclass
class LoopAdapterConfig:
    ckpt_path: str
    num_passes: int = 2
    core_start: int = 16
    core_end: int = 32
    coda_lora_layers: int = 8
    lora_alpha: float = 32.0
    per_pass_conditioning: bool = True
    fp32_lora_eval: bool = False
    fp32_mixer: bool = False
    mode: str = "gated_workspace"
    mixer_rank: int = 128
    entry_rank: int = 128
    mixer_layers: tuple[int, ...] | None = None
    s_hat_mode: str = "mul_ref_rms"
    delta_rms_match: bool = False
    t_max: int | None = None
    loop_cd_omega: float = 0.0
    loop_cd_ref: str = "prev"
    loop_cd_rms_match: bool = True
    loop_cd_rms_mode: str = "global"
    loop_cd_outlier_thresh: float = 8.0
    loop_cd_delta_min: float = 0.0
    loop_cd_delta_max: float = 0.0
    loop_cd_think_only: bool = False
    adaptive_think: bool = False
    adaptive_post_think: bool = False
    t1_skip_coda: bool = False

    @classmethod
    def from_env(cls) -> LoopAdapterConfig | None:
        ckpt = os.environ.get("EXL3_LOOP_ADAPTER", "").strip()
        if not ckpt:
            return None
        passes_raw = os.environ.get("EXL3_LOOP_PASSES", "2").strip()
        num_passes = int(passes_raw) if passes_raw else 2
        if num_passes <= 1:
            return None
        if num_passes > 8:
            raise ValueError(f"EXL3_LOOP_PASSES={num_passes} exceeds maximum 8")

        ckpt_file = Path(os.path.expanduser(ckpt))
        raw_json: Any = None
        meta: dict[str, Any] = {}
        json_path = ckpt_file.with_suffix(".json")
        if json_path.is_file():
            with open(json_path, "r", encoding = "utf-8") as f:
                raw_json = json.load(f)
            meta = raw_json.get("loop_config", raw_json) if isinstance(raw_json, dict) else {}

        omega_raw = os.environ.get("EXL3_LOOP_CD_OMEGA", "").strip()
        omega = float(omega_raw) if omega_raw else float(meta.get("loop_cd_omega", 0.0) or 0.0)

        fp32_raw = os.environ.get("EXL3_LOOP_FP32_LORA", "").strip()
        fp32_eval = (fp32_raw != "0") if fp32_raw else bool(meta.get("fp32_lora_eval", False))

        fp32_mixer_raw = os.environ.get("EXL3_LOOP_FP32_MIXER", "").strip()
        fp32_mixer = (fp32_mixer_raw == "1")

        dmin_raw = os.environ.get("EXL3_LOOP_CD_DELTA_MIN", "").strip()
        dmax_raw = os.environ.get("EXL3_LOOP_CD_DELTA_MAX", "").strip()

        raw_ml = meta.get("mixer_layers")
        mixer_layers = tuple(int(x) for x in raw_ml) if raw_ml is not None else None
        s_hat_mode = str(meta.get("s_hat_mode", "mul_ref_rms"))
        delta_rms_match = bool(meta.get("delta_rms_match", False))
        loop_cd_rms_mode = str(meta.get("loop_cd_rms_mode", "global"))

        cd_ref_raw = os.environ.get("EXL3_LOOP_CD_REF", "").strip()
        loop_cd_ref = cd_ref_raw if cd_ref_raw else str(meta.get("loop_cd_ref", "prev"))

        out_thresh_raw = os.environ.get("EXL3_LOOP_CD_OUTLIER_THRESH", "").strip()
        if out_thresh_raw:
            outlier_thresh = float(out_thresh_raw)
        elif "loop_cd_outlier_thresh" in meta and meta["loop_cd_outlier_thresh"] is not None:
            outlier_thresh = float(meta["loop_cd_outlier_thresh"])
        else:
            outlier_thresh = 0.0 if loop_cd_rms_mode == "per_stream" else 8.0

        raw_tmax = meta.get("t_max")
        if raw_tmax is None:
            raw_tmax = meta.get("max_trained_passes")
        if raw_tmax is None and isinstance(raw_json, dict):
            raw_tmax = raw_json.get("T_max")

        return cls(
            ckpt_path = str(ckpt_file),
            num_passes = num_passes,
            core_start = int(meta.get("core_start", 16)),
            core_end = int(meta.get("core_end", 32)),
            coda_lora_layers = int(meta.get("coda_lora_layers", 8)),
            lora_alpha = float(meta.get("lora_alpha", 32.0)),
            per_pass_conditioning = bool(meta.get("per_pass_conditioning", True)),
            fp32_lora_eval = fp32_eval,
            fp32_mixer = fp32_mixer,
            mode = str(meta.get("mode", "gated_workspace")),
            mixer_rank = int(meta.get("mixer_rank", 128)),
            entry_rank = int(meta.get("entry_rank", 128)),
            mixer_layers = mixer_layers,
            s_hat_mode = s_hat_mode,
            delta_rms_match = delta_rms_match,
            t_max = int(raw_tmax) if raw_tmax is not None else None,
            loop_cd_omega = omega,
            loop_cd_ref = loop_cd_ref,
            loop_cd_rms_match = bool(meta.get("loop_cd_rms_match", True)),
            loop_cd_rms_mode = loop_cd_rms_mode,
            loop_cd_outlier_thresh = outlier_thresh,
            loop_cd_delta_min = float(dmin_raw) if dmin_raw else 0.0,
            loop_cd_delta_max = float(dmax_raw) if dmax_raw else 0.0,
            loop_cd_think_only = (os.environ.get("EXL3_LOOP_CD_THINK_ONLY", "").strip() == "1"),
            adaptive_think = (os.environ.get("EXL3_LOOP_ADAPTIVE_THINK", "").strip() == "1"),
            adaptive_post_think = (os.environ.get("EXL3_LOOP_ADAPTIVE_POST_THINK", "").strip() == "1"),
            t1_skip_coda = (os.environ.get("EXL3_LOOP_T1_SKIP_CODA", "").strip() == "1"),
        )


class LoopAdapter:
    """Runtime container for a frozen-base Looped Transformer Adapter (qwen4_exp).

    Thread/greenlet safe: holds only immutable pre-folded adapter weights/buffers;
    all per-forward states (anchor, m0, m_prev, m_penult, h_all) live on caller stack frames.
    """

    def __init__(
        self,
        cfg: LoopAdapterConfig,
        hidden_size: int,
        hc_count: int,
        rms_norm_eps: float = 1e-6,
        tensors: dict[str, torch.Tensor] | None = None,
    ) -> None:
        self.cfg = cfg
        self.hidden_size = int(hidden_size)
        self.hc_count = int(hc_count)
        self.rms_norm_eps = float(rms_norm_eps)
        self.device: torch.device | None = None

        cs, ce, T = cfg.core_start, cfg.core_end, cfg.num_passes
        if not (0 <= cs < ce):
            raise ValueError(f"Invalid loop core range [{cs}, {ce})")
        if cfg.mode != "gated_workspace":
            raise ValueError(f"Unsupported loop mode {cfg.mode!r}; expected 'gated_workspace'")

        self.workspace_entries = nn.ModuleList()
        self.cross_pass_mixers = nn.ModuleList()
        self.mix_a_all: list[torch.Tensor] = []
        self.layer_loras: dict[tuple[int, int], dict[str, Any]] = {}
        self.attached_blocks: list[Any] = []
        self._merged_extra_bytes = 0

        if tensors is None:
            import safetensors.torch as st_torch
            if not Path(cfg.ckpt_path).is_file():
                raise FileNotFoundError(f"EXL3_LOOP_ADAPTER checkpoint not found: {cfg.ckpt_path}")
            tensors = st_torch.load_file(cfg.ckpt_path, device = "cpu")
        tensors = _normalize_ckpt_tensors(
            tensors,
            core_start = cs,
            core_end = ce,
            hc_count = self.hc_count,
            hidden_size = self.hidden_size,
        )

        if cfg.mixer_layers is not None:
            mixer_steps = sorted({int(lid) - cs for lid in cfg.mixer_layers})
            for st in mixer_steps:
                if not (0 <= st < (ce - cs)):
                    raise ValueError(f"mixer_layer {cs + st} outside core [{cs}, {ce})")
        else:
            mixer_steps = [st for st in range(ce - cs) if f"core_steps.{st}.mixer.mix_a" in tensors]
        self.mixer_step_map: dict[int, int] = {st: idx for idx, st in enumerate(mixer_steps)}

        max_slot = (max(0, int(cfg.t_max) - 2) if (cfg.t_max is not None and int(cfg.t_max) >= 2) else None)
        lora_dtype = torch.float32 if cfg.fp32_lora_eval else torch.float16
        mixer_dtype = torch.float32 if (cfg.fp32_mixer or cfg.fp32_lora_eval) else torch.float16
        hc_hidden = self.hc_count * self.hidden_size

        for p in range(1, T):
            p_idx = p - 1
            rem_idx = T - 1 - p

            we = HCWorkspaceEntry(
                self.hidden_size,
                self.hc_count,
                cfg.entry_rank,
                eps = self.rms_norm_eps,
                weight_dtype = mixer_dtype,
                s_hat_mode = cfg.s_hat_mode,
                delta_rms_match = cfg.delta_rms_match,
            )
            we.load_from_ckpt(
                tensors,
                p_idx = p_idx,
                rem_idx = rem_idx,
                per_pass = cfg.per_pass_conditioning,
                max_slot = max_slot,
            )
            self.workspace_entries.append(we)

            pass_mixers = nn.ModuleList()
            for step_i in mixer_steps:
                mx = HCCrossPassMixer(
                    self.hidden_size,
                    self.hc_count,
                    cfg.mixer_rank,
                    eps = self.rms_norm_eps,
                    weight_dtype = mixer_dtype,
                    delta_rms_match = cfg.delta_rms_match,
                )
                mx.load_from_ckpt(
                    tensors,
                    step_idx = step_i,
                    p_idx = p_idx,
                    rem_idx = rem_idx,
                    per_pass = cfg.per_pass_conditioning,
                    max_slot = max_slot,
                )
                pass_mixers.append(mx)

            for step_i in range(ce - cs):
                layer_loras: dict[str, Any] = {}
                for submod in _CORE_SUBMOD_NAMES:
                    folded = fold_lora_pair(
                        tensors,
                        f"core_steps.{step_i}.layer.{submod}",
                        lora_alpha = cfg.lora_alpha,
                        p_idx = p_idx,
                        rem_idx = rem_idx,
                        per_pass = cfg.per_pass_conditioning,
                        dtype = lora_dtype,
                        max_slot = max_slot,
                    )
                    if folded is not None:
                        layer_loras[submod] = (folded[0], folded[1], cfg.fp32_lora_eval)
                if layer_loras:
                    self._pack_layer_dict(layer_loras)
                    self.layer_loras[(cs + step_i, p)] = layer_loras

            self.cross_pass_mixers.append(pass_mixers)
            if pass_mixers:
                ma_all = torch.cat([mx.mix_a_eff_t for mx in pass_mixers], dim = 1).contiguous()
            else:
                ma_all = torch.empty((hc_hidden, 0), dtype = mixer_dtype)
            self.mix_a_all.append(ma_all)
            offset = 0
            for mx in pass_mixers:
                r = mx.rank
                mx.drop_mix_a(ma_all[:, offset : offset + r])
                offset += r

        for j in range(cfg.coda_lora_layers):
            layer_loras = {}
            for submod in _CORE_SUBMOD_NAMES:
                folded = fold_lora_pair(
                    tensors,
                    f"coda.{j}.{submod}",
                    lora_alpha = cfg.lora_alpha,
                    p_idx = None,
                    rem_idx = None,
                    per_pass = False,
                    dtype = lora_dtype,
                    max_slot = max_slot,
                )
                if folded is not None:
                    layer_loras[submod] = (folded[0], folded[1], cfg.fp32_lora_eval)
            if layer_loras:
                self._pack_layer_dict(layer_loras)
                self.layer_loras[(ce + j, 0)] = layer_loras

    @staticmethod
    def _pack_layer_dict(ldict: dict[str, Any]) -> None:
        """Build multi-projection packed A-matrix tuples and rebind base A entries as slices."""
        for k in _INTERNAL_PACK_KEYS:
            ldict.pop(k, None)

        if "linear_attn.in_proj_qkv" in ldict and "linear_attn.in_proj_z" in ldict:
            aq, bq, fq = ldict["linear_attn.in_proj_qkv"]
            az, bz, fz = ldict["linear_attn.in_proj_z"]
            rq = aq.shape[1]
            a_cat = torch.cat([aq, az], dim = 1).contiguous()
            bq_c = bq.contiguous()
            bz_c = bz.contiguous()
            ldict["linear_attn.in_proj_qkv"] = (a_cat[:, :rq], bq_c, fq)
            ldict["linear_attn.in_proj_z"] = (a_cat[:, rq:], bz_c, fz)
            ldict["_gdn_qkvz_pack"] = (a_cat, bq_c, bz_c, rq, bool(fq or fz))

        if "self_attn.q_proj" in ldict and "self_attn.k_proj" in ldict and "self_attn.v_proj" in ldict:
            aq, bq, fq = ldict["self_attn.q_proj"]
            ak, bk, fk = ldict["self_attn.k_proj"]
            av, bv, fv = ldict["self_attn.v_proj"]
            rq, rk = aq.shape[1], ak.shape[1]
            a_cat = torch.cat([aq, ak, av], dim = 1).contiguous()
            bq_c = bq.contiguous()
            bk_c = bk.contiguous()
            bv_c = bv.contiguous()
            ldict["self_attn.q_proj"] = (a_cat[:, :rq], bq_c, fq)
            ldict["self_attn.k_proj"] = (a_cat[:, rq : rq + rk], bk_c, fk)
            ldict["self_attn.v_proj"] = (a_cat[:, rq + rk :], bv_c, fv)
            ldict["_attn_qkv_pack"] = (a_cat, bq_c, bk_c, bv_c, rq, rk, bool(fq or fk or fv))

        if "mlp.shared_expert.gate_proj" in ldict and "mlp.shared_expert.up_proj" in ldict:
            ag, bg, fg = ldict["mlp.shared_expert.gate_proj"]
            au, bu, fu = ldict["mlp.shared_expert.up_proj"]
            rg = ag.shape[1]
            a_cat = torch.cat([ag, au], dim = 1).contiguous()
            bg_c = bg.contiguous()
            bu_c = bu.contiguous()
            ldict["mlp.shared_expert.gate_proj"] = (a_cat[:, :rg], bg_c, fg)
            ldict["mlp.shared_expert.up_proj"] = (a_cat[:, rg:], bu_c, fu)
            ldict["_se_gu_pack"] = (a_cat, bg_c, bu_c, rg, bool(fg or fu))

    @classmethod
    def from_env(cls, config: Config) -> LoopAdapter | None:
        cfg = LoopAdapterConfig.from_env()
        if cfg is None:
            return None

        num_layers = int(getattr(config, "num_hidden_layers", 0))
        if num_layers > 0 and cfg.core_end > num_layers:
            raise ValueError(f"Loop core_end={cfg.core_end} exceeds model num_hidden_layers={num_layers}")
        ple_ids = list(getattr(config, "ple_layer_ids", None) or [])
        for pid in ple_ids:
            if (int(pid) - 1) >= cfg.core_start:
                raise ValueError(
                    f"PLE layer {pid} (0-indexed {int(pid) - 1}) must precede loop core_start={cfg.core_start}"
                )

        hidden_size = int(getattr(config, "hidden_size"))
        hc_count = int(getattr(config, "hc_mult", getattr(config, "hc_count", 4)))
        eps = float(getattr(config, "rms_norm_eps", 1e-6))
        return cls(cfg, hidden_size = hidden_size, hc_count = hc_count, rms_norm_eps = eps)

    def attach_to_qwen4_blocks(self, modules: list[Any]) -> None:
        """Tag target Linear submodules in core and coda blocks with loop_lora_key."""
        cs, ce = self.cfg.core_start, self.cfg.core_end
        coda_end = ce + self.cfg.coda_lora_layers
        for mod in modules:
            lid = getattr(mod, "layer_idx", None)
            if lid is None or lid < 0 or not (cs <= lid < coda_end):
                continue
            attn = getattr(mod, "attn", None)
            if attn is not None:
                for attr, lkey in (
                    ("qkv_proj", "linear_attn.in_proj_qkv"),
                    ("z_proj", "linear_attn.in_proj_z"),
                    ("b_proj", "linear_attn.in_proj_b"),
                    ("a_proj", "linear_attn.in_proj_a"),
                    ("o_proj", "linear_attn.out_proj"),
                ):
                    if hasattr(attn, attr) and hasattr(attn, "conv1d_weight"):
                        lin = getattr(attn, attr)
                        if lin is not None:
                            lin.loop_lora_key = lkey
                if not hasattr(attn, "conv1d_weight"):
                    for attr, lkey in (
                        ("q_proj", "self_attn.q_proj"),
                        ("k_proj", "self_attn.k_proj"),
                        ("v_proj", "self_attn.v_proj"),
                        ("o_proj", "self_attn.o_proj"),
                    ):
                        lin = getattr(attn, attr, None)
                        if lin is not None:
                            lin.loop_lora_key = lkey
            mlp = getattr(mod, "mlp", None)
            if mlp is not None:
                rg = getattr(mlp, "routing_gate", None)
                if rg is not None:
                    rg.loop_lora_key = "mlp.gate"
                se = getattr(mlp, "shared_experts", None)
                if se is not None:
                    for list_attr, lkey in (
                        ("gates", "mlp.shared_expert.gate_proj"),
                        ("ups", "mlp.shared_expert.up_proj"),
                        ("downs", "mlp.shared_expert.down_proj"),
                    ):
                        lst = getattr(se, list_attr, None)
                        if lst and len(lst) == 1:
                            lst[0].loop_lora_key = lkey
            self.attached_blocks.append(mod)

    def vram_bytes(self) -> int:
        seen: set[tuple[int, int]] = set()
        total = self._merged_extra_bytes

        def _add_tensor(t: torch.Tensor | None) -> None:
            nonlocal total
            if t is None:
                return
            st = t.untyped_storage()
            key = (st.data_ptr(), st.nbytes())
            if key not in seen:
                seen.add(key)
                total += st.nbytes()

        for p in list(self.workspace_entries.parameters()) + list(self.workspace_entries.buffers()):
            _add_tensor(p)
        for p in list(self.cross_pass_mixers.parameters()) + list(self.cross_pass_mixers.buffers()):
            _add_tensor(p)
        for ma in self.mix_a_all:
            _add_tensor(ma)
        for ldict in self.layer_loras.values():
            for k, val in ldict.items():
                if k in _INTERNAL_PACK_KEYS:
                    _add_tensor(val[0])
                else:
                    _add_tensor(val[0])
                    _add_tensor(val[1])
        return total

    def to(self, device: torch.device | str) -> LoopAdapter:
        dev = torch.device(device)
        self.workspace_entries.to(dev)
        self.cross_pass_mixers.to(dev)
        self.mix_a_all = [ma.to(dev) for ma in self.mix_a_all]
        for p_idx, pass_mixers in enumerate(self.cross_pass_mixers):
            ma_all = self.mix_a_all[p_idx]
            offset = 0
            for mx in pass_mixers:
                r = mx.rank
                mx._mix_a_view = ma_all[:, offset : offset + r]
                offset += r
        for ldict in self.layer_loras.values():
            for k, val in list(ldict.items()):
                if k in _INTERNAL_PACK_KEYS:
                    continue
                ldict[k] = (val[0].to(dev), val[1].to(dev), val[2])
            self._pack_layer_dict(ldict)
        for blk in self.attached_blocks:
            mlp = getattr(blk, "mlp", None)
            if mlp is not None and hasattr(mlp, "_loop_split_perm_t"):
                mlp._loop_split_perm_t = None
        self.device = dev
        return self

    def premerge_static_projections(self) -> tuple[int, int]:
        """Merge small router gates and FP16 GDN b/a LoRAs into per-instance weights once loaded."""
        cs, ce, T = self.cfg.core_start, self.cfg.core_end, self.cfg.num_passes
        merged_routers = 0
        merged_ba = 0
        extra_bytes = 0

        for blk in self.attached_blocks:
            lid = getattr(blk, "layer_idx", None)
            if lid is None or lid < 0:
                continue
            instances = range(1, T) if cs <= lid < ce else (0,)

            mlp = getattr(blk, "mlp", None)
            rcfg = getattr(mlp, "routing_cfg", None) if mlp is not None else None
            if rcfg is not None and getattr(mlp, "router_type", None) == "std":
                perm_t = None
                if getattr(mlp, "cpu_split_first", None) is not None and getattr(mlp, "_split_perm", None) is not None:
                    perm_t = torch.tensor(mlp._split_perm, dtype = torch.long, device = rcfg.gate_tensor.device)
                for inst in instances:
                    ll = self.layer_loras.get((lid, inst))
                    if not ll or "mlp.gate" not in ll:
                        continue
                    a_t, b_eff_t, _ = ll.pop("mlp.gate")
                    b_use = b_eff_t.to(rcfg.gate_tensor.device)[:, perm_t] if perm_t is not None else b_eff_t.to(rcfg.gate_tensor.device)
                    merged_w = (rcfg.gate_tensor.float() + (a_t.to(rcfg.gate_tensor.device).float() @ b_use.float())).half().contiguous()
                    if inst == 0:
                        if self.cfg.t1_skip_coda:
                            mlp._loop_base_routing_cfg = replace(rcfg)
                            extra_bytes += merged_w.numel() * merged_w.element_size()
                        rcfg.gate_tensor = merged_w
                        rcfg.gate_tensor_t = None
                        rcfg.gate_i8 = None
                        rcfg.gate_sb = None
                    else:
                        if not hasattr(mlp, "_loop_routing_cfgs"):
                            mlp._loop_routing_cfgs = {}
                        mlp._loop_routing_cfgs[inst] = replace(
                            rcfg,
                            gate_tensor = merged_w,
                            gate_tensor_t = None,
                            gate_i8 = None,
                            gate_sb = None,
                        )
                        extra_bytes += merged_w.numel() * merged_w.element_size()
                    merged_routers += 1

            attn = getattr(blk, "attn", None)
            if (
                attn is not None and
                getattr(attn, "b_proj", None) is not None and getattr(attn, "a_proj", None) is not None and
                attn.b_proj.quant_type == "fp16" and attn.a_proj.quant_type == "fp16" and
                attn.b_proj.inner.get_bias_tensor() is None and attn.a_proj.inner.get_bias_tensor() is None
            ):
                wb_base = None
                wa_base = None
                for inst in instances:
                    ll = self.layer_loras.get((lid, inst))
                    if not ll:
                        continue
                    pb = ll.get("linear_attn.in_proj_b")
                    pa = ll.get("linear_attn.in_proj_a")
                    if pb is None and pa is None:
                        continue
                    if wb_base is None:
                        wb_base = attn.b_proj.inner.get_weight_tensor().float()
                        wa_base = attn.a_proj.inner.get_weight_tensor().float()
                    wb = wb_base + ((pb[0].to(wb_base.device).float() @ pb[1].to(wb_base.device).float()) if pb is not None else 0.0)
                    wa = wa_base + ((pa[0].to(wa_base.device).float() @ pa[1].to(wa_base.device).float()) if pa is not None else 0.0)
                    ll.pop("linear_attn.in_proj_b", None)
                    ll.pop("linear_attn.in_proj_a", None)
                    ba_merged = torch.cat([wb, wa], dim = -1).half().contiguous()
                    if not hasattr(attn, "_loop_ba_weights"):
                        attn._loop_ba_weights = {}
                    attn._loop_ba_weights[inst] = ba_merged
                    extra_bytes += ba_merged.numel() * ba_merged.element_size()
                    merged_ba += 1

        self._merged_extra_bytes = extra_bytes
        return merged_routers, merged_ba

    def load_for_model(self, model: Model) -> None:
        core_dev = None
        for m in model.modules:
            if getattr(m, "layer_idx", None) == self.cfg.core_start and getattr(m, "device", None) is not None:
                core_dev = m.device
                break
        if core_dev is None:
            core_dev = getattr(model, "output_device", None) or torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.to(core_dev)
        merged_r, merged_ba = self.premerge_static_projections()
        mb = self.vram_bytes() / (1024.0 * 1024.0)
        eff_layers = getattr(model.config, "num_hidden_layers", 48) + (self.cfg.num_passes - 1) * (self.cfg.core_end - self.cfg.core_start)
        extras = [f"mixers={len(self.mixer_step_map)}"]
        if self.cfg.delta_rms_match or self.cfg.s_hat_mode != "mul_ref_rms":
            extras.append(f"s_hat={self.cfg.s_hat_mode}")
            if self.cfg.delta_rms_match:
                extras.append("v4_rms=1")
        if self.cfg.loop_cd_delta_min > 0.0 or self.cfg.loop_cd_delta_max > 0.0:
            extras.append(f"cd_tr=({self.cfg.loop_cd_delta_min},{self.cfg.loop_cd_delta_max})")
        if self.cfg.loop_cd_think_only:
            extras.append("cd_think_only=1")
        if self.cfg.adaptive_think:
            extras.append("adaptive_think=1")
        if self.cfg.adaptive_post_think:
            extras.append("adaptive_post_think=1")
        if self.cfg.t1_skip_coda:
            extras.append("t1_skip_coda=1")
        extra_str = (", " + ", ".join(extras)) if extras else ""
        print(
            f" -- LoopAdapter loaded on {core_dev}: T={self.cfg.num_passes} "
            f"(core [{self.cfg.core_start}..{self.cfg.core_end}), eff_layers={eff_layers}, "
            f"coda={self.cfg.coda_lora_layers}, omega={self.cfg.loop_cd_omega}, "
            f"merged_routers={merged_r}, merged_ba={merged_ba}, {mb:.1f} MiB{extra_str})",
            flush = True,
        )

    def unload(self) -> None:
        for blk in self.attached_blocks:
            mlp = getattr(blk, "mlp", None)
            if mlp is not None:
                if hasattr(mlp, "_loop_routing_cfgs"):
                    mlp._loop_routing_cfgs = {}
                if hasattr(mlp, "_loop_base_routing_cfg"):
                    mlp._loop_base_routing_cfg = None
            attn = getattr(blk, "attn", None)
            if attn is not None and hasattr(attn, "_loop_ba_weights"):
                attn._loop_ba_weights = {}
        self._merged_extra_bytes = 0
        self.to("cpu")
        self.device = None

    def get_layer_loras(self, layer_idx: int | None, instance: int) -> dict[str, Any] | None:
        if layer_idx is None or layer_idx < 0:
            return None
        return self.layer_loras.get((layer_idx, instance))

    def apply_workspace_entry_with_unit(
        self,
        pass_idx: int,
        anchor: torch.Tensor,
        s_prev: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.device is not None:
            if anchor.device != self.device:
                anchor = anchor.to(self.device)
            if s_prev.device != self.device:
                s_prev = s_prev.to(self.device)
        return self.workspace_entries[pass_idx - 1].forward_with_unit(anchor, s_prev)

    def apply_workspace_entry(self, pass_idx: int, anchor: torch.Tensor, s_prev: torch.Tensor) -> torch.Tensor:
        out, _ = self.apply_workspace_entry_with_unit(pass_idx, anchor, s_prev)
        return out

    def prepare_pass_mixers(self, pass_idx: int, m_prev_unit: torch.Tensor) -> torch.Tensor:
        """Project m_prev_unit once across all active core mixer A matrices for this pass."""
        ma = self.mix_a_all[pass_idx - 1]
        if ma.shape[1] == 0:
            return torch.empty((m_prev_unit.shape[0], 0), dtype = ma.dtype, device = ma.device)
        if m_prev_unit.device != ma.device:
            m_prev_unit = m_prev_unit.to(ma.device)
        return m_prev_unit @ ma

    def apply_cross_pass_mixer_prepared(
        self,
        pass_idx: int,
        step_idx: int,
        x: torch.Tensor,
        h_all: torch.Tensor,
    ) -> torch.Tensor:
        packed_idx = self.mixer_step_map.get(step_idx)
        if packed_idx is None:
            return x
        mx = self.cross_pass_mixers[pass_idx - 1][packed_idx]
        if self.device is not None and x.device != self.device:
            x = x.to(self.device)
        r = mx.rank
        h_step = h_all[:, packed_idx * r : (packed_idx + 1) * r]
        return mx.forward_from_latent(x, h_step)

    def apply_cross_pass_mixer(self, pass_idx: int, step_idx: int, x: torch.Tensor, m_prev: torch.Tensor) -> torch.Tensor:
        packed_idx = self.mixer_step_map.get(step_idx)
        if packed_idx is None:
            return x
        mx = self.cross_pass_mixers[pass_idx - 1][packed_idx]
        ma_all = self.mix_a_all[pass_idx - 1]
        r = mx.rank
        ma = ma_all[:, packed_idx * r : (packed_idx + 1) * r]
        if self.device is not None:
            if x.device != self.device:
                x = x.to(self.device)
            if m_prev.device != self.device:
                m_prev = m_prev.to(self.device)
        return mx.forward_with_mix_a(x, m_prev, ma)

    def apply_loop_cd(
        self,
        m_cur: torch.Tensor,
        m_ref: torch.Tensor,
        *,
        row_omega_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return apply_loop_cd_hidden(
            m_cur,
            m_ref,
            self.cfg.loop_cd_omega,
            rms_match = self.cfg.loop_cd_rms_match,
            outlier_rms_thresh = self.cfg.loop_cd_outlier_thresh,
            delta_min = self.cfg.loop_cd_delta_min,
            delta_max = self.cfg.loop_cd_delta_max,
            row_omega_scale = row_omega_scale,
            rms_mode = self.cfg.loop_cd_rms_mode,
            hc_count = self.hc_count,
        )
