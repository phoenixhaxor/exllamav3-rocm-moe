from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class MTPAdapterConfig:
    ckpt_path: str
    hidden_size: int = 2560
    hc_mult: int = 4
    rank: int = 256
    max_steps: int = 4
    rms_norm_eps: float = 1e-6
    t2_only: bool = True
    scale: float = 1.0

    @classmethod
    def from_env(cls) -> MTPAdapterConfig | None:
        ckpt = os.environ.get("EXL3_MTP_ADAPTER", "").strip()
        if not ckpt:
            return None
        ckpt_file = Path(os.path.expanduser(ckpt))
        meta: dict[str, Any] = {}
        json_path = ckpt_file.with_suffix(".json")
        if json_path.is_file():
            with open(json_path, "r", encoding = "utf-8") as f:
                raw_json = json.load(f)
            if isinstance(raw_json, dict):
                meta = raw_json.get("mtp_adapter_config", raw_json)

        t2_raw = os.environ.get("EXL3_MTP_ADAPTER_T2_ONLY", "1").strip()
        scale_raw = os.environ.get("EXL3_MTP_ADAPTER_SCALE", "").strip()
        scale = float(scale_raw) if scale_raw else float(meta.get("scale", 1.0))

        return cls(
            ckpt_path = str(ckpt_file),
            hidden_size = int(meta.get("hidden_size", 2560)),
            hc_mult = int(meta.get("hc_mult", 4)),
            rank = int(meta.get("rank", 256)),
            max_steps = int(meta.get("max_steps", 4)),
            rms_norm_eps = float(meta.get("rms_norm_eps", 1e-6)),
            t2_only = (t2_raw != "0"),
            scale = scale,
        )


class MTPOutputAdapter(nn.Module):
    """Opt-in low-rank SwiGLU residual adapter over (stream stack, collapsed hidden) for T=2 MTP alignment."""

    def __init__(
        self,
        cfg: MTPAdapterConfig,
        *,
        weight_dtype: torch.dtype = torch.float16,
        trainable: bool = False,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.hidden_size = int(cfg.hidden_size)
        self.hc_mult = int(cfg.hc_mult)
        self.rank = int(cfg.rank)
        self.max_steps = max(1, int(cfg.max_steps))
        self.rms_norm_eps = float(cfg.rms_norm_eps)

        in_dim = (self.hc_mult + 1) * self.hidden_size
        bound = (2.0 / float(in_dim)) ** 0.5
        w_gu = torch.empty((in_dim, 2 * self.rank), dtype = weight_dtype).normal_(0.0, bound)
        w_dn = torch.zeros((self.rank, self.hidden_size), dtype = weight_dtype)
        s_gate = torch.ones((self.max_steps, self.rank), dtype = torch.float32)

        if trainable:
            self.w_gate_up = nn.Parameter(w_gu)
            self.w_down = nn.Parameter(w_dn)
            self.step_gate = nn.Parameter(s_gate)
        else:
            self.register_buffer("w_gate_up", w_gu)
            self.register_buffer("w_down", w_dn)
            self.register_buffer("step_gate", s_gate)

    def vram_bytes(self) -> int:
        seen: set[tuple[int, int]] = set()
        total = 0
        for t in (self.w_gate_up, self.w_down, self.step_gate):
            st = t.untyped_storage()
            key = (st.data_ptr(), st.nbytes())
            if key not in seen:
                seen.add(key)
                total += st.nbytes()
        return total

    def save_safetensors(self, path: str | Path, extra_meta: dict[str, Any] | None = None) -> None:
        import safetensors.torch as st_torch

        out_path = Path(path)
        out_path.parent.mkdir(parents = True, exist_ok = True)
        tensors = {
            "w_gate_up": self.w_gate_up.detach().cpu().to(torch.float16).contiguous(),
            "w_down": self.w_down.detach().cpu().to(torch.float16).contiguous(),
            "step_gate": self.step_gate.detach().cpu().to(torch.float32).contiguous(),
        }
        st_torch.save_file(tensors, str(out_path))
        meta = {
            "mtp_adapter_config": {
                "hidden_size": self.hidden_size,
                "hc_mult": self.hc_mult,
                "rank": self.rank,
                "max_steps": self.max_steps,
                "rms_norm_eps": self.rms_norm_eps,
            }
        }
        if extra_meta:
            meta.update(extra_meta)
        with open(out_path.with_suffix(".json"), "w", encoding = "utf-8") as f:
            json.dump(meta, f, indent = 2)

    @classmethod
    def load_from_ckpt(
        cls,
        cfg: MTPAdapterConfig,
        *,
        device: torch.device | str = "cpu",
        weight_dtype: torch.dtype = torch.float16,
    ) -> MTPOutputAdapter:
        import safetensors.torch as st_torch

        ckpt = Path(cfg.ckpt_path)
        if not ckpt.is_file():
            raise FileNotFoundError(f"EXL3_MTP_ADAPTER checkpoint not found: {cfg.ckpt_path}")
        tensors = st_torch.load_file(str(ckpt), device = "cpu")
        w_gu = tensors["w_gate_up"]
        w_dn = tensors["w_down"]
        s_gate = tensors["step_gate"]

        in_dim = w_gu.shape[0]
        rank = w_dn.shape[0]
        hidden_size = w_dn.shape[1]
        hc_mult = (in_dim // hidden_size) - 1
        max_steps = s_gate.shape[0]

        cfg.hidden_size = int(hidden_size)
        cfg.hc_mult = int(hc_mult)
        cfg.rank = int(rank)
        cfg.max_steps = int(max_steps)

        adapter = cls(cfg, weight_dtype = weight_dtype, trainable = False)
        with torch.no_grad():
            adapter.w_gate_up.copy_(w_gu.to(weight_dtype))
            adapter.w_down.copy_(w_dn.to(weight_dtype))
            adapter.step_gate.copy_(s_gate.float())
        return adapter.to(device)

    @classmethod
    def from_env(cls, device: torch.device | str = "cpu") -> MTPOutputAdapter | None:
        cfg = MTPAdapterConfig.from_env()
        if cfg is None:
            return None
        return cls.load_from_ckpt(cfg, device = device)

    def forward(
        self,
        stack: torch.Tensor,
        collapsed: torch.Tensor,
        step_idx: int | torch.Tensor = 0,
        row_scale: torch.Tensor | None = None,
        dropout_p: float = 0.0,
    ) -> torch.Tensor:
        scale = float(self.cfg.scale)
        if scale == 0.0:
            return collapsed

        bsz, seqlen = collapsed.shape[:2]
        sf = stack.float()
        cf = collapsed.float()

        u_stack = (sf * torch.rsqrt(torch.mean(sf * sf, dim = -1, keepdim = True) + self.rms_norm_eps)).reshape(
            bsz * seqlen, self.hc_mult * self.hidden_size
        )
        u_col = (cf * torch.rsqrt(torch.mean(cf * cf, dim = -1, keepdim = True) + self.rms_norm_eps)).reshape(
            bsz * seqlen, self.hidden_size
        )
        u = torch.cat([u_stack, u_col], dim = -1).to(self.w_gate_up.dtype)

        gu = u @ self.w_gate_up
        g, up = gu.chunk(2, dim = -1)
        if isinstance(step_idx, torch.Tensor):
            s_idx = step_idx.to(device = self.step_gate.device, dtype = torch.long).clamp(0, self.max_steps - 1)
            sg = self.step_gate[s_idx].reshape(bsz * seqlen, self.rank)
        else:
            s_idx = max(0, min(int(step_idx), self.max_steps - 1))
            sg = self.step_gate[s_idx]
        h = F.silu(g.float()) * up.float() * sg
        if dropout_p > 0.0 and self.training:
            h = F.dropout(h, p = float(dropout_p), training = True)

        delta = (h.to(self.w_down.dtype) @ self.w_down).float().reshape(bsz, seqlen, self.hidden_size)
        if scale != 1.0:
            delta = delta * scale
        if row_scale is not None:
            rs = row_scale.to(device = delta.device, dtype = torch.float32).view(bsz, 1, 1)
            delta = delta * rs
        return (cf + delta).to(collapsed.dtype)
