"""Unit and GPU tests for Model vision thread-BLAS pre-warming and VRAM empty_cache guard."""
import os
import sys
import threading
from types import SimpleNamespace
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import exllamav3.model.model as model_mod
from exllamav3.model.model import Model, _blas_warmed_threads, _warm_thread_blas


def test_text_model_forward_skips_vision_guard(monkeypatch):
    """Text component forward bypasses _vision_forward_lock, empty_cache, and BLAS pre-warm."""
    m = Model.__new__(Model)
    m.component = "text"
    m.active_devices = [torch.device("cpu")]

    empty_calls = []
    warm_calls = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: empty_calls.append(True))
    monkeypatch.setattr(model_mod, "_warm_thread_blas", lambda d: warm_calls.append(d))
    monkeypatch.setattr(m, "_forward_impl", lambda ids, params: ids + 1)

    out = m.forward(torch.tensor([1, 2]))
    assert torch.equal(out, torch.tensor([2, 3]))
    assert not empty_calls
    assert not warm_calls


def test_vision_model_forward_clears_cache_and_warms_once_per_thread(monkeypatch):
    """Vision forward serializes, clears PyTorch cache before/after, and caches per-thread BLAS warm."""
    m = Model.__new__(Model)
    m.component = "vision"
    m.active_devices = [torch.device("cuda", 0)]

    events = []
    ext_calls = []
    mm_calls = []

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: events.append("empty"))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda dev=None: None)
    monkeypatch.setattr(torch, "zeros", lambda shape, dtype=None, device=None: SimpleNamespace(shape=shape))
    monkeypatch.setattr(torch, "mm", lambda a, b: mm_calls.append((a, b)) or a)

    fake_ext = SimpleNamespace(hgemm=lambda a, b, c: ext_calls.append((a, b, c)))
    import exllamav3.ext as ext_pkg
    monkeypatch.setattr(ext_pkg, "exllamav3_ext", fake_ext)

    tid = threading.get_ident()
    _blas_warmed_threads.discard((tid, 0))

    monkeypatch.setattr(m, "_forward_impl", lambda ids, params: events.append("fwd") or ids)
    m.forward(torch.tensor([42]))
    assert events == ["empty", "fwd", "empty"]
    assert len(ext_calls) == 1
    assert len(mm_calls) == 1
    assert (tid, 0) in _blas_warmed_threads

    # Second call on the same thread skips redundant BLAS initialization
    events.clear()
    m.forward(torch.tensor([42]))
    assert events == ["empty", "fwd", "empty"]
    assert len(ext_calls) == 1
    assert len(mm_calls) == 1

    # Cache is still cleared in finally: if forward raises
    events.clear()
    def _boom(ids, params):
        events.append("boom")
        raise RuntimeError("boom")
    monkeypatch.setattr(m, "_forward_impl", _boom)
    with pytest.raises(RuntimeError, match="boom"):
        m.forward(torch.tensor([42]))
    assert events == ["empty", "boom", "empty"]

    _blas_warmed_threads.discard((tid, 0))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
def test_gpu_warm_thread_blas():
    """Real ROCm/CUDA _warm_thread_blas runs ext.hgemm + torch.mm and caches thread key."""
    dev = torch.device("cuda:0")
    tid = threading.get_ident()
    _blas_warmed_threads.discard((tid, 0))

    _warm_thread_blas(dev)
    assert (tid, 0) in _blas_warmed_threads
