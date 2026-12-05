"""Regression tests for EXL3 trellis pack/unpack bit-exactness across all K = 1..8."""

import numpy as np
import pytest
import torch


def _cpu_pack_trellis_ref(unpacked_i16: torch.Tensor, K: int) -> torch.Tensor:
    """Reference CPU bit-packer matching pack_trellis_kernel's MSB-first + SWAP16 layout."""
    u = unpacked_i16.cpu().numpy().astype(np.uint32)
    mask = (1 << K) - 1
    syms = u & mask  # (R, C, 256)
    R, C, _ = syms.shape
    packed_words = 16 * K
    s_packed = np.zeros((R, C, packed_words), dtype=np.uint16)

    for w_idx in range(packed_words):
        bit_lo = w_idx * 16
        bit_hi = bit_lo + 16
        i_start = bit_lo // K
        i_end = (bit_hi - 1) // K
        acc = np.zeros((R, C), dtype=np.uint32)
        for i in range(i_start, i_end + 1):
            shift = bit_hi - (i + 1) * K
            if shift >= 0:
                acc |= syms[:, :, i] << shift
            else:
                acc |= syms[:, :, i] >> (-shift)
        s_packed[:, :, w_idx] = (acc & 0xFFFF).astype(np.uint16)

    # SWAP16 swaps adjacent uint16 words within each uint32
    swapped = s_packed.reshape(R, C, packed_words // 2, 2)[:, :, :, ::-1].reshape(R, C, packed_words)
    return torch.from_numpy(swapped.view(np.int16))


def _make_ring_indices(rows: int, cols: int, K: int, seed: int) -> torch.Tensor:
    """Build valid circular 16-bit trellis words from random K-bit transition symbols."""
    rng = np.random.default_rng(seed)
    syms = rng.integers(0, 1 << K, size=(rows, cols, 256), dtype=np.uint32)
    words = np.zeros((rows, cols, 256), dtype=np.uint32)
    # Build each 16-bit trellis state ending with symbol i (most recent symbol in lowest K bits)
    steps = (16 + K - 1) // K
    for i in range(256):
        w = np.zeros((rows, cols), dtype=np.uint32)
        for s in range(steps - 1, -1, -1):
            w = (w << K) | syms[:, :, (i - s) % 256]
        words[:, :, i] = w & 0xFFFF
    return torch.from_numpy(words.astype(np.uint16).view(np.int16))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA/ROCm GPU required")
@pytest.mark.parametrize("K", list(range(1, 9)))
def test_pack_unpack_trellis_roundtrip_all_k(K: int):
    from exllamav3.ext import exllamav3_ext as ext

    rows, cols = 16, 12
    unpacked = _make_ring_indices(rows, cols, K, seed=100 + K).cuda()
    packed = torch.empty((rows, cols, 16 * K), dtype=torch.int16, device="cuda")
    roundtrip = torch.empty_like(unpacked)

    ext.pack_trellis(packed, unpacked, K)
    ext.unpack_trellis(roundtrip, packed, K)
    torch.cuda.synchronize()

    ref_packed = _cpu_pack_trellis_ref(unpacked, K)
    assert torch.equal(packed.cpu(), ref_packed), f"pack_trellis K={K} diverged from CPU bit-packer reference"
    assert torch.equal(roundtrip, unpacked), f"unpack(pack) K={K} did not round-trip bit-for-bit"
