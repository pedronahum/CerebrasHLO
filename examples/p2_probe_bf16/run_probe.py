#!/usr/bin/env cs_python
"""Verify storage-bf16 round-trip on the WSE-3 simulator.

Single-PE kernel: Y[i] = bf16(2.0 * bf16_to_f32(X[i])). Host sends
X as numpy uint16 (the bf16 bit pattern; 2 bytes/element), device
widens to f32 via @bitcast(f32, u16 << 16), doubles, narrows back to
bf16 via RNE, writes Y as uint16. Host receives Y as uint16, widens
back to f32 for the parity check, and compares against the numpy
reference (which does the same round-trip).
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "runtime"))

import numpy as np  # noqa: E402
from cerebrashlo.sdk_runtime import CerebrasRuntime  # noqa: E402
from cerebrashlo.precision import round_bf16  # noqa: E402


def bf16_pack_u32(arr_f32: np.ndarray) -> np.ndarray:
    """Round to bf16, pack two bf16 per uint32 (low half = even index,
    high half = odd). Returns a uint32 array of length len(arr)//2,
    suitable for the SDK's MEMCPY_32BIT path."""
    assert arr_f32.size % 2 == 0
    rounded = round_bf16(arr_f32)
    bf16_bits = (rounded.view(np.uint32) >> np.uint32(16)).astype(np.uint32)
    lo = bf16_bits[0::2]
    hi = bf16_bits[1::2] << np.uint32(16)
    return (lo | hi).astype(np.uint32)


def bf16_unpack_u32(words: np.ndarray, n: int) -> np.ndarray:
    """Inverse of bf16_pack_u32: returns a length-n f32 array (widened)."""
    lo = (words & np.uint32(0xFFFF)).astype(np.uint32)
    hi = (words >> np.uint32(16)) & np.uint32(0xFFFF)
    bf16_bits = np.empty(n, dtype=np.uint32)
    bf16_bits[0::2] = lo
    bf16_bits[1::2] = hi
    return (bf16_bits << np.uint32(16)).view(np.float32)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact", required=True)
    args = ap.parse_args()

    N = 16
    N_U32 = N // 2
    rng = np.random.default_rng(0)
    X_f32 = rng.random((N,), dtype=np.float32) * 10.0  # mix of magnitudes
    X_packed = bf16_pack_u32(X_f32)
    assert X_packed.shape == (N_U32,)

    print(f"[bf16-probe] N={N} ({N_U32} u32 words, 2 bf16/word) — MEMCPY_32BIT")
    print(f"[bf16-probe] X[0:4] f32={X_f32[:4]}")
    print(f"[bf16-probe] packed X[0:2] u32 hex="
          f"{[hex(int(v)) for v in X_packed[:2]]}")

    with CerebrasRuntime(args.artifact) as rt:
        rt.h2d("X", X_packed, 1, 1, N_U32, x=0, y=0)
        rt.launch("main")
        Y_packed = rt.d2h("Y", 1, 1, N_U32, dtype=np.uint32, x=0, y=0)

    Y = bf16_unpack_u32(Y_packed, N)
    # Numpy reference: same round-trip — round X to bf16, double, round back.
    Y_ref = round_bf16(round_bf16(X_f32) * 2.0)

    err = float(np.max(np.abs(Y - Y_ref)))
    print(f"[bf16-probe] Y[0:4]     = {Y[:4]}")
    print(f"[bf16-probe] Y_ref[0:4] = {Y_ref[:4]}")
    np.testing.assert_array_equal(Y, Y_ref)
    print(f"[bf16-probe] SUCCESS — bit-exact bf16 round-trip "
          f"({N} elements, max abs error {err:.3e})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
