#!/usr/bin/env cs_python
"""CerebrasHLO P3 sub-rect SUMMA with post-SUMMA gather — run + verify.

Inputs A, B go in cliff-distributed across the P×P sub-block at origin
(Cb, Rb) — same as run_subrect.py. After SUMMA finishes, each PE chains
its C_tile along the snake onto PE(Cb, Rb), which now exports `C_full`
holding the full M×N result in snake order. The host reads `C_full` from
PE(Cb, Rb) and reorders by snake-k -> cliff-(row, col).
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "runtime"))

import numpy as np  # noqa: E402
from cerebrashlo.sdk_runtime import CerebrasRuntime  # noqa: E402
from cerebrashlo.distribution import to_cliff  # noqa: E402


def snake(k, P):
    r, w = k // P, k % P
    return (w if r % 2 == 0 else P - 1 - w), r


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--cmaddr", default=None)
    args = ap.parse_args()

    m = json.loads(Path(args.manifest).read_text())
    P = m["grid"][0]
    Mt, Kt, Nt = m["tile"]["Mt"], m["tile"]["Kt"], m["tile"]["Nt"]
    M, K, N = Mt * P, Kt * P, Nt * P
    Cb, Rb = m["origin"]
    print(f"[p3-gather] SUMMA {P}x{P} at ({Cb},{Rb}); gather C onto PE({Cb},{Rb})")

    np.random.seed(7)
    A = np.random.rand(M, K).astype(np.float32)
    B = np.random.rand(K, N).astype(np.float32)

    with CerebrasRuntime(args.artifact, cmaddr=args.cmaddr) as rt:
        rt.h2d("A", to_cliff(A, P, P), P, P, Mt * Kt, x=Cb, y=Rb)
        rt.h2d("B", to_cliff(B, P, P), P, P, Kt * Nt, x=Cb, y=Rb)
        rt.launch(m["launch"])
        # The whole result lives on PE(Cb, Rb)'s gather_buf, in snake order.
        c_flat = rt.d2h("C_full", 1, 1, M * N, dtype=np.float32, x=Cb, y=Rb)

    # snake order -> cliff (row, col) reorder. SUMMA assigns C_tile at PE
    # (col, row) to block C[row*Mt:(row+1)*Mt, col*Nt:(col+1)*Nt]. Each
    # C_tile is stored column-major on the device (see distribution.py +
    # spatial_gemm_subrect/pe.csl), so the slab of Mt*Nt elements reshapes
    # as (Nt, Mt) and transposes back to (Mt, Nt).
    C = np.zeros((M, N), dtype=np.float32)
    for k in range(P * P):
        col, row = snake(k, P)
        slab = c_flat[k * Mt * Nt:(k + 1) * Mt * Nt].reshape(Nt, Mt).T
        C[row * Mt:(row + 1) * Mt, col * Nt:(col + 1) * Nt] = slab

    C_ref = A @ B
    max_abs = float(np.max(np.abs(C - C_ref)))
    np.testing.assert_allclose(C_ref, C, rtol=1e-5, atol=1e-6)
    print(f"[p3-gather] numeric parity OK — max abs error {max_abs:.3e}")
    print(f"[p3-gather] SUCCESS — post-SUMMA on-fabric gather to one PE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
