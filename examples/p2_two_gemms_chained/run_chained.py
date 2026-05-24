#!/usr/bin/env cs_python
"""CerebrasHLO chained gemm₁ → consumer₁ → gemm₂ → consumer₂ (slice 2b.3 chained).

Two PxP SUMMA blocks stacked vertically.  Block 2's A operand arrives via
an inter-block route from consumer 1's output (no host h2d of A2). The
scatter FSM on block 2 redistributes that incoming stream across block 2's
PEs before SUMMA fires; runtime route reset then flips the snake hops from
SCATTER (forward) to GATHER (backward) so the same colours serve the
post-SUMMA gather on block 2.

Reference computation:
   Y2 = (A1 @ B1 + D1) @ B2 + D2

Both consumers are @add for this MVP.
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


def to_snake(mat, P, Mt, Nt):
    flat = np.zeros(mat.size, dtype=mat.dtype)
    for k in range(P * P):
        col, row = snake(k, P)
        slab = mat[row * Mt:(row + 1) * Mt, col * Nt:(col + 1) * Nt]
        flat[k * Mt * Nt:(k + 1) * Mt * Nt] = slab.T.ravel()
    return flat


def from_snake(flat, P, Mt, Nt, M, N):
    out = np.zeros((M, N), dtype=flat.dtype)
    for k in range(P * P):
        col, row = snake(k, P)
        slab = flat[k * Mt * Nt:(k + 1) * Mt * Nt].reshape(Nt, Mt).T
        out[row * Mt:(row + 1) * Mt, col * Nt:(col + 1) * Nt] = slab
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--cmaddr", default=None)
    args = ap.parse_args()

    m = json.loads(Path(args.manifest).read_text())
    P = m["P"]
    Mt, Kt, Nt = m["Mt"], m["Kt"], m["Nt"]
    M, K, N = Mt * P, Kt * P, Nt * P
    Cb1, Rb1 = m["block1_origin"]
    Cb2, Rb2 = m["block2_origin"]
    consumer1 = m["consumer1"]
    consumer2 = m["consumer2"]
    print(f"[chained] P={P}  tile=({Mt},{Kt},{Nt})  M=K=N={M}")
    print(f"[chained] block1@({Cb1},{Rb1}) -> consumer1@{tuple(consumer1)}")
    print(f"[chained] block2@({Cb2},{Rb2}) -> consumer2@{tuple(consumer2)}")

    rng = np.random.default_rng(0)
    A1 = rng.random((M, K), dtype=np.float32)
    B1 = rng.random((K, N), dtype=np.float32)
    D1 = rng.random((M, N), dtype=np.float32)
    B2 = rng.random((K, N), dtype=np.float32)  # block 2's K = block 1's N = N
    D2 = rng.random((M, N), dtype=np.float32)

    with CerebrasRuntime(args.artifact, cmaddr=args.cmaddr) as rt:
        # Block 1: full h2d.
        rt.h2d("A", to_cliff(A1, P, P), P, P, Mt * Kt, x=Cb1, y=Rb1)
        rt.h2d("B", to_cliff(B1, P, P), P, P, Kt * Nt, x=Cb1, y=Rb1)
        # Consumer 1: D1 in snake order.
        rt.h2d("D", to_snake(D1, P, Mt, Nt), 1, 1, M * N,
               x=consumer1[0], y=consumer1[1])
        # Block 2: only B (no A — comes via inter route).
        rt.h2d("B", to_cliff(B2, P, P), P, P, Kt * Nt, x=Cb2, y=Rb2)
        # Consumer 2: D2 in snake order.
        rt.h2d("D", to_snake(D2, P, Mt, Nt), 1, 1, M * N,
               x=consumer2[0], y=consumer2[1])

        rt.launch(m["launch"])

        flat = rt.d2h("Y", 1, 1, M * N, dtype=np.float32,
                      x=consumer2[0], y=consumer2[1])
        Y2 = from_snake(flat, P, Mt, Nt, M, N)

    Y2_ref = (A1 @ B1 + D1) @ B2 + D2
    err = float(np.max(np.abs(Y2 - Y2_ref)))
    np.testing.assert_allclose(Y2_ref, Y2, rtol=1e-4, atol=1e-4)
    print(f"[chained] parity OK — max abs error {err:.3e}")
    print("[chained] SUCCESS — gemm₁ -> consumer₁ -> (inter route + scatter) -> gemm₂ -> consumer₂")
    return 0


if __name__ == "__main__":
    sys.exit(main())
