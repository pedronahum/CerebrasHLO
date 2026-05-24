#!/usr/bin/env cs_python
"""CerebrasHLO chained 3-gemm chain (slice 2b.3 chained, task #28).

Verifies the N=3 path through the front door:
    Y3 = ((A1@B1 + D1) @ B2 + D2) @ B3 + D3

The manifest carries num_chained_blocks, block_origins[], consumers[] and
the host runner threads all N B's + the per-consumer D's, then reads the
terminal consumer's Y.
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
    N = m["num_chained_blocks"]
    M = N_dim = Mt * P
    block_origins = m["block_origins"]
    consumers = m["consumers"]
    print(f"[chained-3] P={P}  tile=({Mt},{Kt},{Nt})  M=K=N={M}  N_blocks={N}")
    for i in range(N):
        print(f"[chained-3]   block{i}@{tuple(block_origins[i])} -> cons{i}@{tuple(consumers[i])}")

    rng = np.random.default_rng(0)
    A1 = rng.random((M, M), dtype=np.float32)
    Bs = [rng.random((M, M), dtype=np.float32) for _ in range(N)]
    Ds = [rng.random((M, M), dtype=np.float32) for _ in range(N)]

    with CerebrasRuntime(args.artifact, cmaddr=args.cmaddr) as rt:
        # A only for block 0.
        rt.h2d("A", to_cliff(A1, P, P), P, P, Mt * Kt,
               x=block_origins[0][0], y=block_origins[0][1])
        for i in range(N):
            rt.h2d("B", to_cliff(Bs[i], P, P), P, P, Kt * Nt,
                   x=block_origins[i][0], y=block_origins[i][1])
            rt.h2d("D", to_snake(Ds[i], P, Mt, Nt), 1, 1, M * M,
                   x=consumers[i][0], y=consumers[i][1])

        rt.launch(m["launch"])

        flat = rt.d2h("Y", 1, 1, M * M, dtype=np.float32,
                      x=consumers[-1][0], y=consumers[-1][1])
        Y = from_snake(flat, P, Mt, Nt, M, M)

    # Reference: chain of (matmul, add).
    Y_ref = A1
    for i in range(N):
        Y_ref = Y_ref @ Bs[i] + Ds[i]
    err = float(np.max(np.abs(Y - Y_ref)))
    np.testing.assert_allclose(Y_ref, Y, rtol=1e-4, atol=1e-4)
    print(f"[chained-3] parity OK — max abs error {err:.3e}")
    print(f"[chained-3] SUCCESS — N={N} chained spatial gemms end to end")
    return 0


if __name__ == "__main__":
    sys.exit(main())
