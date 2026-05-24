#!/usr/bin/env cs_python
"""CerebrasHLO chained gemm₁ → gelu → gemm₂ → add (slice 2b.3 chained).

Verifies the inter_out streaming path on pe_consumer_gelu.csl:
   Y2 = gelu(A1 @ B1) @ B2 + D2
Consumer 1 (gelu) has no host D operand — the manifest omits its dist.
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


# Match the CSL pe_consumer_gelu.csl formula exactly: y = x * sig(1.702*x).
def gelu_silu(x):
    return x * (1.0 / (1.0 + np.exp(-1.702 * x)))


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
    print(f"[chained-gelu] P={P}  tile=({Mt},{Kt},{Nt})  M=K=N={M}")
    print(f"[chained-gelu] block1@({Cb1},{Rb1}) -> gelu@{tuple(consumer1)}")
    print(f"[chained-gelu] block2@({Cb2},{Rb2}) -> add@{tuple(consumer2)}")

    rng = np.random.default_rng(0)
    A1 = rng.random((M, K), dtype=np.float32)
    B1 = rng.random((K, N), dtype=np.float32)
    B2 = rng.random((K, N), dtype=np.float32)
    D2 = rng.random((M, N), dtype=np.float32)

    with CerebrasRuntime(args.artifact, cmaddr=args.cmaddr) as rt:
        rt.h2d("A", to_cliff(A1, P, P), P, P, Mt * Kt, x=Cb1, y=Rb1)
        rt.h2d("B", to_cliff(B1, P, P), P, P, Kt * Nt, x=Cb1, y=Rb1)
        rt.h2d("B", to_cliff(B2, P, P), P, P, Kt * Nt, x=Cb2, y=Rb2)
        rt.h2d("D", to_snake(D2, P, Mt, Nt), 1, 1, M * N,
               x=consumer2[0], y=consumer2[1])

        rt.launch(m["launch"])

        flat = rt.d2h("Y", 1, 1, M * N, dtype=np.float32,
                      x=consumer2[0], y=consumer2[1])
        Y2 = from_snake(flat, P, Mt, Nt, M, N)

    Y2_ref = gelu_silu(A1 @ B1) @ B2 + D2
    err = float(np.max(np.abs(Y2 - Y2_ref)))
    np.testing.assert_allclose(Y2_ref, Y2, rtol=1e-4, atol=1e-4)
    print(f"[chained-gelu] parity OK — max abs error {err:.3e}")
    print("[chained-gelu] SUCCESS — gemm₁ -> gelu -> (inter route + scatter) -> gemm₂ -> add")
    return 0


if __name__ == "__main__":
    sys.exit(main())
