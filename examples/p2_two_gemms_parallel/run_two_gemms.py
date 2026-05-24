#!/usr/bin/env cs_python
"""CerebrasHLO P2 two-gemms-in-parallel — run + verify (slice 2b.3 MVP).

Two independent (gemm, add) chains share one device launch but live on
disjoint [P,P] sub-blocks. Each block's PE(Cb_i, Rb_i) gathers its
result and routes it to the adjacent consumer cell, which computes the
elementwise add against a host-supplied D_i. The host reads each
consumer's Y by its PE coordinate.

Validates Y1 = A1 @ B1 + D1 and Y2 = A2 @ B2 + D2 against numpy.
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
    P = m["grid"][0]
    Mt, Kt, Nt = m["tile"]["Mt"], m["tile"]["Kt"], m["tile"]["Nt"]
    M, K, N = Mt * P, Kt * P, Nt * P
    (Cb0, Rb0), (Cb1, Rb1) = m["origins"]
    (cc0, cr0), (cc1, cr1) = m["consumers"]
    print(f"[two-gemms] block 0 SUMMA@({Cb0},{Rb0}) -> add@({cc0},{cr0})")
    print(f"[two-gemms] block 1 SUMMA@({Cb1},{Rb1}) -> add@({cc1},{cr1})")

    np.random.seed(7)
    A1 = np.random.rand(M, K).astype(np.float32)
    B1 = np.random.rand(K, N).astype(np.float32)
    D1 = np.random.rand(M, N).astype(np.float32)
    np.random.seed(11)
    A2 = np.random.rand(M, K).astype(np.float32)
    B2 = np.random.rand(K, N).astype(np.float32)
    D2 = np.random.rand(M, N).astype(np.float32)

    with CerebrasRuntime(args.artifact, cmaddr=args.cmaddr) as rt:
        # block 0
        rt.h2d("A", to_cliff(A1, P, P), P, P, Mt * Kt, x=Cb0, y=Rb0)
        rt.h2d("B", to_cliff(B1, P, P), P, P, Kt * Nt, x=Cb0, y=Rb0)
        rt.h2d("D", to_snake(D1, P, Mt, Nt), 1, 1, M * N, x=cc0, y=cr0)
        # block 1
        rt.h2d("A", to_cliff(A2, P, P), P, P, Mt * Kt, x=Cb1, y=Rb1)
        rt.h2d("B", to_cliff(B2, P, P), P, P, Kt * Nt, x=Cb1, y=Rb1)
        rt.h2d("D", to_snake(D2, P, Mt, Nt), 1, 1, M * N, x=cc1, y=cr1)
        rt.launch(m["launch"])
        y0 = rt.d2h("Y", 1, 1, M * N, dtype=np.float32, x=cc0, y=cr0)
        y1 = rt.d2h("Y", 1, 1, M * N, dtype=np.float32, x=cc1, y=cr1)

    Y1 = from_snake(y0, P, Mt, Nt, M, N)
    Y2 = from_snake(y1, P, Mt, Nt, M, N)
    Y1_ref = A1 @ B1 + D1
    Y2_ref = A2 @ B2 + D2
    e1 = float(np.max(np.abs(Y1 - Y1_ref)))
    e2 = float(np.max(np.abs(Y2 - Y2_ref)))
    np.testing.assert_allclose(Y1_ref, Y1, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(Y2_ref, Y2, rtol=1e-5, atol=1e-6)
    print(f"[two-gemms] block 0 parity OK — max abs error {e1:.3e}")
    print(f"[two-gemms] block 1 parity OK — max abs error {e2:.3e}")
    print(f"[two-gemms] SUCCESS — 2 independent SUMMA blocks ran in parallel")
    return 0


if __name__ == "__main__":
    sys.exit(main())
