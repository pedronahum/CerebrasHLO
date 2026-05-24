#!/usr/bin/env cs_python
"""CerebrasHLO P2 three-gemms-in-parallel (slice 2b.3 K=3).

Three independent gemm+add chains on disjoint [P,P] sub-blocks, all in
one launch. Verifies each chain's Y from its own consumer PE.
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
    origins = m["origins"]
    consumers = m["consumers"]
    K_blocks = len(origins)
    print(f"[3-gemms] K={K_blocks} blocks")
    for i, ((cb, rb), (cc, cr)) in enumerate(zip(origins, consumers)):
        print(f"[3-gemms]   block {i}: SUMMA@({cb},{rb}) -> add@({cc},{cr})")

    rng = np.random.default_rng(0)
    A = [rng.random((M, K), dtype=np.float32) for _ in range(K_blocks)]
    B = [rng.random((K, N), dtype=np.float32) for _ in range(K_blocks)]
    D = [rng.random((M, N), dtype=np.float32) for _ in range(K_blocks)]

    with CerebrasRuntime(args.artifact, cmaddr=args.cmaddr) as rt:
        for i in range(K_blocks):
            cb, rb = origins[i]
            cc, cr = consumers[i]
            rt.h2d("A", to_cliff(A[i], P, P), P, P, Mt * Kt, x=cb, y=rb)
            rt.h2d("B", to_cliff(B[i], P, P), P, P, Kt * Nt, x=cb, y=rb)
            rt.h2d("D", to_snake(D[i], P, Mt, Nt), 1, 1, M * N, x=cc, y=cr)
        rt.launch(m["launch"])
        Ys = []
        for i in range(K_blocks):
            cc, cr = consumers[i]
            flat = rt.d2h("Y", 1, 1, M * N, dtype=np.float32, x=cc, y=cr)
            Ys.append(from_snake(flat, P, Mt, Nt, M, N))

    for i in range(K_blocks):
        Y_ref = A[i] @ B[i] + D[i]
        err = float(np.max(np.abs(Ys[i] - Y_ref)))
        np.testing.assert_allclose(Y_ref, Ys[i], rtol=1e-5, atol=1e-6)
        print(f"[3-gemms]   block {i} parity OK — max abs error {err:.3e}")
    print(f"[3-gemms] SUCCESS — {K_blocks} independent SUMMA blocks ran in parallel")
    return 0


if __name__ == "__main__":
    sys.exit(main())
