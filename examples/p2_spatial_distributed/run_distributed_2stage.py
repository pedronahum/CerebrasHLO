#!/usr/bin/env cs_python
"""CerebrasHLO slice 3 multi-stage stays-distributed.

   Y = (A @ B0 + D0) @ B1 + D1   on a PxP block, cliff in/out.

No on-fabric gather/scatter between stages — the intermediate stays
cliff-sharded across the same block, and SUMMA-2 consumes it directly
as its A operand (cliff layout of C matches A when M=K=N).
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


def from_cliff(flat, P, Q, slab_size, M, N):
    Mt, Nt = M // P, N // Q
    out = np.zeros((M, N), dtype=flat.dtype)
    for r in range(P):
        for c in range(Q):
            base = (r * Q + c) * slab_size
            slab = flat[base:base + slab_size].reshape(Nt, Mt).T
            out[r * Mt:(r + 1) * Mt, c * Nt:(c + 1) * Nt] = slab
    return out


def stack_per_stage(per_stage, P, Q, slab_size):
    """Take a list of N to_cliff() outputs (each shape (P, Q, slab_size))
    and interleave per PE so that each PE's contiguous region is
    [stage0_slab, stage1_slab, ...]. Output shape (P, Q, N*slab_size)
    matches rt.h2d's expected layout when elems_per_pe = N*slab_size."""
    N = len(per_stage)
    out = np.zeros((P, Q, N * slab_size), dtype=per_stage[0].dtype)
    for r in range(P):
        for c in range(Q):
            for k, cliff in enumerate(per_stage):
                out[r, c, k * slab_size : (k + 1) * slab_size] = cliff[r, c]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact", required=True)
    ap.add_argument("--manifest", required=True)
    args = ap.parse_args()

    m = json.loads(Path(args.manifest).read_text())
    P = m["P"]
    Mt, Kt, Nt = m["Mt"], m["Kt"], m["Nt"]
    M, K, N = Mt * P, Kt * P, Nt * P
    Cb, Rb = m["origin"]
    num_stages = m["num_stages"]
    print(f"[dist-{num_stages}stage] P={P} M=K=N={M} origin=({Cb},{Rb})")

    rng = np.random.default_rng(0)
    A = rng.random((M, K), dtype=np.float32)
    Bs = [rng.random((M, M), dtype=np.float32) for _ in range(num_stages)]
    Ds = [rng.random((M, M), dtype=np.float32) for _ in range(num_stages)]

    B_cliffs = [to_cliff(B, P, P) for B in Bs]
    D_cliffs = [to_cliff(D, P, P) for D in Ds]

    B_all = stack_per_stage(B_cliffs, P, P, Kt * Nt)
    D_all = stack_per_stage(D_cliffs, P, P, Mt * Nt)

    with CerebrasRuntime(args.artifact) as rt:
        rt.h2d("A", to_cliff(A, P, P), P, P, Mt * Kt, x=Cb, y=Rb)
        rt.h2d("B", B_all, P, P, num_stages * Kt * Nt, x=Cb, y=Rb)
        rt.h2d("D", D_all, P, P, num_stages * Mt * Nt, x=Cb, y=Rb)
        rt.launch(m["launch"])
        flat = rt.d2h("C", P, P, Mt * Nt, dtype=np.float32, x=Cb, y=Rb)

    Y = from_cliff(flat, P, P, Mt * Nt, M, N)
    Y_ref = A
    for k in range(num_stages):
        Y_ref = Y_ref @ Bs[k] + Ds[k]
    err = float(np.max(np.abs(Y - Y_ref)))
    np.testing.assert_allclose(Y_ref, Y, rtol=1e-4, atol=1e-4)
    print(f"[dist-{num_stages}stage] parity OK — max abs error {err:.3e}")
    print(f"[dist-{num_stages}stage] SUCCESS — {num_stages}-stage chain stays distributed (no gather/scatter between stages)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
