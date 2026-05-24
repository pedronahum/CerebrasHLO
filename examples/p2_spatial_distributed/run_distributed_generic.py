#!/usr/bin/env cs_python
"""Manifest-driven runner for slice-3 stays-distributed programs.

Reads `inputs` and `outputs` from the manifest and h2ds/d2hs each one
by `device_name` + `pe`. Verifies against a numpy reference selected
by the kernel name (spatial_distributed_<add|gelu|mul|sub|div>).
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


def gelu_silu(x):
    return x * (1.0 / (1.0 + np.exp(-1.702 * x)))


REF = {
    "spatial_distributed_add":  lambda A, B, D: A @ B + D,
    "spatial_distributed_gelu": lambda A, B, _D: gelu_silu(A @ B),
    "spatial_distributed_mul":  lambda A, B, D: (A @ B) * D,
    "spatial_distributed_sub":  lambda A, B, D: (A @ B) - D,
    "spatial_distributed_div":  lambda A, B, D: (A @ B) / D,
}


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
    kernel = m["kernel"]
    print(f"[dist-gen] kernel={kernel} P={P} M=K=N={M}")

    rng = np.random.default_rng(0)
    A = rng.random((M, K), dtype=np.float32)
    B = rng.random((K, N), dtype=np.float32)
    D = rng.random((M, N), dtype=np.float32)

    by_dev = {ent["device_name"]: ent for ent in m["inputs"]}
    has_D = "D" in by_dev

    with CerebrasRuntime(args.artifact) as rt:
        rt.h2d("A", to_cliff(A, P, P), P, P, Mt * Kt, x=Cb, y=Rb)
        rt.h2d("B", to_cliff(B, P, P), P, P, Kt * Nt, x=Cb, y=Rb)
        if has_D:
            rt.h2d("D", to_cliff(D, P, P), P, P, Mt * Nt, x=Cb, y=Rb)
        rt.launch(m["launch"])
        flat = rt.d2h("C", P, P, Mt * Nt, dtype=np.float32, x=Cb, y=Rb)

    Y = from_cliff(flat, P, P, Mt * Nt, M, N)
    if kernel not in REF:
        print(f"[dist-gen] no reference for kernel {kernel}")
        return 1
    Y_ref = REF[kernel](A, B, D)
    err = float(np.max(np.abs(Y - Y_ref)))
    np.testing.assert_allclose(Y_ref, Y, rtol=1e-4, atol=1e-4)
    print(f"[dist-gen] parity OK — max abs error {err:.3e}")
    print(f"[dist-gen] SUCCESS — {kernel} cliff in/out (no gather)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
