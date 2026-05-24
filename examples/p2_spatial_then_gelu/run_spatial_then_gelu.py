#!/usr/bin/env cs_python
"""CerebrasHLO P2 spatial-then-gelu — run + verify (slice 2d).

Y = gelu(A @ B), where the gemm runs on a PxP SUMMA sub-block and the
gelu runs at the consumer cell after the on-fabric route. gelu's
sigmoid-approx form: y = x * sig(1.702*x).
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


def from_snake(flat, P, Mt, Nt, M, N):
    out = np.zeros((M, N), dtype=flat.dtype)
    for k in range(P * P):
        col, row = snake(k, P)
        slab = flat[k * Mt * Nt:(k + 1) * Mt * Nt].reshape(Nt, Mt).T
        out[row * Mt:(row + 1) * Mt, col * Nt:(col + 1) * Nt] = slab
    return out


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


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
    cx, cy = m["consumer"]
    print(f"[gelu] SUMMA {P}x{P} at ({Cb},{Rb}) -> on-fabric route -> "
          f"@gelu at PE({cx},{cy}) -> Y = gelu(A@B)")

    np.random.seed(7)
    # Center the values so gelu's nonlinearity actually exercises both sides
    A = np.random.rand(M, K).astype(np.float32) - 0.5
    B = np.random.rand(K, N).astype(np.float32) - 0.5

    # The IR uses g0/g1 for the gemm inputs; the device exports them as
    # A/B (cf. manifest['inputs'][i]['device_name']).
    with CerebrasRuntime(args.artifact, cmaddr=args.cmaddr) as rt:
        rt.h2d("A", to_cliff(A, P, P), P, P, Mt * Kt, x=Cb, y=Rb)
        rt.h2d("B", to_cliff(B, P, P), P, P, Kt * Nt, x=Cb, y=Rb)
        rt.launch(m["launch"])
        y_flat = rt.d2h("Y", 1, 1, M * N, dtype=np.float32, x=cx, y=cy)

    Y = from_snake(y_flat, P, Mt, Nt, M, N)
    C = A @ B
    Y_ref = C * sigmoid(1.702 * C)  # the sig-approx GELU the device computes
    max_abs = float(np.max(np.abs(Y - Y_ref)))
    np.testing.assert_allclose(Y_ref, Y, rtol=1e-4, atol=1e-5)
    print(f"[gelu] numeric parity OK — max abs error {max_abs:.3e}")
    print(f"[gelu] SUCCESS — composed (P,P) gemm -> (1,1) gelu on-fabric")
    return 0


if __name__ == "__main__":
    sys.exit(main())
