#!/usr/bin/env cs_python
"""CerebrasHLO P3 sub-rect: SUMMA + gather + on-fabric route to a consumer.

Same SUMMA + post-SUMMA gather as run_gather.py, but instead of reading
`C_full` from PE(Cb, Rb) the host reads `D_full` from the downstream
consumer cell — the tensor has flowed across the fabric from the sub-rect
edge into the consumer via the route configured on `route_color_id`.

Verification: the routed tensor at the consumer, after the same snake -> cliff
reorder we use in run_gather.py, must equal A @ B.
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
    cx, cy = m["consumer"]
    print(f"[p3-route] SUMMA {P}x{P} at ({Cb},{Rb}); gather + route to "
          f"consumer PE({cx},{cy})")

    np.random.seed(7)
    A = np.random.rand(M, K).astype(np.float32)
    B = np.random.rand(K, N).astype(np.float32)

    with CerebrasRuntime(args.artifact, cmaddr=args.cmaddr) as rt:
        rt.h2d("A", to_cliff(A, P, P), P, P, Mt * Kt, x=Cb, y=Rb)
        rt.h2d("B", to_cliff(B, P, P), P, P, Kt * Nt, x=Cb, y=Rb)
        rt.launch(m["launch"])
        d_flat = rt.d2h("D_full", 1, 1, M * N, dtype=np.float32, x=cx, y=cy)

    D = np.zeros((M, N), dtype=np.float32)
    for k in range(P * P):
        col, row = snake(k, P)
        slab = d_flat[k * Mt * Nt:(k + 1) * Mt * Nt].reshape(Nt, Mt).T
        D[row * Mt:(row + 1) * Mt, col * Nt:(col + 1) * Nt] = slab

    C_ref = A @ B
    max_abs = float(np.max(np.abs(D - C_ref)))
    np.testing.assert_allclose(C_ref, D, rtol=1e-5, atol=1e-6)
    print(f"[p3-route] numeric parity OK — max abs error {max_abs:.3e}")
    print(f"[p3-route] SUCCESS — SUMMA -> on-fabric gather -> on-fabric route")
    return 0


if __name__ == "__main__":
    sys.exit(main())
