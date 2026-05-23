#!/usr/bin/env cs_python
"""CerebrasHLO P3 sub-rect: SUMMA + on-fabric route + downstream @add.

The first true on-fabric composed program through the subrect template:
  Y = (A @ B) + D
where A @ B runs on a PxP SUMMA sub-block, the result is gathered on-
fabric onto PE(Cb, Rb), routed (also on-fabric) to an adjacent [1,1]
consumer, and the consumer adds the host-supplied D element-wise.

Data layout: the route delivers C in *snake order* (the order the sub-
rect's post-SUMMA gather concatenated the C_tile slabs). The host pre-
orders D into the same snake order so the consumer's element-wise add
matches index-for-index; the host then snake -> cliff reorders Y before
comparing against A @ B + D.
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


def to_snake_order(mat, P, Mt, Nt):
    """Cliff (row, col) blocks -> snake-ordered flat buffer (column-major
    within each slab — matches what the gather chain emits."""
    flat = np.zeros(mat.shape[0] * mat.shape[1], dtype=mat.dtype)
    for k in range(P * P):
        col, row = snake(k, P)
        slab = mat[row * Mt:(row + 1) * Mt, col * Nt:(col + 1) * Nt]
        # column-major flatten matches the SUMMA C_tile layout
        flat[k * Mt * Nt:(k + 1) * Mt * Nt] = slab.T.ravel()
    return flat


def from_snake_order(flat, P, Mt, Nt, M, N):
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
    Cb, Rb = m["origin"]
    cx, cy = m["consumer"]
    print(f"[p3-compose] SUMMA {P}x{P} at ({Cb},{Rb})  ->  on-fabric route  "
          f"->  @add at PE({cx},{cy})  ->  Y = A@B + D")

    np.random.seed(7)
    A = np.random.rand(M, K).astype(np.float32)
    B = np.random.rand(K, N).astype(np.float32)
    D = np.random.rand(M, N).astype(np.float32)

    D_snake = to_snake_order(D, P, Mt, Nt)

    with CerebrasRuntime(args.artifact, cmaddr=args.cmaddr) as rt:
        rt.h2d("A", to_cliff(A, P, P), P, P, Mt * Kt, x=Cb, y=Rb)
        rt.h2d("B", to_cliff(B, P, P), P, P, Kt * Nt, x=Cb, y=Rb)
        rt.h2d("D", D_snake, 1, 1, M * N, x=cx, y=cy)
        rt.launch(m["launch"])
        y_flat = rt.d2h("Y", 1, 1, M * N, dtype=np.float32, x=cx, y=cy)

    Y = from_snake_order(y_flat, P, Mt, Nt, M, N)
    Y_ref = A @ B + D
    max_abs = float(np.max(np.abs(Y - Y_ref)))
    np.testing.assert_allclose(Y_ref, Y, rtol=1e-5, atol=1e-6)
    print(f"[p3-compose] numeric parity OK — max abs error {max_abs:.3e}")
    print(f"[p3-compose] SUCCESS — first composed (P,P) gemm -> (1,1) add on-fabric")
    return 0


if __name__ == "__main__":
    sys.exit(main())
