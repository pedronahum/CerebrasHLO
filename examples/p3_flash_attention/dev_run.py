#!/usr/bin/env cs_python
"""Dev harness for the on-fabric flash attention kernel template.

Compiles/runs kernels/flash_attention/ directly (params hardcoded to one test
config) so the CSL can be iterated without the C++ emitter. Once it passes,
the emitter is wired to select the template.
"""
import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "runtime"))

import numpy as np  # noqa: E402
from cerebrashlo.sdk_runtime import CerebrasRuntime  # noqa: E402

# Must match the --params passed to cslc in dev.sh.
P, Tqp, Tkp, D = 4, 16, 16, 32
Tq, Tk = P * Tqp, P * Tkp  # 64, 64


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact", required=True)
    args = ap.parse_args()

    print(f"[flash-dev] grid {P}x{P} ({P * P} PEs)  Q:{Tq}x{D}  K:{Tk}x{D}  "
          f"keys tiled {P}-way, queries tiled {P}-way")

    np.random.seed(7)
    Q = np.random.rand(Tq, D).astype(np.float32)
    K = np.random.rand(Tk, D).astype(np.float32)
    V = np.random.rand(Tk, D).astype(np.float32)

    # PE(x,y) holds query-block y (replicated across x) and key-block x
    # (replicated across y).
    Q_pe = np.broadcast_to(Q.reshape(P, 1, Tqp * D), (P, P, Tqp * D))
    K_pe = np.broadcast_to(K.reshape(1, P, Tkp * D), (P, P, Tkp * D))
    V_pe = np.broadcast_to(V.reshape(1, P, Tkp * D), (P, P, Tkp * D))

    with CerebrasRuntime(args.artifact) as rt:
        rt.h2d("Q", Q_pe, P, P, Tqp * D)
        rt.h2d("K", K_pe, P, P, Tkp * D)
        rt.h2d("V", V_pe, P, P, Tkp * D)
        rt.launch("main")
        o_flat = rt.d2h("O", P, P, Tqp * D, dtype=np.float32)

    # The result for query-block y lives on the row-root PE(x=0, y).
    O = o_flat.reshape(P, P, Tqp, D)[:, 0, :, :].reshape(Tq, D)

    S = (Q @ K.T) * (1.0 / np.sqrt(D))
    S = S - S.max(axis=1, keepdims=True)
    W = np.exp(S)
    W = W / W.sum(axis=1, keepdims=True)
    O_ref = (W @ V).astype(np.float32)

    max_abs = float(np.max(np.abs(O - O_ref)))
    np.testing.assert_allclose(O_ref, O, rtol=1e-3, atol=1e-4)
    print(f"[flash-dev] parity OK — max abs error {max_abs:.3e}")
    print("[flash-dev] SUCCESS — on-fabric two-pass flash attention")
    return 0


if __name__ == "__main__":
    sys.exit(main())
