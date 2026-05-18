#!/usr/bin/env cs_python
"""Dev harness for the on-fabric 2-kernel pipeline (gemm -> rmsnorm).

PE(0,0) computes C = A@B and streams C east over the fabric; PE(1,0) receives
C and computes Y = rmsnorm(C, gamma). The intermediate C never returns to the
host — A/B go to PE0, gamma to PE1, Y comes back from PE1.
"""
import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "runtime"))

import numpy as np  # noqa: E402
from cerebrashlo.sdk_runtime import CerebrasRuntime  # noqa: E402

# Must match the --params passed to cslc in dev.sh.
M, K, N = 16, 16, 16


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact", required=True)
    args = ap.parse_args()

    print(f"[pipeline-dev] gemm (PE 0) -> rmsnorm (PE 1)   "
          f"A:{M}x{K}  B:{K}x{N}  ->  C:{M}x{N}  ->  Y:{M}x{N}")

    np.random.seed(7)
    A = np.random.rand(M, K).astype(np.float32)
    B = np.random.rand(K, N).astype(np.float32)
    G = np.random.rand(N).astype(np.float32)

    with CerebrasRuntime(args.artifact) as rt:
        rt.h2d("A", A, 1, 1, M * K, x=0, y=0)  # gemm PE
        rt.h2d("B", B, 1, 1, K * N, x=0, y=0)  # gemm PE
        rt.h2d("G", G, 1, 1, N, x=1, y=0)      # rmsnorm PE
        rt.launch("main")
        y_flat = rt.d2h("Y", 1, 1, M * N, dtype=np.float32, x=1, y=0)

    Y = y_flat.reshape(M, N)

    C = A @ B
    ms = np.mean(C * C, axis=1, keepdims=True)
    Y_ref = (C / np.sqrt(ms + 1e-5) * G[None, :]).astype(np.float32)

    max_abs = float(np.max(np.abs(Y - Y_ref)))
    np.testing.assert_allclose(Y_ref, Y, rtol=1e-4, atol=1e-5)
    print(f"[pipeline-dev] parity OK — max abs error {max_abs:.3e}")
    print("[pipeline-dev] SUCCESS — gemm -> rmsnorm composed on the fabric "
          "(the intermediate never touched the host)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
