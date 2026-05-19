#!/usr/bin/env cs_python
"""CerebrasHLO P2 fused-matmul example — run + verify.

XERN's examples/42_fused_matmul_smoke.xern flowed the whole chain to the WSE.
The dump carries `xat.fused_matmul` (XERN's `xat` transformer dialect) — a
fused matmul + bias + activation. The front door lowers it to the @linear
kernel, `Y = activation(A @ W + bias)`, a 3-operand kernel; the 1-D bias
broadcasts over the rows in the gemm epilogue.
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "runtime"))

import numpy as np  # noqa: E402
from cerebrashlo.sdk_runtime import CerebrasRuntime  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact", required=True, help="compiled artifact dir")
    ap.add_argument("--manifest", required=True, help="emitter manifest.json")
    ap.add_argument("--cmaddr", default=None,
                    help="IP:port of a real CS system (default: simulator)")
    args = ap.parse_args()

    m = json.loads(Path(args.manifest).read_text())
    a_s, w_s, b_s = m["inputs"]
    (y_s,) = m["outputs"]
    M, K = a_s["shape"]
    _, N = w_s["shape"]
    act = m["activation"]
    print(f"[p2-linear] Y = {act}(A[{M}x{K}] @ W[{K}x{N}] + bias[{N}])")

    np.random.seed(53)
    A = np.random.rand(M, K).astype(np.float32)
    W = np.random.rand(K, N).astype(np.float32)
    bias = np.random.rand(N).astype(np.float32)

    with CerebrasRuntime(args.artifact, cmaddr=args.cmaddr) as rt:
        rt.h2d(a_s["name"], A, 1, 1, M * K)
        rt.h2d(w_s["name"], W, 1, 1, K * N)
        rt.h2d(b_s["name"], bias, 1, 1, N)
        rt.launch(m["launch"])
        y_flat = rt.d2h(y_s["name"], 1, 1, M * N, dtype=np.float32)

    Y = y_flat.reshape(M, N)

    Z = (A @ W + bias).astype(np.float32)
    if act == "gelu":
        Z = (Z * (1.0 / (1.0 + np.exp(-1.702 * Z)))).astype(np.float32)
    Y_ref = Z

    max_abs = float(np.max(np.abs(Y - Y_ref)))
    np.testing.assert_allclose(Y_ref, Y, rtol=1e-3, atol=1e-4)
    print(f"[p2-linear] numeric parity OK — max abs error {max_abs:.3e}")
    print("[p2-linear] SUCCESS — a xat.fused_matmul dump ran end to end on "
          "the fabric, from Xern MLIR")
    return 0


if __name__ == "__main__":
    sys.exit(main())
