#!/usr/bin/env cs_python
"""CerebrasHLO P2 layernorm example — run + verify.

XERN's examples/40_layernorm_smoke.xern flowed the whole chain to the WSE.
The dump carries `xat.layernorm_reduce` (XERN's `xat` transformer dialect);
the front door lowers it to the @layernorm kernel — a 3-operand norm
(X, gamma, beta). LayerNorm is per-row, so the 3-D [BatchHeads,Seq,
FeatureDim] activation collapses to a 2-D [rows,FeatureDim] norm.

  y[r,:] = (x[r,:] - mean) / sqrt(var + eps) * gamma + beta
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "runtime"))

import numpy as np  # noqa: E402
from cerebrashlo.sdk_runtime import CerebrasRuntime  # noqa: E402

EPS = 9.99999974e-6


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact", required=True, help="compiled artifact dir")
    ap.add_argument("--manifest", required=True, help="emitter manifest.json")
    ap.add_argument("--cmaddr", default=None,
                    help="IP:port of a real CS system (default: simulator)")
    args = ap.parse_args()

    m = json.loads(Path(args.manifest).read_text())
    x_s, g_s, b_s = m["inputs"]
    (y_s,) = m["outputs"]
    Rows, D = x_s["shape"]
    print(f"[p2-ln] layernorm  X:{Rows}x{D}  gamma:{D}  beta:{D}")

    np.random.seed(31)
    X = np.random.rand(Rows, D).astype(np.float32)
    gamma = np.random.rand(D).astype(np.float32)
    beta = np.random.rand(D).astype(np.float32)

    with CerebrasRuntime(args.artifact, cmaddr=args.cmaddr) as rt:
        rt.h2d(x_s["name"], X, 1, 1, Rows * D)
        rt.h2d(g_s["name"], gamma, 1, 1, D)
        rt.h2d(b_s["name"], beta, 1, 1, D)
        rt.launch(m["launch"])
        y_flat = rt.d2h(y_s["name"], 1, 1, Rows * D, dtype=np.float32)

    Y = y_flat.reshape(Rows, D)

    mean = X.mean(axis=1, keepdims=True)
    var = ((X - mean) ** 2).mean(axis=1, keepdims=True)
    Y_ref = ((X - mean) / np.sqrt(var + EPS) * gamma + beta).astype(np.float32)

    max_abs = float(np.max(np.abs(Y - Y_ref)))
    np.testing.assert_allclose(Y_ref, Y, rtol=1e-3, atol=1e-4)
    print(f"[p2-ln] numeric parity OK — max abs error {max_abs:.3e}")
    print("[p2-ln] SUCCESS — a xat.layernorm_reduce dump ran end to end on "
          "the fabric, from Xern MLIR")
    return 0


if __name__ == "__main__":
    sys.exit(main())
