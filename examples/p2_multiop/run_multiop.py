#!/usr/bin/env cs_python
"""CerebrasHLO P2 multi-op — run + verify.

A 2-operation Xern program (matmul then RMS norm) flowed the whole chain:
Xern MLIR -> --xern-to-fabric -> 2-rectangle Fabric IR -> composed CSL -> WSE.
The graph inputs are named g0, g1, g2 by the front door (kernel block args);
g0 @ g1 is the matmul, g2 is the norm's gamma.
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
    a_s, b_s, g_s = m["inputs"]
    (y_s,) = m["outputs"]
    M, K = a_s["shape"]
    _, N = b_s["shape"]
    print(f"[p2-multiop] matmul({M}x{K}@{K}x{N}) -> rmsnorm -> Y:{M}x{N}")

    np.random.seed(41)
    A = np.random.rand(M, K).astype(np.float32)
    B = np.random.rand(K, N).astype(np.float32)
    G = np.random.rand(N).astype(np.float32)
    data = {a_s["name"]: (A, M * K), b_s["name"]: (B, K * N),
            g_s["name"]: (G, N)}

    with CerebrasRuntime(args.artifact, cmaddr=args.cmaddr) as rt:
        for spec in m["inputs"]:
            arr, elems = data[spec["name"]]
            rt.h2d(spec["name"], arr, 1, 1, elems,
                   x=spec["pe"][0], y=spec["pe"][1])
        rt.launch(m["launch"])
        oM, oN = y_s["shape"]
        y_flat = rt.d2h(y_s["name"], 1, 1, oM * oN, dtype=np.float32,
                        x=y_s["pe"][0], y=y_s["pe"][1])

    Y = y_flat.reshape(oM, oN)

    # Host reference: matmul, then RMS-norm.
    C = (A @ B).astype(np.float32)
    ms = np.mean(C * C, axis=1, keepdims=True)
    Y_ref = (C / np.sqrt(ms + 1e-5) * G[None, :]).astype(np.float32)

    max_abs = float(np.max(np.abs(Y - Y_ref)))
    np.testing.assert_allclose(Y_ref, Y, rtol=1e-3, atol=1e-4)
    print(f"[p2-multiop] numeric parity OK — max abs error {max_abs:.3e}")
    print("[p2-multiop] SUCCESS — a multi-op Xern program ran end to end "
          "on the fabric")
    return 0


if __name__ == "__main__":
    sys.exit(main())
