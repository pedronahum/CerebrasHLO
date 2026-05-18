#!/usr/bin/env cs_python
"""CerebrasHLO — generic graph-composed pipeline, run + verify.

The emitter's generic graph composer turned an arbitrary route DAG — two
stacked residual blocks, y = block2(block1(x)) with block(z) = z + rmsnorm(z)
— into a composed on-fabric program: rect i on PE i, one color per route,
each PE receiving / computing / forwarding generically.
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "runtime"))

import numpy as np  # noqa: E402
from cerebrashlo.sdk_runtime import CerebrasRuntime  # noqa: E402


def rmsnorm(z, g):
    ms = np.mean(z * z, axis=1, keepdims=True)
    return (z / np.sqrt(ms + 1e-5) * g[None, :]).astype(np.float32)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact", required=True, help="compiled artifact dir")
    ap.add_argument("--manifest", required=True, help="emitter manifest.json")
    ap.add_argument("--cmaddr", default=None,
                    help="IP:port of a real CS system (default: simulator)")
    args = ap.parse_args()

    m = json.loads(Path(args.manifest).read_text())
    a_s, b_s, g1_s, g2_s = m["inputs"]
    (y_s,) = m["outputs"]
    M, K = a_s["shape"]
    _, N = b_s["shape"]
    print(f"[graph] stacked residual blocks: y = block2(block1(gemm(A,B)))")

    np.random.seed(37)
    A = np.random.rand(M, K).astype(np.float32)
    B = np.random.rand(K, N).astype(np.float32)
    G1 = np.random.rand(N).astype(np.float32)
    G2 = np.random.rand(N).astype(np.float32)
    data = {a_s["name"]: (A, M * K), b_s["name"]: (B, K * N),
            g1_s["name"]: (G1, N), g2_s["name"]: (G2, N)}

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

    # Host reference: x, then two residual blocks.
    x = (A @ B).astype(np.float32)
    a1 = (x + rmsnorm(x, G1)).astype(np.float32)
    Y_ref = (a1 + rmsnorm(a1, G2)).astype(np.float32)

    max_abs = float(np.max(np.abs(Y - Y_ref)))
    np.testing.assert_allclose(Y_ref, Y, rtol=1e-3, atol=1e-4)
    print(f"[graph] numeric parity OK — max abs error {max_abs:.3e}")
    print("[graph] SUCCESS — arbitrary route DAG composed by the generic "
          "graph composer (5 rects, 6 routes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
