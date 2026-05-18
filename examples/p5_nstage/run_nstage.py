#!/usr/bin/env cs_python
"""CerebrasHLO — composed N-stage linear pipeline, run + verify.

The emitter generated this composed program from an N-rectangle Fabric IR:
@gemm on PE 0, then @rmsnorm on PE 1..N-1, each stage's result streaming
across the fabric to the next. A/B land on PE 0, each stage's gamma on its
own PE, and the final Y comes back from the last PE. This runner is generic
over the stage count — it reads it from the manifest.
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
    a_s, b_s = m["inputs"][0], m["inputs"][1]
    g_specs = m["inputs"][2:]
    (y_s,) = m["outputs"]
    M, K = a_s["shape"]
    _, N = b_s["shape"]
    nstage = 1 + len(g_specs)
    print(f"[nstage] {nstage}-stage: gemm({M}x{K}@{K}x{N})"
          f" -> rmsnorm x{len(g_specs)} -> Y:{M}x{N}")

    np.random.seed(11)
    A = np.random.rand(M, K).astype(np.float32)
    B = np.random.rand(K, N).astype(np.float32)
    data = {a_s["name"]: (A, M * K), b_s["name"]: (B, K * N)}
    gammas = []
    for gs in g_specs:
        d = gs["shape"][0]
        g = np.random.rand(d).astype(np.float32)
        gammas.append(g)
        data[gs["name"]] = (g, d)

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

    # Host reference: gemm, then a chain of RMS-norms.
    X = (A @ B).astype(np.float32)
    for g in gammas:
        ms = np.mean(X * X, axis=1, keepdims=True)
        X = (X / np.sqrt(ms + 1e-5) * g[None, :]).astype(np.float32)
    Y_ref = X

    max_abs = float(np.max(np.abs(Y - Y_ref)))
    np.testing.assert_allclose(Y_ref, Y, rtol=1e-3, atol=1e-4)
    print(f"[nstage] numeric parity OK — max abs error {max_abs:.3e}")
    print(f"[nstage] SUCCESS — {nstage} stages composed on a 1x{nstage} "
          f"PE row")
    return 0


if __name__ == "__main__":
    sys.exit(main())
