#!/usr/bin/env cs_python
"""CerebrasHLO P2 transformer layer — run + verify.

A full pre-norm transformer layer flowed the whole chain: Xern MLIR ->
--xern-to-fabric -> a 12-rectangle Fabric program -> the generic graph
composer (4x3 PE grid, attention with 3-in/3-out routing) -> WSE.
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


def gelu(z):
    return (z * (1.0 / (1.0 + np.exp(-1.702 * z)))).astype(np.float32)


def attention(Q, K, V):
    D = Q.shape[1]
    S = (Q @ K.T) * (1.0 / np.sqrt(D))
    S = S - S.max(axis=1, keepdims=True)
    P = np.exp(S)
    P = P / P.sum(axis=1, keepdims=True)
    return (P @ V).astype(np.float32)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact", required=True, help="compiled artifact dir")
    ap.add_argument("--manifest", required=True, help="emitter manifest.json")
    ap.add_argument("--cmaddr", default=None,
                    help="IP:port of a real CS system (default: simulator)")
    args = ap.parse_args()

    m = json.loads(Path(args.manifest).read_text())
    (y_s,) = m["outputs"]

    # Distinct inputs in block-arg order: x, g1, Wq, Wk, Wv, Wo, g2, W1, W2.
    order, spec = [], {}
    for s in m["inputs"]:
        if s["name"] not in spec:
            spec[s["name"]] = s
            order.append(s["name"])
    np.random.seed(59)
    data = {nm: np.random.rand(*spec[nm]["shape"]).astype(np.float32)
            for nm in order}
    x, g1, Wq, Wk, Wv, Wo, g2, W1, W2 = (data[nm] for nm in order)
    print(f"[transformer] pre-norm layer: attention sublayer + FFN sublayer "
          f"({len(m['inputs'])} host loads, output {y_s['shape']})")

    with CerebrasRuntime(args.artifact, cmaddr=args.cmaddr) as rt:
        for s in m["inputs"]:  # a shared input (x) is loaded onto each PE
            arr = data[s["name"]]
            rt.h2d(s["name"], arr, 1, 1, arr.size,
                   x=s["pe"][0], y=s["pe"][1])
        rt.launch(m["launch"])
        oM, oN = y_s["shape"]
        y_flat = rt.d2h(y_s["name"], 1, 1, oM * oN, dtype=np.float32,
                        x=y_s["pe"][0], y=y_s["pe"][1])

    Y = y_flat.reshape(oM, oN)

    # Host reference: the same pre-norm transformer layer.
    nx = rmsnorm(x, g1)
    A = attention((nx @ Wq).astype(np.float32),
                  (nx @ Wk).astype(np.float32),
                  (nx @ Wv).astype(np.float32))
    a = (x + (A @ Wo)).astype(np.float32)
    na = rmsnorm(a, g2)
    h = (gelu((na @ W1).astype(np.float32)) @ W2).astype(np.float32)
    Y_ref = (a + h).astype(np.float32)

    max_abs = float(np.max(np.abs(Y - Y_ref)))
    np.testing.assert_allclose(Y_ref, Y, rtol=1e-3, atol=1e-4)
    print(f"[transformer] numeric parity OK — max abs error {max_abs:.3e}")
    print("[transformer] SUCCESS — a full transformer layer ran end to end "
          "on the fabric, from Xern MLIR")
    return 0


if __name__ == "__main__":
    sys.exit(main())
