#!/usr/bin/env cs_python
"""CerebrasHLO gated-softmax example — run + verify.

A graph exercising the `xern.reduce` (softmax) and `xern.elementwise`
(sub/mul/add) ops flowed the whole chain: Xern MLIR -> --xern-to-fabric ->
a 5-rectangle Fabric program -> the generic graph composer -> WSE.
  S = X @ W;  P = softmax(S);  D = P - gate;  G = D * gate;  Y = G + S
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "runtime"))

import numpy as np  # noqa: E402
from cerebrashlo.sdk_runtime import CerebrasRuntime  # noqa: E402


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return (e / e.sum(axis=1, keepdims=True)).astype(np.float32)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--cmaddr", default=None)
    args = ap.parse_args()

    m = json.loads(Path(args.manifest).read_text())
    (y_s,) = m["outputs"]

    order, spec = [], {}
    for s in m["inputs"]:
        if s["name"] not in spec:
            spec[s["name"]] = s
            order.append(s["name"])
    np.random.seed(59)
    data = {nm: np.random.rand(*spec[nm]["shape"]).astype(np.float32)
            for nm in order}
    X, W, gate = (data[nm] for nm in order)
    print(f"[softmax-gate] reduce(softmax) + elementwise(sub/mul/add): "
          f"{len(m['inputs'])} host loads, output {y_s['shape']}")

    with CerebrasRuntime(args.artifact, cmaddr=args.cmaddr) as rt:
        for s in m["inputs"]:
            arr = data[s["name"]]
            rt.h2d(s["name"], arr, 1, 1, arr.size,
                   x=s["pe"][0], y=s["pe"][1])
        rt.launch(m["launch"])
        oM, oN = y_s["shape"]
        y_flat = rt.d2h(y_s["name"], 1, 1, oM * oN, dtype=np.float32,
                        x=y_s["pe"][0], y=y_s["pe"][1])

    Y = y_flat.reshape(oM, oN)

    # Host reference.
    S = (X @ W).astype(np.float32)
    P = softmax(S)
    D = (P - gate).astype(np.float32)
    G = (D * gate).astype(np.float32)
    Y_ref = (G + S).astype(np.float32)

    max_abs = float(np.max(np.abs(Y - Y_ref)))
    np.testing.assert_allclose(Y_ref, Y, rtol=1e-3, atol=1e-4)
    print(f"[softmax-gate] numeric parity OK — max abs error {max_abs:.3e}")
    print("[softmax-gate] SUCCESS — xern.reduce + xern.elementwise ran end "
          "to end on the fabric, from Xern MLIR")
    return 0


if __name__ == "__main__":
    sys.exit(main())
