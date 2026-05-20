#!/usr/bin/env cs_python
"""CerebrasHLO mean-centering example — run + verify.

A graph exercising a rank-reducing xern.reduce (per-row mean) and the
trailing-axis xern.broadcast, flowed the whole chain: Xern MLIR ->
--xern-to-fabric -> a 3-rectangle Fabric program -> the generic graph
composer -> WSE.
  mu = mean(X over D); mub = broadcast(mu); Y = X - mub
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
    ap.add_argument("--artifact", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--cmaddr", default=None)
    args = ap.parse_args()

    m = json.loads(Path(args.manifest).read_text())
    (y_s,) = m["outputs"]

    spec = {s["name"]: s for s in m["inputs"]}
    order = sorted(spec, key=lambda s: int(s[1:]))
    (x_nm,) = order

    np.random.seed(59)
    X = np.random.rand(*spec[x_nm]["shape"]).astype(np.float32)
    print(f"[mean-center] reduce(mean) + broadcast(trailing): "
          f"{len(m['inputs'])} host loads, output {y_s['shape']}")

    with CerebrasRuntime(args.artifact, cmaddr=args.cmaddr) as rt:
        for s in m["inputs"]:
            rt.h2d(s["name"], X, 1, 1, X.size,
                   x=s["pe"][0], y=s["pe"][1])
        rt.launch(m["launch"])
        oM, oN = y_s["shape"]
        y_flat = rt.d2h(y_s["name"], 1, 1, oM * oN, dtype=np.float32,
                        x=y_s["pe"][0], y=y_s["pe"][1])

    Y = y_flat.reshape(oM, oN)
    Y_ref = (X - X.mean(axis=1, keepdims=True)).astype(np.float32)

    max_abs = float(np.max(np.abs(Y - Y_ref)))
    np.testing.assert_allclose(Y_ref, Y, rtol=1e-3, atol=1e-4)
    print(f"[mean-center] numeric parity OK — max abs error {max_abs:.3e}")
    print("[mean-center] SUCCESS — a rank-reducing xern.reduce + trailing "
          "xern.broadcast ran end to end on the fabric, from Xern MLIR")
    return 0


if __name__ == "__main__":
    sys.exit(main())
