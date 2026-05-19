#!/usr/bin/env cs_python
"""CerebrasHLO KV-cache scatter example — run + verify.

A graph exercising xern.scatter, flowed the whole chain: Xern MLIR ->
--xern-to-fabric -> a 3-rectangle Fabric program -> the generic graph
composer -> WSE.
  P = X @ W; updated = scatter(base, pos, P); Y = updated + base

Write positions are host-supplied as f32 (small integers, exact in f32);
the @scatter kernel truncates each to a base row index.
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

    # Distinct inputs, sorted into block-arg order (g0,g1,…): base, pos, X, W.
    spec = {s["name"]: s for s in m["inputs"]}
    order = sorted(spec, key=lambda s: int(s[1:]))
    base_nm, pos_nm, x_nm, w_nm = order
    vocab = spec[base_nm]["shape"][0]
    n_pos = spec[pos_nm]["shape"][0]

    np.random.seed(59)
    data = {nm: np.random.rand(*spec[nm]["shape"]).astype(np.float32)
            for nm in order}
    # pos: distinct write positions, carried to the device as f32.
    pos = np.random.choice(vocab, size=n_pos, replace=False)
    data[pos_nm] = pos.astype(np.float32)
    print(f"[kv-scatter] scatter(base[{vocab},*], pos, updates): "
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
    base, X, W = data[base_nm], data[x_nm], data[w_nm]
    P = (X @ W).astype(np.float32)
    updated = base.copy()
    updated[pos] = P
    Y_ref = (updated + base).astype(np.float32)

    max_abs = float(np.max(np.abs(Y - Y_ref)))
    np.testing.assert_allclose(Y_ref, Y, rtol=1e-3, atol=1e-4)
    print(f"[kv-scatter] numeric parity OK — max abs error {max_abs:.3e}")
    print("[kv-scatter] SUCCESS — xern.scatter ran end to end on the "
          "fabric, from Xern MLIR")
    return 0


if __name__ == "__main__":
    sys.exit(main())
