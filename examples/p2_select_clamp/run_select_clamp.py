#!/usr/bin/env cs_python
"""CerebrasHLO select+clamp example — run + verify.

A graph exercising the ternary elementwise ops xern.select and xern.clamp,
flowed the whole chain: Xern MLIR -> --xern-to-fabric -> a 3-rectangle
Fabric program -> the generic graph composer -> WSE.
  S = X @ W; C = clamp(lo, S, hi); Y = select(gate, C, X)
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
    x_nm, w_nm, lo_nm, hi_nm, gate_nm = order

    np.random.seed(59)
    X = np.random.rand(*spec[x_nm]["shape"]).astype(np.float32)
    W = np.random.rand(*spec[w_nm]["shape"]).astype(np.float32)
    # lo < hi so the clamp window is non-trivial.
    lo = (np.random.rand(*spec[lo_nm]["shape"]) * 4.0).astype(np.float32)
    hi = (lo + 2.0).astype(np.float32)
    # gate is 0/1 so both select branches fire.
    gate = (np.random.rand(*spec[gate_nm]["shape"]) > 0.5).astype(np.float32)
    data = {x_nm: X, w_nm: W, lo_nm: lo, hi_nm: hi, gate_nm: gate}
    print(f"[select-clamp] clamp + select: {len(m['inputs'])} host loads, "
          f"output {y_s['shape']}")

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
    S = (X @ W).astype(np.float32)
    C = np.clip(S, lo, hi).astype(np.float32)
    Y_ref = np.where(gate != 0, C, X).astype(np.float32)

    max_abs = float(np.max(np.abs(Y - Y_ref)))
    np.testing.assert_allclose(Y_ref, Y, rtol=1e-3, atol=1e-4)
    print(f"[select-clamp] numeric parity OK — max abs error {max_abs:.3e}")
    print("[select-clamp] SUCCESS — xern.select + xern.clamp ran end to end "
          "on the fabric, from Xern MLIR")
    return 0


if __name__ == "__main__":
    sys.exit(main())
