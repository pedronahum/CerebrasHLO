#!/usr/bin/env cs_python
"""CerebrasHLO fused GeGLU example — run + verify.

A graph exercising xat.fused_geglu, which the importer decomposes into 5
small kernels (contract, gelu, contract, mul, contract), flowed end-to-end
on the WSE simulator:
  y = (gelu(x @ wg) * (x @ wv)) @ wd
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "runtime"))

import numpy as np  # noqa: E402
from cerebrashlo.sdk_runtime import CerebrasRuntime  # noqa: E402


def gelu(z):
    return (z * (1.0 / (1.0 + np.exp(-1.702 * z)))).astype(np.float32)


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
    x_nm, wg_nm, wv_nm, wd_nm = order

    np.random.seed(59)
    data = {nm: np.random.rand(*spec[nm]["shape"]).astype(np.float32)
            for nm in order}
    x, wg, wv, wd = (data[nm] for nm in order)
    print(f"[fused-geglu] (gelu(x@wg) * (x@wv)) @ wd: "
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
    gate = (gelu((x @ wg).astype(np.float32)) *
            (x @ wv).astype(np.float32)).astype(np.float32)
    Y_ref = (gate @ wd).astype(np.float32)

    max_abs = float(np.max(np.abs(Y - Y_ref)))
    np.testing.assert_allclose(Y_ref, Y, rtol=1e-3, atol=1e-4)
    print(f"[fused-geglu] numeric parity OK — max abs error {max_abs:.3e}")
    print("[fused-geglu] SUCCESS — xat.fused_geglu ran end to end on the "
          "fabric, from Xern MLIR")
    return 0


if __name__ == "__main__":
    sys.exit(main())
