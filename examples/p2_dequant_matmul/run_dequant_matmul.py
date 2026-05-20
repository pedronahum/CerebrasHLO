#!/usr/bin/env cs_python
"""CerebrasHLO weight-only dequantised matmul example — run + verify.

A graph exercising xat.dequant_matmul, which the importer decomposes into
5 small kernels (broadcast×2, sub, mul, gemm), flowed end-to-end on the
WSE simulator:
  W = (W_quant - zero_point) * scale
  y = X @ W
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
    x_nm, wq_nm, s_nm, zp_nm = order

    np.random.seed(59)
    X = np.random.rand(*spec[x_nm]["shape"]).astype(np.float32)
    Wq = (np.random.rand(*spec[wq_nm]["shape"]) * 8.0).astype(np.float32)
    # scalar dequant params, carried to the device as 1-element f32 buffers.
    scale = np.array([0.125], dtype=np.float32)
    zp = np.array([4.0], dtype=np.float32)
    data = {x_nm: X, wq_nm: Wq, s_nm: scale, zp_nm: zp}
    print(f"[dequant-matmul] X @ ((W_quant - zp) * scale): "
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
    W = (Wq - zp[0]) * scale[0]
    Y_ref = (X @ W).astype(np.float32)

    max_abs = float(np.max(np.abs(Y - Y_ref)))
    np.testing.assert_allclose(Y_ref, Y, rtol=1e-3, atol=1e-4)
    print(f"[dequant-matmul] numeric parity OK — max abs error {max_abs:.3e}")
    print("[dequant-matmul] SUCCESS — xat.dequant_matmul ran end to end "
          "on the fabric, from Xern MLIR")
    return 0


if __name__ == "__main__":
    sys.exit(main())
