#!/usr/bin/env cs_python
"""CerebrasHLO — row-replicated composed residual block, run + verify.

A uniformly `shard [T,1]` residual diamond — y = x + f(x), x = A@B,
f = RMS norm — composed by the generic graph composer onto T replica PE
bands, each running the whole diamond on M/T rows. The manifest's `tiling`
fields plus `band_height` drive the host: a tensor at band-relative
[col,row] lives on PE (col, r*band_height + row) of band r; a "rows" tensor
is split slab by slab across the bands, a "replicated" tensor is sent whole
onto every band, and a "rows" output is gathered. No inter-band routing.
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
    T = m["tiles"]
    H = m["band_height"]
    (y_s,) = m["outputs"]
    by_name = {s["name"]: s for s in m["inputs"]}
    a_s, b_s, g_s = by_name["A"], by_name["B"], by_name["G"]
    M, _ = a_s["shape"]
    print(f"[tiled-res] y = x + rmsnorm(x), x = A@B — residual diamond "
          f"row-replicated across {T} bands ({M // T} rows/band)")

    np.random.seed(29)
    data = {s["name"]: np.random.rand(*s["shape"]).astype(np.float32)
            for s in m["inputs"]}

    def pe(spec, r):
        return spec["col"], r * H + spec["row"]

    with CerebrasRuntime(args.artifact, cmaddr=args.cmaddr) as rt:
        for spec in m["inputs"]:
            arr = data[spec["name"]]
            if spec["tiling"] == "rows":
                mt = spec["shape"][0] // T
                for r in range(T):
                    slab = np.ascontiguousarray(arr[r * mt:(r + 1) * mt])
                    x, y = pe(spec, r)
                    rt.h2d(spec["name"], slab, 1, 1, slab.size, x=x, y=y)
            else:  # replicated onto every band
                for r in range(T):
                    x, y = pe(spec, r)
                    rt.h2d(spec["name"], arr, 1, 1, arr.size, x=x, y=y)
        rt.launch(m["launch"])
        oM, oN = y_s["shape"]
        mt = oM // T
        parts = []
        for r in range(T):
            x, y = pe(y_s, r)
            flat = rt.d2h(y_s["name"], 1, 1, mt * oN, dtype=np.float32,
                          x=x, y=y)
            parts.append(flat.reshape(mt, oN))
        Y = np.vstack(parts)

    # Host reference: x = A@B, then the residual y = x + rmsnorm(x).
    X = (data["A"] @ data["B"]).astype(np.float32)
    ms = np.mean(X * X, axis=1, keepdims=True)
    fx = (X / np.sqrt(ms + 1e-5) * data["G"][None, :]).astype(np.float32)
    Y_ref = (X + fx).astype(np.float32)

    max_abs = float(np.max(np.abs(Y - Y_ref)))
    np.testing.assert_allclose(Y_ref, Y, rtol=1e-3, atol=1e-4)
    print(f"[tiled-res] numeric parity OK — max abs error {max_abs:.3e}")
    print(f"[tiled-res] SUCCESS — a residual diamond ran row-replicated "
          f"across {T} PE bands")
    return 0


if __name__ == "__main__":
    sys.exit(main())
