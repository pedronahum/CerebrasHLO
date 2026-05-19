#!/usr/bin/env cs_python
"""CerebrasHLO P2 row-replicated FFN — run + verify.

A composed feed-forward block, y = gelu(x @ W1) @ W2, row-replicated across
T PE bands (`--xern-to-fabric='row-tiles=T'`). Every activation is
`shard [T,1]`; the §17 composer spreads the gemm -> gelu -> gemm chain onto
T independent bands, each running it on M/T rows. The manifest's `tiling`
fields drive the host — a "rows" tensor is split slab by slab across the
bands, a "replicated" tensor is sent whole onto every band, the "rows"
output is gathered. The unary @gelu stage is handled by the generic graph
composer (the linear fast-path is binary-only).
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
    ap.add_argument("--artifact", required=True, help="compiled artifact dir")
    ap.add_argument("--manifest", required=True, help="emitter manifest.json")
    ap.add_argument("--cmaddr", default=None,
                    help="IP:port of a real CS system (default: simulator)")
    args = ap.parse_args()

    m = json.loads(Path(args.manifest).read_text())
    T = m["tiles"]
    H = m["band_height"]  # PE rows per band on the boustrophedon grid
    x_s, w1_s, w2_s = m["inputs"]
    (y_s,) = m["outputs"]
    M, K = x_s["shape"]
    _, Hd = w1_s["shape"]
    _, N = w2_s["shape"]
    print(f"[p2-rowtile] y = gelu(x[{M}x{K}] @ W1[{K}x{Hd}]) @ W2[{Hd}x{N}], "
          f"row-replicated across {T} PE bands ({M // T} rows/band)")

    np.random.seed(47)
    data = {s["name"]: np.random.rand(*s["shape"]).astype(np.float32)
            for s in m["inputs"]}

    # The graph composer places a tensor at PE (col, r*band_height + row) of
    # band r — its `col`/`row` are the offset within the band.
    def pe(spec, r):
        return spec["col"], r * H + spec["row"]

    with CerebrasRuntime(args.artifact, cmaddr=args.cmaddr) as rt:
        for s in m["inputs"]:
            arr = data[s["name"]]
            if s["tiling"] == "rows":
                mt = s["shape"][0] // T
                for r in range(T):
                    slab = np.ascontiguousarray(arr[r * mt:(r + 1) * mt])
                    x, y = pe(s, r)
                    rt.h2d(s["name"], slab, 1, 1, slab.size, x=x, y=y)
            else:  # replicated onto every band
                for r in range(T):
                    x, y = pe(s, r)
                    rt.h2d(s["name"], arr, 1, 1, arr.size, x=x, y=y)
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

    X, W1, W2 = data[x_s["name"]], data[w1_s["name"]], data[w2_s["name"]]
    Y_ref = (gelu((X @ W1).astype(np.float32)) @ W2).astype(np.float32)

    max_abs = float(np.max(np.abs(Y - Y_ref)))
    np.testing.assert_allclose(Y_ref, Y, rtol=1e-3, atol=1e-4)
    print(f"[p2-rowtile] numeric parity OK — max abs error {max_abs:.3e}")
    print(f"[p2-rowtile] SUCCESS — a gemm -> gelu -> gemm FFN ran "
          f"row-replicated across {T} PE bands")
    return 0


if __name__ == "__main__":
    sys.exit(main())
