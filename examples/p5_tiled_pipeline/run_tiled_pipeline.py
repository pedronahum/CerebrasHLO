#!/usr/bin/env cs_python
"""CerebrasHLO — row-replicated composed pipeline, run + verify.

A uniformly `shard [T,1]` linear pipeline (@gemm -> @rmsnorm) composed by
the emitter onto an NxT PE grid: T independent rows, each running the whole
chain on M/T rows. The manifest's `tiling` fields drive the host — a "rows"
tensor is split slab by slab across the T rows (slab r to PE column `col`,
row r), a "replicated" tensor is sent whole onto every row, and a "rows"
output is gathered back. There is no inter-row routing.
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
    a_s, b_s = m["inputs"][0], m["inputs"][1]
    g_specs = m["inputs"][2:]
    (y_s,) = m["outputs"]
    M, K = a_s["shape"]
    _, N = b_s["shape"]
    print(f"[tiled-pipe] gemm({M}x{K}@{K}x{N}) -> rmsnorm, "
          f"composed on a 2x{T} grid ({M // T} rows/PE)")

    np.random.seed(23)
    data = {s["name"]: np.random.rand(*s["shape"]).astype(np.float32)
            for s in m["inputs"]}

    def send(spec):
        arr = data[spec["name"]]
        col = spec["col"]
        if spec["tiling"] == "rows":
            mt = spec["shape"][0] // T
            for r in range(T):
                slab = np.ascontiguousarray(arr[r * mt:(r + 1) * mt])
                rt.h2d(spec["name"], slab, 1, 1, slab.size, x=col, y=r)
        else:  # replicated onto every row
            for r in range(T):
                rt.h2d(spec["name"], arr, 1, 1, arr.size, x=col, y=r)

    with CerebrasRuntime(args.artifact, cmaddr=args.cmaddr) as rt:
        for spec in m["inputs"]:
            send(spec)
        rt.launch(m["launch"])
        oM, oN = y_s["shape"]
        mt = oM // T
        parts = []
        for r in range(T):
            flat = rt.d2h(y_s["name"], 1, 1, mt * oN, dtype=np.float32,
                          x=y_s["col"], y=r)
            parts.append(flat.reshape(mt, oN))
        Y = np.vstack(parts)

    # Host reference: gemm, then RMS norm.
    X = (data[a_s["name"]] @ data[b_s["name"]]).astype(np.float32)
    g = data[g_specs[0]["name"]]
    ms = np.mean(X * X, axis=1, keepdims=True)
    Y_ref = (X / np.sqrt(ms + 1e-5) * g[None, :]).astype(np.float32)

    max_abs = float(np.max(np.abs(Y - Y_ref)))
    np.testing.assert_allclose(Y_ref, Y, rtol=1e-3, atol=1e-4)
    print(f"[tiled-pipe] numeric parity OK — max abs error {max_abs:.3e}")
    print(f"[tiled-pipe] SUCCESS — a 2-stage pipeline ran row-replicated "
          f"across {T} PE rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
