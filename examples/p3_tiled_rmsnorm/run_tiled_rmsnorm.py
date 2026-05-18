#!/usr/bin/env cs_python
"""CerebrasHLO — row-tiled RMS-norm, run + verify.

Y[M,N] = rmsnorm(X[M,N], G[N]) with the M rows split across a 1xT PE strip. The
manifest's `tiling` fields drive the host: a "rows" input is distributed
slab by slab (PE t gets rows [t*M/T, (t+1)*M/T)), a "replicated" input is
sent whole to every PE, and a "rows" output is gathered back slab by slab.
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
    (out,) = m["outputs"]
    x_s = m["inputs"][0]
    M, N = x_s["shape"]
    print(f"[tiled-rms] Y[{M},{N}] = rmsnorm(X, G), M split across {T} PEs "
          f"({M // T} rows/PE)")

    np.random.seed(61)
    data = {s["name"]: np.random.rand(*s["shape"]).astype(np.float32)
            for s in m["inputs"]}

    with CerebrasRuntime(args.artifact, cmaddr=args.cmaddr) as rt:
        for s in m["inputs"]:
            arr = data[s["name"]]
            if s["tiling"] == "rows":
                mt = s["shape"][0] // T
                for t in range(T):
                    slab = np.ascontiguousarray(arr[t * mt:(t + 1) * mt])
                    rt.h2d(s["name"], slab, 1, 1, slab.size, x=t, y=0)
            else:  # replicated — the whole tensor onto every PE
                for t in range(T):
                    rt.h2d(s["name"], arr, 1, 1, arr.size, x=t, y=0)
        rt.launch(m["launch"])
        oM, oN = out["shape"]
        mt = oM // T
        parts = []
        for t in range(T):
            flat = rt.d2h(out["name"], 1, 1, mt * oN, dtype=np.float32,
                          x=t, y=0)
            parts.append(flat.reshape(mt, oN))
        C = np.vstack(parts)

    X, G = data["X"], data["G"]
    ms = np.mean(X * X, axis=1, keepdims=True)
    C_ref = (X / np.sqrt(ms + 1e-5) * G[None, :]).astype(np.float32)
    max_abs = float(np.max(np.abs(C - C_ref)))
    np.testing.assert_allclose(C_ref, C, rtol=1e-3, atol=1e-4)
    print(f"[tiled-rms] numeric parity OK — max abs error {max_abs:.3e}")
    print(f"[tiled-rms] SUCCESS — a {M}x{N} RMS-norm ran row-tiled across {T} PEs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
