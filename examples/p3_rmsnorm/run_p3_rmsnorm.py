#!/usr/bin/env cs_python
"""CerebrasHLO P3 — RMSNorm run + verify.

Runs the single-PE RMS-normalisation kernel through the CerebrasHLO runtime
and checks numeric parity against a host NumPy reference (DESIGN.md §12, P3).

Run inside the cs_sdk VM, or via `examples/p3_rmsnorm/p3_rmsnorm.sh`.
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
    x_spec, g_spec = m["inputs"]
    (y_spec,) = m["outputs"]
    Rows, D = x_spec["shape"]
    print(f"[p3] rmsnorm  X:{Rows}x{D}  gamma:{D}")

    np.random.seed(7)
    X = np.random.rand(Rows, D).astype(np.float32)
    G = np.random.rand(D).astype(np.float32)

    with CerebrasRuntime(args.artifact, cmaddr=args.cmaddr) as rt:
        rt.h2d(x_spec["name"], X, 1, 1, Rows * D)
        rt.h2d(g_spec["name"], G, 1, 1, D)
        rt.launch(m["launch"])
        y_flat = rt.d2h(y_spec["name"], 1, 1, Rows * D, dtype=np.float32)

    Y = y_flat.reshape(Rows, D)

    ms = np.mean(X * X, axis=1, keepdims=True)
    Y_ref = (X / np.sqrt(ms + 1e-5) * G[None, :]).astype(np.float32)

    max_abs = float(np.max(np.abs(Y - Y_ref)))
    np.testing.assert_allclose(Y_ref, Y, rtol=1e-4, atol=1e-5)
    print(f"[p3] numeric parity OK — max abs error {max_abs:.3e}")
    print("[p3] SUCCESS — single-PE RMSNorm, end to end")
    return 0


if __name__ == "__main__":
    sys.exit(main())
