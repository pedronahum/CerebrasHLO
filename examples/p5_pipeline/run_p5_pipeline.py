#!/usr/bin/env cs_python
"""CerebrasHLO B-2 — composed pipeline run + verify.

Runs the emitter-composed gemm -> rmsnorm pipeline. Inputs are placed per the
manifest's per-PE assignment (A/B on the gemm PE, gamma on the rmsnorm PE);
the gemm result crosses the fabric on-chip. Verified against NumPy.

Run inside the cs_sdk VM, or via `examples/p5_pipeline/p5_pipeline.sh`.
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
    a_spec, b_spec, g_spec = m["inputs"]
    (y_spec,) = m["outputs"]
    M, K = a_spec["shape"]
    _, N = b_spec["shape"]
    print(f"[b2] composed pipeline  gemm({M}x{K} @ {K}x{N}) -> rmsnorm "
          f"-> Y:{M}x{N}")

    np.random.seed(7)
    A = np.random.rand(M, K).astype(np.float32)
    B = np.random.rand(K, N).astype(np.float32)
    G = np.random.rand(N).astype(np.float32)
    data = {a_spec["name"]: (A, M * K), b_spec["name"]: (B, K * N),
            g_spec["name"]: (G, N)}

    with CerebrasRuntime(args.artifact, cmaddr=args.cmaddr) as rt:
        for spec in m["inputs"]:
            arr, elems = data[spec["name"]]
            rt.h2d(spec["name"], arr, 1, 1, elems,
                   x=spec["pe"][0], y=spec["pe"][1])
        rt.launch(m["launch"])
        oM, oN = y_spec["shape"]
        y_flat = rt.d2h(y_spec["name"], 1, 1, oM * oN, dtype=np.float32,
                        x=y_spec["pe"][0], y=y_spec["pe"][1])

    Y = y_flat.reshape(oM, oN)

    C = A @ B
    ms = np.mean(C * C, axis=1, keepdims=True)
    Y_ref = (C / np.sqrt(ms + 1e-5) * G[None, :]).astype(np.float32)

    max_abs = float(np.max(np.abs(Y - Y_ref)))
    np.testing.assert_allclose(Y_ref, Y, rtol=1e-4, atol=1e-5)
    print(f"[b2] numeric parity OK — max abs error {max_abs:.3e}")
    print("[b2] SUCCESS — gemm -> rmsnorm composed by the emitter, "
          "on the fabric")
    return 0


if __name__ == "__main__":
    sys.exit(main())
