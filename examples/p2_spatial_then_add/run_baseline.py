#!/usr/bin/env cs_python
"""CerebrasHLO P2 spatial-then-add single-PE-per-op baseline — run + verify.

Forces --gemm-grid=1 --row-tiles=1 so emitGraphPipeline composes a
single-PE-per-op pipeline (no spatial sub-block, no row replication).
Inputs/outputs are plain row-major M*N tensors loaded onto each rect's
PE. Verify Y = A @ B + D against numpy. Used to head-to-head against
the spatial path (run.sh).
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
    inputs = {i["name"]: i for i in m["inputs"]}
    outputs = {o["name"]: o for o in m["outputs"]}
    # The graph composer reports rectangle PE placements in the manifest.
    print(f"[baseline] single-PE per op, {m['kernel']!r}")

    np.random.seed(7)
    # Recover M,K,N from the first input.
    s0 = inputs["g0"]["shape"]
    s1 = inputs["g1"]["shape"]
    M, K = s0
    K2, N = s1
    assert K == K2, f"K mismatch {K} vs {K2}"
    A = np.random.rand(M, K).astype(np.float32)
    B = np.random.rand(K, N).astype(np.float32)
    D = np.random.rand(M, N).astype(np.float32)
    host = {"g0": A, "g1": B, "g2": D}

    def pe_of(spec):
        # Composer manifests carry pe coords per dist/collect.
        p = spec.get("pe") or [0, 0]
        return p[0], p[1]

    with CerebrasRuntime(args.artifact, cmaddr=args.cmaddr) as rt:
        for name in ("g0", "g1", "g2"):
            spec = inputs[name]
            mat = host[name]
            x, y = pe_of(spec)
            rt.h2d(spec["name"], mat.ravel(), 1, 1, mat.size, x=x, y=y)
        rt.launch(m["launch"])
        spec = outputs["Y"]
        x, y = pe_of(spec)
        flat = rt.d2h(spec["name"], 1, 1, M * N, dtype=np.float32, x=x, y=y)
        Y = flat.reshape(M, N)

    Y_ref = A @ B + D
    max_abs = float(np.max(np.abs(Y - Y_ref)))
    np.testing.assert_allclose(Y_ref, Y, rtol=1e-5, atol=1e-6)
    print(f"[baseline] numeric parity OK — max abs error {max_abs:.3e}")
    print(f"[baseline] SUCCESS — single-PE-per-op composed program")
    return 0


if __name__ == "__main__":
    sys.exit(main())
