#!/usr/bin/env cs_python
"""CerebrasHLO P1 vertical slice — run + verify.

Executes the CSL emitted from `gemm.mlir` (Fabric IR) through the CerebrasHLO
runtime and checks numeric parity against a host NumPy reference. Together with
`cerebras-hlo-translate` and the cslc driver this closes the P1 spine:
Fabric IR -> CSL -> WSE (DESIGN.md §12, P1).

Run inside the cs_sdk VM, or via `examples/p1_gemm/p1.sh`.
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

    manifest = json.loads(Path(args.manifest).read_text())
    (a_spec, b_spec), (c_spec,) = manifest["inputs"], manifest["outputs"]
    M, K = a_spec["shape"]
    K2, N = b_spec["shape"]
    assert K == K2, "inconsistent GEMM shapes in manifest"
    print(f"[p1] kernel={manifest['kernel']}  A:{M}x{K}  B:{K}x{N}  C:{M}x{N}")

    np.random.seed(7)
    A = np.random.rand(M, K).astype(np.float32)
    B = np.random.rand(K, N).astype(np.float32)

    with CerebrasRuntime(args.artifact, cmaddr=args.cmaddr) as rt:
        rt.h2d(a_spec["name"], A, 1, 1, M * K)
        rt.h2d(b_spec["name"], B, 1, 1, K * N)
        rt.launch(manifest["launch"])
        c_flat = rt.d2h(c_spec["name"], 1, 1, M * N, dtype=np.float32)

    C = c_flat.reshape(M, N)
    C_ref = A @ B

    # P1 tolerance band (DESIGN.md §5.4): f32 inputs, f32 accumulation.
    max_abs = float(np.max(np.abs(C - C_ref)))
    np.testing.assert_allclose(C_ref, C, rtol=1e-5, atol=1e-6)
    print(f"[p1] numeric parity OK — max abs error {max_abs:.3e}")
    print("[p1] SUCCESS — Fabric IR -> CSL -> WSE, end to end")
    return 0


if __name__ == "__main__":
    sys.exit(main())
