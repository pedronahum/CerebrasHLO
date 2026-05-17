#!/usr/bin/env cs_python
"""CerebrasHLO P0 milestone — GEMM end to end through CerebrasHLO's runtime.

Executes a stock SDK GEMM (`gemm-collectives_2d`, already compiled by the
CerebrasHLO cslc driver) through CerebrasHLO's own SdkRuntime wrapper, and
verifies the result against a host NumPy reference. This proves runtime
correctness independently of any compiler code (DESIGN.md §12, P0).

Run inside the cs_sdk VM:

    cs_python examples/p0_gemm/run_p0_gemm.py --artifact <artifact-dir>

or via the orchestrator `examples/p0_gemm/p0.sh`.
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "runtime"))

import numpy as np  # noqa: E402
from cerebrashlo.sdk_runtime import CerebrasRuntime  # noqa: E402
from cerebrashlo.distribution import to_cliff, from_cliff  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact", required=True, help="compiled artifact dir")
    ap.add_argument("--cmaddr", default=None,
                    help="IP:port of a real CS system (default: simulator)")
    args = ap.parse_args()

    artifact = Path(args.artifact).resolve()
    meta = json.loads((artifact / "out.json").read_text())
    P = int(meta["params"]["P"])
    Mt = int(meta["params"]["Mt"])
    Kt = int(meta["params"]["Kt"])
    Nt = int(meta["params"]["Nt"])
    M, K, N = Mt * P, Kt * P, Nt * P
    print(f"[p0] artifact = {artifact}")
    print(f"[p0] grid {P}x{P}   A:{M}x{K}  B:{K}x{N}  C:{M}x{N}")

    # Deterministic inputs (same seed as the upstream SDK example).
    np.random.seed(7)
    A = np.random.rand(M, K).astype(np.float32)
    B = np.random.rand(K, N).astype(np.float32)

    with CerebrasRuntime(artifact, cmaddr=args.cmaddr) as rt:
        rt.h2d("A", to_cliff(A, P, P), P, P, Mt * Kt)
        rt.h2d("B", to_cliff(B, P, P), P, P, Kt * Nt)
        rt.launch("main")
        c_flat = rt.d2h("C", P, P, Mt * Nt, dtype=np.float32)

    C = from_cliff(c_flat, P, P, Mt, Nt)
    C_ref = A @ B

    max_abs = float(np.max(np.abs(C - C_ref)))
    np.testing.assert_allclose(C_ref, C, rtol=1e-5, atol=1e-6)
    print(f"[p0] numeric parity OK — max abs error {max_abs:.3e}")
    print("[p0] SUCCESS — GEMM ran end to end through the CerebrasHLO runtime")
    return 0


if __name__ == "__main__":
    sys.exit(main())
