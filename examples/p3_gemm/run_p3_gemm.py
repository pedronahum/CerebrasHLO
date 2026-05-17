#!/usr/bin/env cs_python
"""CerebrasHLO P3 — spatial GEMM run + verify.

Runs the SUMMA spatial GEMM (emitted from a PxP-rectangle Fabric program)
through the CerebrasHLO runtime and checks numeric parity. Inputs/outputs use
the SUMMA "cliff" distribution across the PE grid (DESIGN.md §12, P3).

Run inside the cs_sdk VM, or via `examples/p3_gemm/p3.sh`.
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
    ap.add_argument("--manifest", required=True, help="emitter manifest.json")
    ap.add_argument("--cmaddr", default=None,
                    help="IP:port of a real CS system (default: simulator)")
    args = ap.parse_args()

    m = json.loads(Path(args.manifest).read_text())
    P = m["grid"][0]
    Mt, Kt, Nt = m["tile"]["Mt"], m["tile"]["Kt"], m["tile"]["Nt"]
    M, K, N = Mt * P, Kt * P, Nt * P
    print(f"[p3] spatial GEMM  grid {P}x{P} ({P * P} PEs)  "
          f"A:{M}x{K}  B:{K}x{N}  C:{M}x{N}")

    np.random.seed(7)
    A = np.random.rand(M, K).astype(np.float32)
    B = np.random.rand(K, N).astype(np.float32)

    with CerebrasRuntime(args.artifact, cmaddr=args.cmaddr) as rt:
        rt.h2d("A", to_cliff(A, P, P), P, P, Mt * Kt)
        rt.h2d("B", to_cliff(B, P, P), P, P, Kt * Nt)
        rt.launch(m["launch"])
        c_flat = rt.d2h("C", P, P, Mt * Nt, dtype=np.float32)

    C = from_cliff(c_flat, P, P, Mt, Nt)
    C_ref = A @ B

    max_abs = float(np.max(np.abs(C - C_ref)))
    np.testing.assert_allclose(C_ref, C, rtol=1e-5, atol=1e-6)
    print(f"[p3] numeric parity OK — max abs error {max_abs:.3e}")
    print(f"[p3] SUCCESS — spatial GEMM across {P * P} PEs, end to end")
    return 0


if __name__ == "__main__":
    sys.exit(main())
