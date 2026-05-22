#!/usr/bin/env cs_python
"""CerebrasHLO P3 sub-rect SUMMA — run + verify (DESIGN.md §17.5 slice 2b.1).

Same algorithm as run_p3_gemm.py but the SUMMA tile sits at a non-zero
origin (Cb, Rb) inside a wider (W, H) grid. The `origin` field in the
manifest is plumbed through to h2d/d2h's (x, y) so the host loads/reads
the right sub-block PEs.

Run inside the cs_sdk VM, or via `examples/p3_gemm_subrect/run.sh`.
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
    ap.add_argument("--artifact", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--cmaddr", default=None)
    args = ap.parse_args()

    m = json.loads(Path(args.manifest).read_text())
    P = m["grid"][0]
    Mt, Kt, Nt = m["tile"]["Mt"], m["tile"]["Kt"], m["tile"]["Nt"]
    M, K, N = Mt * P, Kt * P, Nt * P
    Cb, Rb = m["origin"]
    print(f"[p3-subrect] SUMMA {P}x{P} ({P*P} PEs) at origin ({Cb},{Rb}) "
          f"in {m['fabric_dims']}  A:{M}x{K}  B:{K}x{N}  C:{M}x{N}")

    np.random.seed(7)
    A = np.random.rand(M, K).astype(np.float32)
    B = np.random.rand(K, N).astype(np.float32)

    with CerebrasRuntime(args.artifact, cmaddr=args.cmaddr) as rt:
        rt.h2d("A", to_cliff(A, P, P), P, P, Mt * Kt, x=Cb, y=Rb)
        rt.h2d("B", to_cliff(B, P, P), P, P, Kt * Nt, x=Cb, y=Rb)
        rt.launch(m["launch"])
        c_flat = rt.d2h("C", P, P, Mt * Nt, dtype=np.float32, x=Cb, y=Rb)

    C = from_cliff(c_flat, P, P, Mt, Nt)
    C_ref = A @ B

    max_abs = float(np.max(np.abs(C - C_ref)))
    np.testing.assert_allclose(C_ref, C, rtol=1e-5, atol=1e-6)
    print(f"[p3-subrect] numeric parity OK — max abs error {max_abs:.3e}")
    print(f"[p3-subrect] SUCCESS — SUMMA on a non-zero-origin sub-block")
    return 0


if __name__ == "__main__":
    sys.exit(main())
