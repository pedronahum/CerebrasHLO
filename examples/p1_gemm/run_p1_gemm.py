#!/usr/bin/env cs_python
"""CerebrasHLO P1 vertical slice — run + verify (f32 or bf16).

Executes the CSL emitted from a Fabric IR GEMM through the CerebrasHLO runtime
and checks numeric parity against a host NumPy reference, applying the §5.4
precision policy and per-dtype tolerance bands (DESIGN.md §12, P1).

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
from cerebrashlo.precision import cast_host, round_bf16, TOLERANCE  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact", required=True, help="compiled artifact dir")
    ap.add_argument("--manifest", required=True, help="emitter manifest.json")
    ap.add_argument("--cmaddr", default=None,
                    help="IP:port of a real CS system (default: simulator)")
    args = ap.parse_args()

    manifest = json.loads(Path(args.manifest).read_text())
    (a, b), (c,) = manifest["inputs"], manifest["outputs"]
    M, K = a["shape"]
    K2, N = b["shape"]
    assert K == K2, "inconsistent GEMM shapes in manifest"
    print(f"[p1] kernel={manifest['kernel']}  "
          f"A:{M}x{K}/{a['dtype']}  B:{K}x{N}/{b['dtype']}  "
          f"C:{M}x{N}/{c['dtype']}  device={manifest['device_dtype']}")

    np.random.seed(7)
    A = cast_host(np.random.rand(M, K), a["dtype"])
    B = cast_host(np.random.rand(K, N), b["dtype"])

    with CerebrasRuntime(args.artifact, cmaddr=args.cmaddr) as rt:
        rt.h2d(a["name"], A, 1, 1, M * K)
        rt.h2d(b["name"], B, 1, 1, K * N)
        rt.launch(manifest["launch"])
        c_flat = rt.d2h(c["name"], 1, 1, M * N, dtype=np.float32)

    C = c_flat.reshape(M, N)
    C_ref = (A @ B).astype(np.float32)
    if c["dtype"] == "bf16":  # narrow at the host boundary (§5.4)
        C, C_ref = round_bf16(C), round_bf16(C_ref)

    tol = TOLERANCE[c["dtype"]]
    max_abs = float(np.max(np.abs(C - C_ref)))
    np.testing.assert_allclose(C_ref, C, **tol)
    print(f"[p1] numeric parity OK — {c['dtype']} band "
          f"rtol={tol['rtol']} atol={tol['atol']}; max abs error {max_abs:.3e}")
    print("[p1] SUCCESS — Fabric IR -> CSL -> WSE, end to end")
    return 0


if __name__ == "__main__":
    sys.exit(main())
