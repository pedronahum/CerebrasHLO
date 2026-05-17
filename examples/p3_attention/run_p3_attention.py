#!/usr/bin/env cs_python
"""CerebrasHLO P3 — single-PE attention run + verify.

Runs the fused attention kernel (O = softmax(QKᵀ/√D)V) through the CerebrasHLO
runtime and checks numeric parity against a host NumPy reference. The device
computes softmax's exp as 1/sig(-y)-1 (CSL <math> has sigmoid, not exp), so the
tolerance band is slightly wider than the f32 GEMM's.

Run inside the cs_sdk VM, or via `examples/p3_attention/p3_attn.sh`.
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
    q, k, v = m["inputs"]
    (o,) = m["outputs"]
    Tq, D = q["shape"]
    Tk, Dk = k["shape"]
    assert D == Dk, "inconsistent attention head dim"
    print(f"[p3] attention  Q:{Tq}x{D}  K:{Tk}x{D}  V:{Tk}x{D}  O:{Tq}x{D}")

    np.random.seed(7)
    Q = np.random.rand(Tq, D).astype(np.float32)
    K = np.random.rand(Tk, D).astype(np.float32)
    V = np.random.rand(Tk, D).astype(np.float32)

    with CerebrasRuntime(args.artifact, cmaddr=args.cmaddr) as rt:
        rt.h2d(q["name"], Q, 1, 1, Tq * D)
        rt.h2d(k["name"], K, 1, 1, Tk * D)
        rt.h2d(v["name"], V, 1, 1, Tk * D)
        rt.launch(m["launch"])
        o_flat = rt.d2h(o["name"], 1, 1, Tq * D, dtype=np.float32)

    O = o_flat.reshape(Tq, D)

    # Host reference: stable softmax attention.
    S = (Q @ K.T) * (1.0 / np.sqrt(D))
    S = S - S.max(axis=1, keepdims=True)
    P = np.exp(S)
    P = P / P.sum(axis=1, keepdims=True)
    O_ref = (P @ V).astype(np.float32)

    max_abs = float(np.max(np.abs(O - O_ref)))
    np.testing.assert_allclose(O_ref, O, rtol=1e-3, atol=1e-4)
    print(f"[p3] numeric parity OK (exp-via-sigmoid) — max abs error "
          f"{max_abs:.3e}")
    print("[p3] SUCCESS — single-PE attention, end to end")
    return 0


if __name__ == "__main__":
    sys.exit(main())
