#!/usr/bin/env cs_python
"""CerebrasHLO P3 — on-fabric flash attention run + verify.

Runs the two-pass key-tiled flash attention (emitted from a P×P-rectangle
Fabric program) through the CerebrasHLO runtime and checks numeric parity.
K/V are tiled across the grid columns, queries across the rows; the softmax
reduction runs on the fabric (DESIGN.md §12, P3).

Run inside the cs_sdk VM, or via `examples/p3_flash_attention/p3_flash.sh`.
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
    P = m["grid"][0]
    q, k, v = m["inputs"]
    (o,) = m["outputs"]
    Tq, D = q["shape"]
    Tk, Dk = k["shape"]
    assert D == Dk and Tq % P == 0 and Tk % P == 0, "manifest shape mismatch"
    Tqp, Tkp = Tq // P, Tk // P
    print(f"[p3] flash attention  grid {P}x{P} ({P * P} PEs)  "
          f"Q:{Tq}x{D}  K:{Tk}x{D}  keys tiled {P}-way, queries {P}-way")

    np.random.seed(7)
    Q = np.random.rand(Tq, D).astype(np.float32)
    K = np.random.rand(Tk, D).astype(np.float32)
    V = np.random.rand(Tk, D).astype(np.float32)

    # PE(x,y) holds query-block y (replicated across x) and key/value-block x
    # (replicated across y).
    Q_pe = np.broadcast_to(Q.reshape(P, 1, Tqp * D), (P, P, Tqp * D))
    K_pe = np.broadcast_to(K.reshape(1, P, Tkp * D), (P, P, Tkp * D))
    V_pe = np.broadcast_to(V.reshape(1, P, Tkp * D), (P, P, Tkp * D))

    with CerebrasRuntime(args.artifact, cmaddr=args.cmaddr) as rt:
        rt.h2d(q["name"], Q_pe, P, P, Tqp * D)
        rt.h2d(k["name"], K_pe, P, P, Tkp * D)
        rt.h2d(v["name"], V_pe, P, P, Tkp * D)
        rt.launch(m["launch"])
        o_flat = rt.d2h(o["name"], P, P, Tqp * D, dtype=np.float32)

    # The result for query-block y is on its row-root PE(x=0, y).
    O = o_flat.reshape(P, P, Tqp, D)[:, 0, :, :].reshape(Tq, D)

    S = (Q @ K.T) * (1.0 / np.sqrt(D))
    S = S - S.max(axis=1, keepdims=True)
    W = np.exp(S)
    W = W / W.sum(axis=1, keepdims=True)
    O_ref = (W @ V).astype(np.float32)

    max_abs = float(np.max(np.abs(O - O_ref)))
    np.testing.assert_allclose(O_ref, O, rtol=1e-3, atol=1e-4)
    print(f"[p3] numeric parity OK (on-fabric softmax reduction) — "
          f"max abs error {max_abs:.3e}")
    print(f"[p3] SUCCESS — on-fabric flash attention across {P * P} PEs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
