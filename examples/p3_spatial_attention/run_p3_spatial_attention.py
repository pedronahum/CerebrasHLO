#!/usr/bin/env cs_python
"""CerebrasHLO P3 — spatial multi-PE attention run + verify.

Row-parallel attention: the Tq query rows are split into P*P contiguous
blocks, one per PE; K and V are replicated to every PE. Each PE then computes
full attention for its slab independently — no inter-PE communication. Verified
against a host NumPy reference (DESIGN.md §12, P3).

Run inside the cs_sdk VM, or via `examples/p3_spatial_attention/p3_spatial_attn.sh`.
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
    rows_pe = m["rows_per_pe"]
    q, k, v = m["inputs"]
    (o,) = m["outputs"]
    Tq, D = q["shape"]
    Tk, Dk = k["shape"]
    assert D == Dk and Tq == P * P * rows_pe, "manifest shape mismatch"
    print(f"[p3] spatial attention  grid {P}x{P} ({P * P} PEs, "
          f"{rows_pe} query rows/PE)  Q:{Tq}x{D}  K:{Tk}x{D}  V:{Tk}x{D}")

    np.random.seed(7)
    Q = np.random.rand(Tq, D).astype(np.float32)
    K = np.random.rand(Tk, D).astype(np.float32)
    V = np.random.rand(Tk, D).astype(np.float32)

    # Row-parallel layout: Q split into P*P contiguous row-blocks (one per PE);
    # K and V replicated to every PE.
    Q_pe = Q.reshape(P, P, rows_pe * D)
    K_pe = np.broadcast_to(K.reshape(1, 1, Tk * D), (P, P, Tk * D))
    V_pe = np.broadcast_to(V.reshape(1, 1, Tk * D), (P, P, Tk * D))

    with CerebrasRuntime(args.artifact, cmaddr=args.cmaddr) as rt:
        rt.h2d(q["name"], Q_pe, P, P, rows_pe * D)
        rt.h2d(k["name"], K_pe, P, P, Tk * D)
        rt.h2d(v["name"], V_pe, P, P, Tk * D)
        rt.launch(m["launch"])
        o_flat = rt.d2h(o["name"], P, P, rows_pe * D, dtype=np.float32)

    # Per-PE O blocks are contiguous in query-row order — reshape reassembles.
    O = o_flat.reshape(Tq, D)

    # Host reference: stable softmax attention.
    S = (Q @ K.T) * (1.0 / np.sqrt(D))
    S = S - S.max(axis=1, keepdims=True)
    W = np.exp(S)
    W = W / W.sum(axis=1, keepdims=True)
    O_ref = (W @ V).astype(np.float32)

    max_abs = float(np.max(np.abs(O - O_ref)))
    np.testing.assert_allclose(O_ref, O, rtol=1e-3, atol=1e-4)
    print(f"[p3] numeric parity OK (exp-via-sigmoid) — max abs error "
          f"{max_abs:.3e}")
    print(f"[p3] SUCCESS — spatial attention across {P * P} PEs, end to end")
    return 0


if __name__ == "__main__":
    sys.exit(main())
