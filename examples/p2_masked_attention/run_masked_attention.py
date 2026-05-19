#!/usr/bin/env cs_python
"""CerebrasHLO P2 masked-attention example — run + verify.

A `xat.fused_attention_masked` dump (XERN's `xat` transformer dialect) with
`mask_pattern = "causal"`. The front door lowers it to the @attention kernel
with a `causal` flag — the kernel masks scores where the key index exceeds
the query index, so each query attends only to keys at or before its
position. The explicit mask/bias operands are redundant for a causal pattern
and are dropped.

The device computes softmax's exp as 1/sig(-y)-1; the host reference uses a
stable softmax, hence the wider band.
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
    Tk, _ = k["shape"]
    scale = float(m["scale"])
    print(f"[p2-mask] causal attention  Q:{Tq}x{D}  K:{Tk}x{D}  scale={scale:g}")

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

    # Host reference: causal-masked softmax attention.
    S = (Q @ K.T) * scale
    causal = np.triu(np.ones((Tq, Tk), dtype=bool), k=1)  # key > query
    S = np.where(causal, -3.0e38, S)
    S = S - S.max(axis=1, keepdims=True)
    P = np.exp(S)
    P = P / P.sum(axis=1, keepdims=True)
    O_ref = (P @ V).astype(np.float32)

    max_abs = float(np.max(np.abs(O - O_ref)))
    np.testing.assert_allclose(O_ref, O, rtol=1e-3, atol=1e-4)
    print(f"[p2-mask] numeric parity OK (exp-via-sigmoid) — max abs error "
          f"{max_abs:.3e}")
    print("[p2-mask] SUCCESS — a xat.fused_attention_masked dump ran end to "
          "end on the fabric, from Xern MLIR")
    return 0


if __name__ == "__main__":
    sys.exit(main())
