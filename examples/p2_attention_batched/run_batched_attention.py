#!/usr/bin/env cs_python
"""CerebrasHLO P2 batched-attention example — run + verify.

XERN's examples/44_attention_smoke.xern with BatchHeads bound to 4: a real
`xat` attention dump whose Q/K/V carry a BatchHeads leading dimension. Batched
attention is N independent 2-D attentions — one per (batch x head) slice — so
the front door emits it on a 1xT PE strip: each input's batch dimension folds
into the rows ([T*S, D]), and the manifest's `tiling: "rows"` drives the host
to distribute slab t to PE t and gather the result the same way.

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


def attention(Q, K, V, scale):
    S = (Q @ K.T) * scale
    S = S - S.max(axis=1, keepdims=True)
    P = np.exp(S)
    P = P / P.sum(axis=1, keepdims=True)
    return (P @ V).astype(np.float32)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact", required=True, help="compiled artifact dir")
    ap.add_argument("--manifest", required=True, help="emitter manifest.json")
    ap.add_argument("--cmaddr", default=None,
                    help="IP:port of a real CS system (default: simulator)")
    args = ap.parse_args()

    m = json.loads(Path(args.manifest).read_text())
    T = m["tiles"]
    scale = float(m["scale"])
    q_s, k_s, v_s = m["inputs"]
    (o_s,) = m["outputs"]
    Sq = q_s["shape"][0] // T  # query rows per slice
    Sk = k_s["shape"][0] // T  # key rows per slice
    D = q_s["shape"][1]
    print(f"[p2-battn] {T} attention slices  Q:{Sq}x{D}  K:{Sk}x{D}  "
          f"V:{Sk}x{D}  scale={scale:g}  (1x{T} PE strip)")

    np.random.seed(7)
    data = {s["name"]: np.random.rand(*s["shape"]).astype(np.float32)
            for s in m["inputs"]}

    with CerebrasRuntime(args.artifact, cmaddr=args.cmaddr) as rt:
        for s in m["inputs"]:
            arr = data[s["name"]]
            rows = s["shape"][0] // T
            for t in range(T):
                slab = np.ascontiguousarray(arr[t * rows:(t + 1) * rows])
                rt.h2d(s["name"], slab, 1, 1, slab.size, x=t, y=0)
        rt.launch(m["launch"])
        parts = []
        for t in range(T):
            flat = rt.d2h(o_s["name"], 1, 1, Sq * D, dtype=np.float32,
                          x=t, y=0)
            parts.append(flat.reshape(Sq, D))
        O = np.vstack(parts)

    Q, K, V = data[q_s["name"]], data[k_s["name"]], data[v_s["name"]]
    O_ref = np.vstack([attention(Q[t * Sq:(t + 1) * Sq],
                                 K[t * Sk:(t + 1) * Sk],
                                 V[t * Sk:(t + 1) * Sk], scale)
                       for t in range(T)])

    max_abs = float(np.max(np.abs(O - O_ref)))
    np.testing.assert_allclose(O_ref, O, rtol=1e-3, atol=1e-4)
    print(f"[p2-battn] numeric parity OK (exp-via-sigmoid) — max abs error "
          f"{max_abs:.3e}")
    print(f"[p2-battn] SUCCESS — {T} batched attention slices ran end to end "
          f"on a 1x{T} PE strip, from a real xat dump")
    return 0


if __name__ == "__main__":
    sys.exit(main())
