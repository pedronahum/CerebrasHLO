#!/usr/bin/env cs_python
"""CerebrasHLO P2 4-D attention example — run + verify.

XERN's examples/01_attention.xern flowed the whole chain to the WSE. Its
forward kernel is the decomposed attention triple (xat.qk_contract ->
xat.softmax_reduce -> xat.sv_contract) on *4-D* tensors —
[Batch, Seq, Heads, HeadDim].

Attention is independent per (batch x head). In a [B,S,H,D] layout a
(batch,head) slice is strided (Heads sits at dim 2), so the host transposes
Q/K/V to [B,H,S,D] — making (Batch x Heads) a contiguous batch — and then it
is exactly the stage-1b batched-attention strip: T = Batch*Heads PEs, one
2-D attention each. The output already arrives [B,H,S,D].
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
    B, H = m["batch_heads"]
    scale = float(m["scale"])
    q_s, k_s, v_s = m["inputs"]
    (o_s,) = m["outputs"]
    Sq = q_s["shape"][0] // T          # query rows per (batch,head)
    Sk = k_s["shape"][0] // T          # key rows per (batch,head)
    D = q_s["shape"][1]
    print(f"[p2-attn4d] 4-D attention  Batch={B} Heads={H}  Q:{Sq}x{D}  "
          f"K:{Sk}x{D}  scale={scale:g}  ({T}-PE strip)")

    np.random.seed(7)
    # Logical [Batch, Seq, Heads, HeadDim]; transpose to a contiguous
    # (Batch x Heads) batch before the slab distribute.
    logical = {q_s["name"]: np.random.rand(B, Sq, H, D).astype(np.float32),
               k_s["name"]: np.random.rand(B, Sk, H, D).astype(np.float32),
               v_s["name"]: np.random.rand(B, Sk, H, D).astype(np.float32)}

    with CerebrasRuntime(args.artifact, cmaddr=args.cmaddr) as rt:
        for s in m["inputs"]:
            arr = logical[s["name"]]
            bhsd = np.ascontiguousarray(arr.transpose(0, 2, 1, 3))  # [B,H,S,D]
            rows = s["shape"][0] // T
            flat = bhsd.reshape(T, rows, D)
            for t in range(T):
                slab = np.ascontiguousarray(flat[t])
                rt.h2d(s["name"], slab, 1, 1, slab.size, x=t, y=0)
        rt.launch(m["launch"])
        parts = []
        for t in range(T):
            f = rt.d2h(o_s["name"], 1, 1, Sq * D, dtype=np.float32, x=t, y=0)
            parts.append(f.reshape(Sq, D))
        O = np.stack(parts).reshape(B, H, Sq, D)

    Q = logical[q_s["name"]].transpose(0, 2, 1, 3)  # [B,H,Sq,D]
    K = logical[k_s["name"]].transpose(0, 2, 1, 3)
    V = logical[v_s["name"]].transpose(0, 2, 1, 3)
    O_ref = np.stack([attention(Q[b, h], K[b, h], V[b, h], scale)
                      for b in range(B) for h in range(H)]).reshape(B, H, Sq, D)

    max_abs = float(np.max(np.abs(O - O_ref)))
    np.testing.assert_allclose(O_ref, O, rtol=1e-3, atol=1e-4)
    print(f"[p2-attn4d] numeric parity OK (exp-via-sigmoid) — max abs error "
          f"{max_abs:.3e}")
    print(f"[p2-attn4d] SUCCESS — XERN's 01_attention (4-D attention) ran end "
          f"to end across a {T}-PE strip")
    return 0


if __name__ == "__main__":
    sys.exit(main())
