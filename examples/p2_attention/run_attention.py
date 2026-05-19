#!/usr/bin/env cs_python
"""CerebrasHLO P2 xat-attention example — run + verify.

XERN's examples/44_attention_smoke.xern flowed the whole chain to the WSE.
A real attention dump does not carry a single attention op: XERN's
`xat-decompose` pass runs before the interception point, so attention arrives
as the `xat` dialect — `xat.quantize` (KV-cache quantize), then a
`xat.qk_contract -> xat.softmax_reduce -> xat.sv_contract` triple.

The front door folds `xat.quantize` to identity (the device is f32) and fuses
the triple into the @attention kernel, carrying the QK^T `scale`. With
BatchHeads bound to 1 (via --index-sizes), the 3-D [BatchHeads,Seq,HeadDim]
tensors collapse to plain 2-D attention.

The device computes softmax's exp as 1/sig(-y)-1 (CSL <math> has sigmoid, not
exp); the host reference below uses a stable softmax, hence the wider band.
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
    scale = float(m["scale"])  # the QK^T scale the kernel baked in
    print(f"[p2-attn] attention  Q:{Tq}x{D}  K:{Tk}x{D}  V:{Tk}x{D}  "
          f"scale={scale:g}  (from a xat.qk/softmax/sv triple)")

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

    # Host reference: stable softmax attention, with the kernel's scale.
    S = (Q @ K.T) * scale
    S = S - S.max(axis=1, keepdims=True)
    P = np.exp(S)
    P = P / P.sum(axis=1, keepdims=True)
    O_ref = (P @ V).astype(np.float32)

    max_abs = float(np.max(np.abs(O - O_ref)))
    np.testing.assert_allclose(O_ref, O, rtol=1e-3, atol=1e-4)
    print(f"[p2-attn] numeric parity OK (exp-via-sigmoid) — max abs error "
          f"{max_abs:.3e}")
    print("[p2-attn] SUCCESS — a xat attention dump ran end to end on the "
          "fabric, from Xern MLIR")
    return 0


if __name__ == "__main__":
    sys.exit(main())
