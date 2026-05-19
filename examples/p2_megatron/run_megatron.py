#!/usr/bin/env cs_python
"""CerebrasHLO P2 megatron-FFN example — run + verify.

XERN's `examples/14_megatron_tp.xern` — a Megatron tensor-parallel FFN —
flowed the whole chain to the WSE. The dump is everything the front door has
to cope with at once:
  * shape-polymorphic — dynamic indices, bound by --index-sizes;
  * call-structured — megatron_ffn calls column_parallel / row_parallel,
    inlined away;
  * SDY-sharded — W_col / W_row are model-axis sharded, classified and
    dropped (recorded as xern.sharding_intent);
  * batched — activations are 3-D [Batch, Seq, Dim], collapsed to a 2-D
    [Batch*Seq, Dim] gemm.

It lowers to a gemm -> gelu -> gemm graph: y = gelu(x @ W_col) @ W_row.
The @gelu kernel uses the sigmoid approximation gelu(z)=z*sigmoid(1.702*z);
the host reference uses the same, a self-consistent parity check.
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "runtime"))

import numpy as np  # noqa: E402
from cerebrashlo.sdk_runtime import CerebrasRuntime  # noqa: E402


def gelu(z):
    return (z * (1.0 / (1.0 + np.exp(-1.702 * z)))).astype(np.float32)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact", required=True, help="compiled artifact dir")
    ap.add_argument("--manifest", required=True, help="emitter manifest.json")
    ap.add_argument("--cmaddr", default=None,
                    help="IP:port of a real CS system (default: simulator)")
    args = ap.parse_args()

    m = json.loads(Path(args.manifest).read_text())
    x_s, w1_s, w2_s = m["inputs"]
    (y_s,) = m["outputs"]
    M, K = x_s["shape"]          # x is [Batch*Seq, Dim]
    _, H = w1_s["shape"]
    _, N = w2_s["shape"]
    print(f"[p2-megatron] y = gelu(x[{M}x{K}] @ W_col[{K}x{H}]) @ W_row[{H}x{N}]"
          f"  (Batch*Seq rows collapsed from a 3-D [Batch,Seq,Dim] activation)")

    np.random.seed(47)
    X = np.random.rand(M, K).astype(np.float32)
    W1 = np.random.rand(K, H).astype(np.float32)
    W2 = np.random.rand(H, N).astype(np.float32)
    data = {x_s["name"]: (X, M * K), w1_s["name"]: (W1, K * H),
            w2_s["name"]: (W2, H * N)}

    with CerebrasRuntime(args.artifact, cmaddr=args.cmaddr) as rt:
        for spec in m["inputs"]:
            arr, elems = data[spec["name"]]
            rt.h2d(spec["name"], arr, 1, 1, elems,
                   x=spec["pe"][0], y=spec["pe"][1])
        rt.launch(m["launch"])
        oM, oN = y_s["shape"]
        y_flat = rt.d2h(y_s["name"], 1, 1, oM * oN, dtype=np.float32,
                        x=y_s["pe"][0], y=y_s["pe"][1])

    Y = y_flat.reshape(oM, oN)
    Y_ref = (gelu((X @ W1).astype(np.float32)) @ W2).astype(np.float32)

    max_abs = float(np.max(np.abs(Y - Y_ref)))
    np.testing.assert_allclose(Y_ref, Y, rtol=1e-3, atol=1e-4)
    print(f"[p2-megatron] numeric parity OK — max abs error {max_abs:.3e}")
    print("[p2-megatron] SUCCESS — XERN's 14_megatron_tp ran end to end on the "
          "fabric, from a real xernc dump")
    return 0


if __name__ == "__main__":
    sys.exit(main())
