#!/usr/bin/env cs_python
"""CerebrasHLO P2 bf16 FFN block — run + verify.

A transformer FFN block, y = gelu(x @ W1) @ W2, with bf16 tensors. Per
DESIGN §5.4: bf16 is a host-boundary dtype — the host rounds inputs to bf16
precision and narrows the bf16 output; the device computes in f32 throughout
(bf16 widened, lossless). The manifest records the per-tensor dtype; this
runner reads it and applies the §5.4 precision policy with the bf16 band.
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
    M, K = x_s["shape"]
    _, H = w1_s["shape"]
    _, N = w2_s["shape"]
    print(f"[p2-ffn-bf16] y = gelu(x[{M}x{K}] @ W1) @ W2  "
          f"(inputs {x_s['dtype']}, device {m['device_dtype']})")

    np.random.seed(53)
    # Round inputs to their host dtype (bf16 -> rounded f32) per §5.4.
    X = cast_host(np.random.rand(M, K), x_s["dtype"])
    W1 = cast_host(np.random.rand(K, H), w1_s["dtype"])
    W2 = cast_host(np.random.rand(H, N), w2_s["dtype"])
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

    # Narrow both to the output host dtype, then compare in its tolerance band.
    if y_s["dtype"] == "bf16":
        Y, Y_ref = round_bf16(Y), round_bf16(Y_ref)
    tol = TOLERANCE[y_s["dtype"]]
    max_abs = float(np.max(np.abs(Y - Y_ref)))
    np.testing.assert_allclose(Y_ref, Y, **tol)
    print(f"[p2-ffn-bf16] numeric parity OK — {y_s['dtype']} band, "
          f"max abs error {max_abs:.3e}")
    print("[p2-ffn-bf16] SUCCESS — a bf16 FFN block ran end to end on the "
          "fabric, from Xern MLIR")
    return 0


if __name__ == "__main__":
    sys.exit(main())
