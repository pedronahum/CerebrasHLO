#!/usr/bin/env cs_python
"""CerebrasHLO P2 kernel-composition example — run + verify.

A feed-forward block, y = gelu(x @ W1) @ W2, written in XERN as a *composite*
kernel: ffn() calls proj_in() and proj_out(). The dump therefore carries
`xern.call` ops. The front door inlines them — the callee bodies are spliced
in — flattening the composite to one gemm -> gelu -> gemm graph, which then
flows the usual chain to the WSE.

The @gelu kernel uses the sigmoid approximation gelu(z) = z*sigmoid(1.702*z)
(CSL <math> has sig but no exp/tanh); the host reference uses the same
approximation, so this is a self-consistent parity check.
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
    M, K = x_s["shape"]
    _, H = w1_s["shape"]
    _, N = w2_s["shape"]
    print(f"[p2-call] y = gelu(x[{M}x{K}] @ W1[{K}x{H}]) @ W2[{H}x{N}]  "
          f"(ffn() composed from proj_in()/proj_out() via xern.call)")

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
    print(f"[p2-call] numeric parity OK — max abs error {max_abs:.3e}")
    print("[p2-call] SUCCESS — a composite kernel (xern.call) ran end to end "
          "on the fabric, from Xern MLIR")
    return 0


if __name__ == "__main__":
    sys.exit(main())
