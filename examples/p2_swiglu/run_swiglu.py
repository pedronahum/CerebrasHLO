#!/usr/bin/env cs_python
"""CerebrasHLO P2 SwiGLU example — run + verify.

XERN's examples/43_fused_swiglu_smoke.xern flowed the whole chain to the WSE.
The dump carries `xat.fused_swiglu` (XERN's `xat` transformer dialect) — a
fused SwiGLU feed-forward. The front door lowers it to the @swiglu kernel:

  Y = (silu(X @ W_gate) * (X @ W_up)) @ W_down,   silu(z) = z * sigmoid(z)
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
    x_s, wg_s, wu_s, wd_s = m["inputs"]
    (y_s,) = m["outputs"]
    B, H = x_s["shape"]
    _, I = wg_s["shape"]
    _, Hout = wd_s["shape"]
    print(f"[p2-swiglu] Y = (silu(X[{B}x{H}] @ Wg[{H}x{I}]) * "
          f"(X @ Wu[{H}x{I}])) @ Wd[{I}x{Hout}]")

    np.random.seed(67)
    X = np.random.rand(B, H).astype(np.float32)
    Wg = np.random.rand(H, I).astype(np.float32)
    Wu = np.random.rand(H, I).astype(np.float32)
    Wd = np.random.rand(I, Hout).astype(np.float32)
    data = {x_s["name"]: (X, B * H), wg_s["name"]: (Wg, H * I),
            wu_s["name"]: (Wu, H * I), wd_s["name"]: (Wd, I * Hout)}

    with CerebrasRuntime(args.artifact, cmaddr=args.cmaddr) as rt:
        for spec in m["inputs"]:
            arr, elems = data[spec["name"]]
            rt.h2d(spec["name"], arr, 1, 1, elems)
        rt.launch(m["launch"])
        y_flat = rt.d2h(y_s["name"], 1, 1, B * Hout, dtype=np.float32)

    Y = y_flat.reshape(B, Hout)

    gate = (X @ Wg).astype(np.float32)
    up = (X @ Wu).astype(np.float32)
    silu = gate * (1.0 / (1.0 + np.exp(-gate)))
    Y_ref = ((silu * up) @ Wd).astype(np.float32)

    max_abs = float(np.max(np.abs(Y - Y_ref)))
    np.testing.assert_allclose(Y_ref, Y, rtol=1e-3, atol=1e-4)
    print(f"[p2-swiglu] numeric parity OK — max abs error {max_abs:.3e}")
    print("[p2-swiglu] SUCCESS — a xat.fused_swiglu dump ran end to end on "
          "the fabric, from Xern MLIR")
    return 0


if __name__ == "__main__":
    sys.exit(main())
