#!/usr/bin/env cs_python
"""CerebrasHLO — 2-D on-fabric block relayout, run + verify.

X is a [64,64] tensor block-distributed `shard [4,4]` — a 16x16 block on each
of the 16 PEs of a 4x4 tile. The `fabric.relayout` gathers all 16 blocks onto
PE(0,0) entirely over the fabric: the P*P PEs are chained in boustrophedon
(snake) order, each forwarding its accumulated blocks to the previous snake
position. The host scatters block k of X to snake PE k and reads the whole
tensor back from PE(0,0); the device routing does the gather.
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "runtime"))

import numpy as np  # noqa: E402
from cerebrashlo.sdk_runtime import CerebrasRuntime  # noqa: E402


def snake(k, P):
    """Snake position k -> (col, row): even rows left-to-right, odd reversed."""
    r, w = k // P, k % P
    return (w if r % 2 == 0 else P - 1 - w), r


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact", required=True, help="compiled artifact dir")
    ap.add_argument("--manifest", required=True, help="emitter manifest.json")
    ap.add_argument("--cmaddr", default=None,
                    help="IP:port of a real CS system (default: simulator)")
    args = ap.parse_args()

    m = json.loads(Path(args.manifest).read_text())
    P = m["grid"]
    x_s = m["inputs"][0]
    M, N = x_s["shape"]
    mp, npc = M // P, N // P
    print(f"[p2-blockrelayout] gather X[{M}x{N}] from a {P}x{P} block tile "
          f"({mp}x{npc} per PE) onto PE(0,0)")

    np.random.seed(11)
    X = np.random.rand(M, N).astype(np.float32)

    with CerebrasRuntime(args.artifact, cmaddr=args.cmaddr) as rt:
        # scatter: snake PE k holds block k.
        for k in range(P * P):
            col, row = snake(k, P)
            block = np.ascontiguousarray(
                X[row * mp:(row + 1) * mp, col * npc:(col + 1) * npc])
            rt.h2d(x_s["name"], block, 1, 1, block.size, x=col, y=row)
        rt.launch(m["launch"])
        # PE(0,0) ends with every block, concatenated in snake order.
        flat = rt.d2h(x_s["name"], 1, 1, M * N, dtype=np.float32, x=0, y=0)

    Y = np.zeros((M, N), dtype=np.float32)
    for k in range(P * P):
        col, row = snake(k, P)
        Y[row * mp:(row + 1) * mp, col * npc:(col + 1) * npc] = \
            flat[k * mp * npc:(k + 1) * mp * npc].reshape(mp, npc)

    max_abs = float(np.max(np.abs(Y - X)))
    np.testing.assert_allclose(X, Y, rtol=1e-6, atol=1e-6)
    print(f"[p2-blockrelayout] numeric parity OK — max abs error {max_abs:.3e}")
    print(f"[p2-blockrelayout] SUCCESS — a {P}x{P} block tile gathered "
          f"on-fabric onto one PE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
