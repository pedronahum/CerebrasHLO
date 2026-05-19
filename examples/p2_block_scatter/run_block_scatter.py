#!/usr/bin/env cs_python
"""CerebrasHLO — 2-D on-fabric block scatter, run + verify.

X is a [64,64] tensor resident on PE(0,0). The `fabric.relayout` re-shards it
to `shard [4,4]` — a 16x16 block on each of the 16 PEs of a 4x4 tile —
entirely over the fabric: PE(0,0) streams the blocks along a boustrophedon
(snake) chain, each PE keeping its own block and forwarding the rest. The
host loads X onto PE(0,0) in snake-block order and reads each PE's block
back; the device routing does the scatter.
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
    print(f"[p2-blockscatter] scatter X[{M}x{N}] from PE(0,0) onto a {P}x{P} "
          f"block tile ({mp}x{npc} per PE)")

    np.random.seed(13)
    X = np.random.rand(M, N).astype(np.float32)

    # PE(0,0) is loaded with the blocks concatenated in snake order.
    feed = np.concatenate([
        X[r * mp:(r + 1) * mp, c * npc:(c + 1) * npc].reshape(-1)
        for c, r in (snake(k, P) for k in range(P * P))
    ]).astype(np.float32)

    with CerebrasRuntime(args.artifact, cmaddr=args.cmaddr) as rt:
        rt.h2d(x_s["name"], feed, 1, 1, feed.size, x=0, y=0)
        rt.launch(m["launch"])
        Y = np.zeros((M, N), dtype=np.float32)
        for k in range(P * P):
            col, row = snake(k, P)
            blk = rt.d2h(x_s["name"], 1, 1, mp * npc, dtype=np.float32,
                         x=col, y=row)
            Y[row * mp:(row + 1) * mp, col * npc:(col + 1) * npc] = \
                blk.reshape(mp, npc)

    max_abs = float(np.max(np.abs(Y - X)))
    np.testing.assert_allclose(X, Y, rtol=1e-6, atol=1e-6)
    print(f"[p2-blockscatter] numeric parity OK — max abs error {max_abs:.3e}")
    print(f"[p2-blockscatter] SUCCESS — a tensor scattered on-fabric from one "
          f"PE onto a {P}x{P} block tile")
    return 0


if __name__ == "__main__":
    sys.exit(main())
