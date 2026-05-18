#!/usr/bin/env cs_python
"""CerebrasHLO — on-fabric relayout (gather), run + verify.

A `fabric.relayout` re-shards X[M,N] from the row-sharded `[T,1]` layout to
the unsharded `[]` layout. The host distributes X slab by slab across the
T-PE strip; the device gathers the slabs onto PE 0 entirely over the fabric
(each PE appends the eastern slabs after its own and forwards them west);
the host reads the whole tensor back from PE 0. The result must equal the
original X — the relayout is a pure on-fabric re-shard.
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
    T = m["tiles"]
    (in_s,) = m["inputs"]
    (out_s,) = m["outputs"]
    name = in_s["name"]
    M, N = in_s["shape"]
    print(f"[relayout] gather X[{M},{N}]: shard [{T},1] -> [] "
          f"({M // T} rows/PE chained onto PE 0)")

    np.random.seed(37)
    X = np.random.rand(M, N).astype(np.float32)

    with CerebrasRuntime(args.artifact, cmaddr=args.cmaddr) as rt:
        mt = M // T
        for r in range(T):
            slab = np.ascontiguousarray(X[r * mt:(r + 1) * mt])
            rt.h2d(name, slab, 1, 1, slab.size, x=r, y=0)
        rt.launch(m["launch"])
        flat = rt.d2h(out_s["name"], 1, 1, M * N, dtype=np.float32,
                      x=out_s["pe"][0], y=out_s["pe"][1])

    Y = flat.reshape(M, N)
    max_abs = float(np.max(np.abs(Y - X)))
    np.testing.assert_allclose(X, Y, rtol=0.0, atol=0.0)
    print(f"[relayout] numeric parity OK — max abs error {max_abs:.3e}")
    print(f"[relayout] SUCCESS — a [{T},1] -> [] re-shard ran on-fabric")
    return 0


if __name__ == "__main__":
    sys.exit(main())
