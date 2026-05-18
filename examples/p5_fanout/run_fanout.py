#!/usr/bin/env cs_python
"""CerebrasHLO — composed fan-out pipeline, run + verify.

The emitter generated this composed program from a 3-rectangle Fabric IR
whose two leaf rectangles both consume the root rectangle's result — a
one-level route DAG. The root (@gemm) on PE 0 broadcasts its result on a
single multicast color; each leaf on PE 1..K reads the same stream and
produces its own output.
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
    a_s, b_s = m["inputs"][0], m["inputs"][1]
    leaf_specs = m["inputs"][2:]
    outs = m["outputs"]
    M, K = a_s["shape"]
    _, N = b_s["shape"]

    np.random.seed(17)
    A = np.random.rand(M, K).astype(np.float32)
    B = np.random.rand(K, N).astype(np.float32)
    data = {a_s["name"]: (A, M * K), b_s["name"]: (B, K * N)}

    # Each leaf: a gemm weight (W) or an rmsnorm gamma (G).
    leaves = []  # (kind, host_array)
    branches = []
    for spec in leaf_specs:
        if spec["name"].startswith("W"):
            r, c = spec["shape"]
            w = np.random.rand(r, c).astype(np.float32)
            data[spec["name"]] = (w, r * c)
            leaves.append(("gemm", w))
            branches.append("gemm")
        else:
            d = spec["shape"][0]
            g = np.random.rand(d).astype(np.float32)
            data[spec["name"]] = (g, d)
            leaves.append(("rmsnorm", g))
            branches.append("rmsnorm")
    print(f"[fanout] gemm root -> {{{', '.join(branches)}}}")

    with CerebrasRuntime(args.artifact, cmaddr=args.cmaddr) as rt:
        for spec in m["inputs"]:
            arr, elems = data[spec["name"]]
            rt.h2d(spec["name"], arr, 1, 1, elems,
                   x=spec["pe"][0], y=spec["pe"][1])
        rt.launch(m["launch"])
        got = []
        for o in outs:
            oM, oN = o["shape"]
            flat = rt.d2h(o["name"], 1, 1, oM * oN, dtype=np.float32,
                          x=o["pe"][0], y=o["pe"][1])
            got.append(flat.reshape(oM, oN))

    # Host reference: the shared root, then each leaf.
    C = (A @ B).astype(np.float32)
    worst = 0.0
    for (kind, host), o, Y in zip(leaves, outs, got):
        if kind == "gemm":
            ref = (C @ host).astype(np.float32)
        else:
            ms = np.mean(C * C, axis=1, keepdims=True)
            ref = (C / np.sqrt(ms + 1e-5) * host[None, :]).astype(np.float32)
        np.testing.assert_allclose(ref, Y, rtol=1e-3, atol=1e-4)
        err = float(np.max(np.abs(Y - ref)))
        worst = max(worst, err)
        print(f"[fanout]   leaf {o['name']} ({kind}) parity OK "
              f"— max abs error {err:.3e}")

    print(f"[fanout] numeric parity OK — worst {worst:.3e}")
    print("[fanout] SUCCESS — fan-out composed on the fabric "
          f"(1 root broadcast to {len(leaves)} leaves)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
