#!/usr/bin/env cs_python
"""CerebrasHLO — composed heterogeneous pipeline, run + verify.

The emitter generated this composed program from a 3-rectangle Fabric IR:
@gemm -> @rmsnorm -> @gemm. Each stage takes the streamed intermediate plus
one host parameter (a gemm weight W<i> or an rmsnorm gamma G<i>); the emitter
threads the tensor width through the stages. This runner reads the stage
chain from the manifest input names (W -> gemm, G -> rmsnorm).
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
    rest = m["inputs"][2:]
    (y_s,) = m["outputs"]
    M, K = a_s["shape"]
    _, N = b_s["shape"]

    np.random.seed(13)
    A = np.random.rand(M, K).astype(np.float32)
    B = np.random.rand(K, N).astype(np.float32)
    data = {a_s["name"]: (A, M * K), b_s["name"]: (B, K * N)}

    # Each non-first stage: a gemm weight (W) or an rmsnorm gamma (G).
    stages = []  # (kind, host_array)
    chain = ["gemm"]
    for spec in rest:
        if spec["name"].startswith("W"):
            r, c = spec["shape"]
            w = np.random.rand(r, c).astype(np.float32)
            data[spec["name"]] = (w, r * c)
            stages.append(("gemm", w))
            chain.append("gemm")
        else:
            d = spec["shape"][0]
            g = np.random.rand(d).astype(np.float32)
            data[spec["name"]] = (g, d)
            stages.append(("rmsnorm", g))
            chain.append("rmsnorm")
    print(f"[hetero] pipeline: {' -> '.join(chain)}")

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

    # Host reference: thread the same chain.
    X = (A @ B).astype(np.float32)
    for kind, host in stages:
        if kind == "gemm":
            X = (X @ host).astype(np.float32)
        else:
            ms = np.mean(X * X, axis=1, keepdims=True)
            X = (X / np.sqrt(ms + 1e-5) * host[None, :]).astype(np.float32)
    Y_ref = X

    max_abs = float(np.max(np.abs(Y - Y_ref)))
    np.testing.assert_allclose(Y_ref, Y, rtol=1e-3, atol=1e-4)
    print(f"[hetero] numeric parity OK — max abs error {max_abs:.3e}")
    print("[hetero] SUCCESS — heterogeneous pipeline composed on the fabric, "
          f"width threaded {N} -> {oN}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
