#!/usr/bin/env cs_python
"""CerebrasHLO P2 shared-input — run + verify.

A Xern program with a shared graph input — y = (A @ B) + (A @ C) — flowed the
whole chain. The front door emits a fabric.dist for A in each consuming
rectangle; the composer loads A onto both PEs, so the manifest lists input g0
twice (once per PE). The host sends the same array to each.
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
    inputs = m["inputs"]
    (y_s,) = m["outputs"]

    # One array per distinct input name; a shared input (g0 here) appears in
    # the manifest once per consuming PE but is the same host array.
    np.random.seed(43)
    data = {}
    for s in inputs:
        if s["name"] not in data:
            data[s["name"]] = np.random.rand(*s["shape"]).astype(np.float32)
    shared = [n for n in data
              if sum(1 for s in inputs if s["name"] == n) > 1]
    print(f"[p2-shared] y = (A@B) + (A@C);  shared graph input(s): "
          f"{', '.join(shared) or 'none'}")

    with CerebrasRuntime(args.artifact, cmaddr=args.cmaddr) as rt:
        for s in inputs:
            arr = data[s["name"]]
            rt.h2d(s["name"], arr, 1, 1, arr.size,
                   x=s["pe"][0], y=s["pe"][1])
        rt.launch(m["launch"])
        oM, oN = y_s["shape"]
        y_flat = rt.d2h(y_s["name"], 1, 1, oM * oN, dtype=np.float32,
                        x=y_s["pe"][0], y=y_s["pe"][1])

    Y = y_flat.reshape(oM, oN)
    A, B, C = data["g0"], data["g1"], data["g2"]
    Y_ref = ((A @ B) + (A @ C)).astype(np.float32)

    max_abs = float(np.max(np.abs(Y - Y_ref)))
    np.testing.assert_allclose(Y_ref, Y, rtol=1e-3, atol=1e-4)
    print(f"[p2-shared] numeric parity OK — max abs error {max_abs:.3e}")
    print("[p2-shared] SUCCESS — a Xern program with a shared graph input "
          "ran end to end on the fabric")
    return 0


if __name__ == "__main__":
    sys.exit(main())
