#!/usr/bin/env cs_python
"""CerebrasHLO embedding-lookup example — run + verify.

A graph exercising xern.gather, flowed the whole chain: Xern MLIR ->
--xern-to-fabric -> a 4-rectangle Fabric program -> the generic graph
composer -> WSE.
  E = gather(table, ids); P1 = E @ W1; P2 = E @ W2; Y = P1 + P2

Token ids are host-supplied as f32 (small integers, exact in f32); the
@gather kernel truncates each to a table row index.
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
    ap.add_argument("--artifact", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--cmaddr", default=None)
    args = ap.parse_args()

    m = json.loads(Path(args.manifest).read_text())
    (y_s,) = m["outputs"]

    # Distinct inputs in block-arg order: table, ids, W1, W2.
    order, spec = [], {}
    for s in m["inputs"]:
        if s["name"] not in spec:
            spec[s["name"]] = s
            order.append(s["name"])
    table_nm, ids_nm, w1_nm, w2_nm = order
    vocab = spec[table_nm]["shape"][0]

    np.random.seed(59)
    data = {nm: np.random.rand(*spec[nm]["shape"]).astype(np.float32)
            for nm in order}
    # ids: integer token indices, carried to the device as f32.
    ids = np.random.randint(0, vocab, size=spec[ids_nm]["shape"])
    data[ids_nm] = ids.astype(np.float32)
    print(f"[embedding] gather(table[{vocab},*], ids) + 2 projections: "
          f"{len(m['inputs'])} host loads, output {y_s['shape']}")

    with CerebrasRuntime(args.artifact, cmaddr=args.cmaddr) as rt:
        for s in m["inputs"]:
            arr = data[s["name"]]
            rt.h2d(s["name"], arr, 1, 1, arr.size,
                   x=s["pe"][0], y=s["pe"][1])
        rt.launch(m["launch"])
        oM, oN = y_s["shape"]
        y_flat = rt.d2h(y_s["name"], 1, 1, oM * oN, dtype=np.float32,
                        x=y_s["pe"][0], y=y_s["pe"][1])

    Y = y_flat.reshape(oM, oN)

    # Host reference.
    table, W1, W2 = data[table_nm], data[w1_nm], data[w2_nm]
    E = table[ids].astype(np.float32)
    Y_ref = (E @ W1 + E @ W2).astype(np.float32)

    max_abs = float(np.max(np.abs(Y - Y_ref)))
    np.testing.assert_allclose(Y_ref, Y, rtol=1e-3, atol=1e-4)
    print(f"[embedding] numeric parity OK — max abs error {max_abs:.3e}")
    print("[embedding] SUCCESS — xern.gather ran end to end on the fabric, "
          "from Xern MLIR")
    return 0


if __name__ == "__main__":
    sys.exit(main())
