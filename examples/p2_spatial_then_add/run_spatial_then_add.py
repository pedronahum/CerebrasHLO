#!/usr/bin/env cs_python
"""CerebrasHLO P2 spatial-then-add — run + verify (slice 2d).

Manifest-driven: the emitter's manifest carries per-input/output
`device_name`, `pe` coordinates, and `tiling` (cliff or snake), so the
runner can h2d/d2h each tensor without hardcoded names. Verifies
Y = A @ B + D against numpy.
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "runtime"))

import numpy as np  # noqa: E402
from cerebrashlo.sdk_runtime import CerebrasRuntime  # noqa: E402
from cerebrashlo.distribution import to_cliff  # noqa: E402


def snake(k, P):
    r, w = k // P, k % P
    return (w if r % 2 == 0 else P - 1 - w), r


def to_snake(mat, P, Mt, Nt):
    flat = np.zeros(mat.shape[0] * mat.shape[1], dtype=mat.dtype)
    for k in range(P * P):
        col, row = snake(k, P)
        slab = mat[row * Mt:(row + 1) * Mt, col * Nt:(col + 1) * Nt]
        flat[k * Mt * Nt:(k + 1) * Mt * Nt] = slab.T.ravel()
    return flat


def from_snake(flat, P, Mt, Nt, M, N):
    out = np.zeros((M, N), dtype=flat.dtype)
    for k in range(P * P):
        col, row = snake(k, P)
        slab = flat[k * Mt * Nt:(k + 1) * Mt * Nt].reshape(Nt, Mt).T
        out[row * Mt:(row + 1) * Mt, col * Nt:(col + 1) * Nt] = slab
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--cmaddr", default=None)
    args = ap.parse_args()

    m = json.loads(Path(args.manifest).read_text())
    P = m["grid"][0]
    Mt, Kt, Nt = m["tile"]["Mt"], m["tile"]["Kt"], m["tile"]["Nt"]
    M, K, N = Mt * P, Kt * P, Nt * P
    inputs = {i["name"]: i for i in m["inputs"]}
    outputs = {o["name"]: o for o in m["outputs"]}
    print(f"[spatial-then-add] M=K=N={M}  P={P}  origin={m['origin']}  "
          f"consumer={m['consumer']}")

    # Inputs g0=A, g1=B, g2=D — names come from --xern-to-fabric.
    np.random.seed(7)
    A = np.random.rand(M, K).astype(np.float32)
    B = np.random.rand(K, N).astype(np.float32)
    D = np.random.rand(M, N).astype(np.float32)
    host = {"g0": A, "g1": B, "g2": D}

    def push(rt, name):
        spec = inputs[name]
        mat = host[name]
        pe_x, pe_y = spec["pe"]
        if spec["tiling"] == "cliff":
            rt.h2d(spec["device_name"], to_cliff(mat, P, P), P, P,
                   (mat.shape[0] // P) * (mat.shape[1] // P),
                   x=pe_x, y=pe_y)
        elif spec["tiling"] == "snake":
            rt.h2d(spec["device_name"], to_snake(mat, P, Mt, Nt), 1, 1,
                   mat.size, x=pe_x, y=pe_y)
        else:
            raise ValueError(f"unsupported tiling {spec['tiling']!r}")

    def pull(rt, name):
        spec = outputs[name]
        pe_x, pe_y = spec["pe"]
        if spec["tiling"] != "snake":
            raise ValueError(f"unsupported output tiling {spec['tiling']!r}")
        flat = rt.d2h(spec["device_name"], 1, 1, M * N, dtype=np.float32,
                      x=pe_x, y=pe_y)
        return from_snake(flat, P, Mt, Nt, M, N)

    with CerebrasRuntime(args.artifact, cmaddr=args.cmaddr) as rt:
        push(rt, "g0")
        push(rt, "g1")
        push(rt, "g2")
        rt.launch(m["launch"])
        Y = pull(rt, "Y")

    Y_ref = A @ B + D
    max_abs = float(np.max(np.abs(Y - Y_ref)))
    np.testing.assert_allclose(Y_ref, Y, rtol=1e-5, atol=1e-6)
    print(f"[spatial-then-add] numeric parity OK — max abs error {max_abs:.3e}")
    print(f"[spatial-then-add] SUCCESS — emitter auto-lowered slice-2a IR -> "
          f"on-fabric composed program")
    return 0


if __name__ == "__main__":
    sys.exit(main())
