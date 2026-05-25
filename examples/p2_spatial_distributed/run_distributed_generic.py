#!/usr/bin/env cs_python
"""Manifest-driven runner for slice-3 stays-distributed programs.

Reads `inputs` and `outputs` from the manifest and h2ds/d2hs each one
by `device_name` + `pe`. Verifies against a numpy reference selected
by the kernel name (spatial_distributed_<add|gelu|mul|sub|div>).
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


def from_cliff(flat, P, Q, slab_size, M, N):
    Mt, Nt = M // P, N // Q
    out = np.zeros((M, N), dtype=flat.dtype)
    for r in range(P):
        for c in range(Q):
            base = (r * Q + c) * slab_size
            slab = flat[base:base + slab_size].reshape(Nt, Mt).T
            out[r * Mt:(r + 1) * Mt, c * Nt:(c + 1) * Nt] = slab
    return out


def gelu_silu(x):
    return x * (1.0 / (1.0 + np.exp(-1.702 * x)))


# Per-stage op for slice-3 chained — apply once per stage.
def apply_op(kind: str, C: np.ndarray, D: np.ndarray) -> np.ndarray:
    if kind == "add":  return C + D
    if kind == "gelu": return gelu_silu(C)
    if kind == "mul":  return C * D
    if kind == "sub":  return C - D
    if kind == "div":  return C / D
    raise ValueError(f"unknown op kind {kind!r}")


def rmsnorm_ref(C, gamma, eps=1e-5):
    """C: [M, N]; gamma: [N]. Row-wise RMSNorm: y[r, j] = C[r, j] *
    gamma[j] / sqrt(mean(C[r, :]^2) + eps)."""
    sum_sq = (C * C).sum(axis=1, keepdims=True)
    inv_rms = 1.0 / np.sqrt(sum_sq / C.shape[1] + eps)
    return C * inv_rms * gamma[None, :]


# Single-stage references — kept for backward compat with the 1-stage runner.
REF = {
    "spatial_distributed_add":      lambda A, B, D: apply_op("add", A @ B, D),
    "spatial_distributed_gelu":     lambda A, B, _D: apply_op("gelu", A @ B, None),
    "spatial_distributed_mul":      lambda A, B, D: apply_op("mul", A @ B, D),
    "spatial_distributed_sub":      lambda A, B, D: apply_op("sub", A @ B, D),
    "spatial_distributed_div":      lambda A, B, D: apply_op("div", A @ B, D),
    "spatial_distributed_rmsnorm":  lambda A, B, G: rmsnorm_ref(A @ B, G),
}


def stack_per_stage(per_stage, P, Q, slab_size):
    """Interleave N to_cliff() outputs into a (P, Q, N*slab_size) array,
    so each PE's contiguous region is [stage0_slab, stage1_slab, ...]."""
    N = len(per_stage)
    out = np.zeros((P, Q, N * slab_size), dtype=per_stage[0].dtype)
    for r in range(P):
        for c in range(Q):
            for k, cliff in enumerate(per_stage):
                out[r, c, k * slab_size : (k + 1) * slab_size] = cliff[r, c]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact", required=True)
    ap.add_argument("--manifest", required=True)
    args = ap.parse_args()

    m = json.loads(Path(args.manifest).read_text())
    P = m["P"]
    Mt, Kt, Nt = m["Mt"], m["Kt"], m["Nt"]
    M, K, N = Mt * P, Kt * P, Nt * P
    Cb, Rb = m["origin"]
    kernel = m["kernel"]
    num_stages = m.get("num_stages", 1)
    print(f"[dist-gen] kernel={kernel} P={P} M=K=N={M} N_stages={num_stages}")

    rng = np.random.default_rng(0)
    if num_stages == 1:
        A = rng.random((M, K), dtype=np.float32)
        B = rng.random((K, N), dtype=np.float32)
        D = rng.random((M, N), dtype=np.float32)
        gamma = rng.random((N,), dtype=np.float32)
        by_dev = {ent["device_name"]: ent for ent in m["inputs"]}
        has_D = "D" in by_dev
        has_gamma = "gamma" in by_dev
        with CerebrasRuntime(args.artifact) as rt:
            rt.h2d("A", to_cliff(A, P, P), P, P, Mt * Kt, x=Cb, y=Rb)
            rt.h2d("B", to_cliff(B, P, P), P, P, Kt * Nt, x=Cb, y=Rb)
            if has_D:
                rt.h2d("D", to_cliff(D, P, P), P, P, Mt * Nt, x=Cb, y=Rb)
            if has_gamma:
                # Gamma is length N, sliced by column across the block.
                # PE (px, py) needs gamma[px*Nt:(px+1)*Nt] in its Nt slot.
                # Replicate across rows: build a (P, P, Nt) array.
                g_blocks = np.zeros((P, P, Nt), dtype=np.float32)
                for px in range(P):
                    for py in range(P):
                        g_blocks[py, px] = gamma[px * Nt:(px + 1) * Nt]
                rt.h2d("gamma", g_blocks, P, P, Nt, x=Cb, y=Rb)
            rt.launch(m["launch"])
            flat = rt.d2h("C", P, P, Mt * Nt, dtype=np.float32, x=Cb, y=Rb)
        Y = from_cliff(flat, P, P, Mt * Nt, M, N)
        if kernel not in REF:
            print(f"[dist-gen] no reference for kernel {kernel}")
            return 1
        # Select reference operand based on the kernel.
        if kernel == "spatial_distributed_rmsnorm":
            Y_ref = REF[kernel](A, B, gamma)
        else:
            Y_ref = REF[kernel](A, B, D)
    else:
        # Multi-stage chained-distributed. Kernel name is
        # "spatial_distributed_chain_<kind>"; all stages share <kind>.
        prefix = "spatial_distributed_chain_"
        assert kernel.startswith(prefix), kernel
        op_kind = kernel[len(prefix):]
        has_D = op_kind != "gelu"
        A = rng.random((M, K), dtype=np.float32)
        Bs = [rng.random((M, M), dtype=np.float32) for _ in range(num_stages)]
        Ds = ([rng.random((M, M), dtype=np.float32) for _ in range(num_stages)]
              if has_D else [None] * num_stages)
        B_all = stack_per_stage([to_cliff(B, P, P) for B in Bs],
                                P, P, Kt * Nt)
        if has_D:
            D_all = stack_per_stage([to_cliff(D, P, P) for D in Ds],
                                    P, P, Mt * Nt)
        with CerebrasRuntime(args.artifact) as rt:
            rt.h2d("A", to_cliff(A, P, P), P, P, Mt * Kt, x=Cb, y=Rb)
            rt.h2d("B", B_all, P, P, num_stages * Kt * Nt, x=Cb, y=Rb)
            if has_D:
                rt.h2d("D", D_all, P, P, num_stages * Mt * Nt, x=Cb, y=Rb)
            rt.launch(m["launch"])
            flat = rt.d2h("C", P, P, Mt * Nt, dtype=np.float32, x=Cb, y=Rb)
        Y = from_cliff(flat, P, P, Mt * Nt, M, N)
        Y_ref = A
        for k in range(num_stages):
            Y_ref = apply_op(op_kind, Y_ref @ Bs[k], Ds[k])

    err = float(np.max(np.abs(Y - Y_ref)))
    np.testing.assert_allclose(Y_ref, Y, rtol=1e-4, atol=1e-4)
    print(f"[dist-gen] parity OK — max abs error {err:.3e}")
    print(f"[dist-gen] SUCCESS — {kernel} (cliff in/out, no gather)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
