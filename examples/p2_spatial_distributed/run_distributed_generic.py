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
from cerebrashlo.precision import cast_host, round_bf16, TOLERANCE  # noqa: E402

# Per-region timing slot layout (pe_distributed.csl). 74 stamps total
# (3 per stage × 24 max stages + 2 globals), 2 u32 per stamp.
TIMER_STAMP_COUNT = 3 * 24 + 2
TIMER_U32_SLOTS = TIMER_STAMP_COUNT * 2
TIMER_STAGE_BASE = 0
TIMER_MAIN_START = 3 * 24
TIMER_UNBLOCK_AT = 3 * 24 + 1


def decode_timer(words_u32: np.ndarray) -> np.ndarray:
    """Decode the packed u32 timer buffer into one u64 stamp per index.

    Each stamp occupies 2 u32 slots: u32[2i] = lo|(mid<<16) (low 32
    bits), u32[2i+1] = hi (top 16 bits). Combine into a u64."""
    assert words_u32.dtype == np.uint32 and words_u32.size == TIMER_U32_SLOTS
    lo = words_u32[0::2].astype(np.uint64)
    hi = words_u32[1::2].astype(np.uint64)
    return lo | (hi << np.uint64(32))


def _decompose_stamps(stamps, num_stages, main_start, unblock):
    """Return (rows, summa_total, postop_total, promote_total, setup, final)
    for a single PE's stamp array. Used both by the single-PE printer and
    the per-PE variance summary."""
    rows = []
    first_ss = int(stamps[TIMER_STAGE_BASE + 0])
    setup = first_ss - main_start
    rows.append(("Setup -> stage 0", setup))
    last_pd = main_start
    summa_total = postop_total = promote_total = 0
    for k in range(num_stages):
        ss = int(stamps[TIMER_STAGE_BASE + 3 * k + 0])
        sd = int(stamps[TIMER_STAGE_BASE + 3 * k + 1])
        pd = int(stamps[TIMER_STAGE_BASE + 3 * k + 2])
        if k > 0:
            promote = ss - last_pd
            rows.append((f"Promote -> stage {k}", promote))
            promote_total += promote
        rows.append((f"SUMMA stage {k}", sd - ss))
        rows.append((f"Post-op stage {k}", pd - sd))
        summa_total += sd - ss
        postop_total += pd - sd
        last_pd = pd
    final = unblock - last_pd
    rows.append(("Final narrow + unblock", final))
    rows.append(("TOTAL", unblock - main_start))
    return rows, summa_total, postop_total, promote_total, setup, final


def print_per_pe_variance(timer_all_u32: np.ndarray, P: int, Cb: int, Rb: int,
                          num_stages: int) -> None:
    """timer_all_u32 has shape (P, P, TIMER_U32_SLOTS) — one slab per PE in
    the [Cb..Cb+P) x [Rb..Rb+P) sub-block. Compute per-PE TOTAL and the
    per-stage SUMMA distribution; flag any straggler."""
    assert timer_all_u32.shape == (P, P, TIMER_U32_SLOTS)
    totals = np.zeros((P, P), dtype=np.int64)
    summas = np.zeros((P, P, num_stages), dtype=np.int64)
    main_starts = np.zeros((P, P), dtype=np.int64)
    unblocks = np.zeros((P, P), dtype=np.int64)
    for py in range(P):  # row in d2h frame = py (y dim)
        for px in range(P):  # col in d2h frame = px (x dim)
            stamps = decode_timer(timer_all_u32[py, px])
            ms = int(stamps[TIMER_MAIN_START])
            ub = int(stamps[TIMER_UNBLOCK_AT])
            main_starts[py, px] = ms
            unblocks[py, px] = ub
            totals[py, px] = ub - ms
            for k in range(num_stages):
                ss = int(stamps[TIMER_STAGE_BASE + 3 * k + 0])
                sd = int(stamps[TIMER_STAGE_BASE + 3 * k + 1])
                summas[py, px, k] = sd - ss

    # Per-PE TOTAL distribution.
    flat = totals.reshape(-1)
    t_min, t_max = int(flat.min()), int(flat.max())
    t_med = int(np.median(flat))
    t_mean = int(np.mean(flat))
    spread = t_max - t_min
    spread_pct = 100.0 * spread / t_med if t_med > 0 else 0.0

    print()
    print(f"[timing] per-PE TOTAL (P*P={P*P} PEs)  "
          f"min={t_min}  median={t_med}  mean={t_mean}  max={t_max}  "
          f"spread={spread} ({spread_pct:.2f}%)")
    print(f"  TOTAL by PE (rows = py, cols = px; cell = kernel cycles):")
    print(f"  {'':>4}", end="")
    for px in range(P):
        print(f"  {('px=' + str(px)):>9}", end="")
    print()
    for py in range(P):
        print(f"  py={py:<1}", end="")
        for px in range(P):
            print(f"  {int(totals[py, px]):>9}", end="")
        print()

    # Per-stage SUMMA min/median/max across PEs.
    print()
    print(f"  Per-stage SUMMA across PEs (min..max  median):")
    for k in range(num_stages):
        sk = summas[:, :, k].reshape(-1)
        sk_min = int(sk.min())
        sk_max = int(sk.max())
        sk_med = int(np.median(sk))
        sk_spread = sk_max - sk_min
        # Highlight stages with wide spread (>5% of median).
        flag = "  <-- straggler" if (sk_med > 0 and 100 * sk_spread / sk_med > 5) else ""
        print(f"    stage {k:>2}: {sk_min:>7} .. {sk_max:>7}  median={sk_med:>7}  spread={sk_spread:>5}{flag}")


def print_timing(timer_u32: np.ndarray, P: int, Cb: int, Rb: int,
                 num_stages: int) -> None:
    """Pick PE (Cb, Rb)'s timer slab and print per-region decomposition."""
    # timer_u32 is shape (TIMER_U32_SLOTS,); the d2h was for one PE only.
    stamps = decode_timer(timer_u32)
    main_start = int(stamps[TIMER_MAIN_START])
    unblock = int(stamps[TIMER_UNBLOCK_AT])
    total = unblock - main_start
    if total <= 0:
        print(f"[timing] timer is empty (enable_timing=0?) — skipping decomposition")
        return

    rows, summa_total, postop_total, promote_total, setup, final = \
        _decompose_stamps(stamps, num_stages, main_start, unblock)

    print()
    print(f"[timing] per-region (PE ({Cb}, {Rb}), N={num_stages} stages)")
    print(f"  {'Region':<28} {'Cycles':>10}  {'% of total':>10}")
    print(f"  {'-'*28} {'-'*10}  {'-'*10}")
    for name, cyc in rows:
        pct = (100.0 * cyc / total) if total > 0 else 0
        marker = "  <==" if name == "TOTAL" else ""
        print(f"  {name:<28} {cyc:>10}  {pct:>9.1f}%{marker}")
    print()
    print(f"[timing] rollup  SUMMA={summa_total} ({100*summa_total/total:.1f}%)  "
          f"Post-op={postop_total} ({100*postop_total/total:.1f}%)  "
          f"Promote={promote_total} ({100*promote_total/total:.1f}%)  "
          f"Setup={setup}  Final={final}")


def pack_bf16_pairs(arr_f32: np.ndarray) -> np.ndarray:
    """Pack a (..., 2N) f32 array into (..., N) f32 view where each
    output element's bytes are 2 packed bf16 values (low 16 = even
    index, high 16 = odd). The kernel widens these back in
    widen_b_into_curr / widen_d_into_curr.

    This is the storage-bf16 wire format (kernels/probe_bf16): SDK
    requires MEMCPY_32BIT, so we send a shorter f32 array whose bytes
    are packed bf16 pairs.
    """
    flat = np.ascontiguousarray(arr_f32, dtype=np.float32).reshape(-1)
    assert flat.size % 2 == 0, "bf16 packing needs an even element count"
    rounded = round_bf16(flat)
    bits = (rounded.view(np.uint32) >> np.uint32(16)).astype(np.uint32)
    lo = bits[0::2]
    hi = bits[1::2] << np.uint32(16)
    packed = (lo | hi).view(np.float32).copy()
    return packed.reshape(arr_f32.shape[:-1] + (arr_f32.shape[-1] // 2,))


def unpack_bf16_pairs(packed_f32: np.ndarray, out_last_dim: int) -> np.ndarray:
    """Inverse of pack_bf16_pairs — widen back to f32 (lossless;
    bf16 → f32 is just shift-left-16). Used to read the bf16-packed
    "C" output the device wrote via narrow_c_to_c_out_packed."""
    flat = np.ascontiguousarray(packed_f32, dtype=np.float32).reshape(-1)
    u32 = flat.view(np.uint32)
    lo = (u32 & np.uint32(0xFFFF)).astype(np.uint32)
    hi = (u32 >> np.uint32(16)) & np.uint32(0xFFFF)
    n = flat.size * 2
    bits = np.empty(n, dtype=np.uint32)
    bits[0::2] = lo
    bits[1::2] = hi
    widened = (bits << np.uint32(16)).view(np.float32).copy()
    return widened.reshape(packed_f32.shape[:-1] + (out_last_dim,))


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
    if kind == "passthrough": return C  # trailing gemm-only stage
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


def softmax_ref(C, scale=1.0):
    """Row-wise numerically-stable softmax: y[r, j] = exp(s*(C[r,j]-max_r))
    / sum_j exp(s*(C[r,j]-max_r)). `scale` folds the attention pre-scale
    (1/sqrt(d)) into the exponent; default 1.0 = plain softmax."""
    m = C.max(axis=1, keepdims=True)
    e = np.exp(scale * (C - m))
    return e / e.sum(axis=1, keepdims=True)


# Single-stage references — kept for backward compat with the 1-stage runner.
REF = {
    "spatial_distributed_add":      lambda A, B, D: apply_op("add", A @ B, D),
    "spatial_distributed_gelu":     lambda A, B, _D: apply_op("gelu", A @ B, None),
    "spatial_distributed_mul":      lambda A, B, D: apply_op("mul", A @ B, D),
    "spatial_distributed_sub":      lambda A, B, D: apply_op("sub", A @ B, D),
    "spatial_distributed_div":      lambda A, B, D: apply_op("div", A @ B, D),
    "spatial_distributed_rmsnorm":  lambda A, B, G: rmsnorm_ref(A @ B, G),
    "spatial_distributed_softmax":  lambda A, B, _D: softmax_ref(A @ B),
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


def stack_per_stage_var(per_stage, slab_sizes, P, Q):
    """Like stack_per_stage but with VARIABLE per-stage slab sizes —
    each `per_stage[k]` is a (P, Q, slab_sizes[k]) cliff (or None for
    zero-fill slots). Returns (P, Q, sum(slab_sizes)) packed back-to-
    back. Stages with slab_sizes[k] == 0 contribute nothing."""
    total = int(sum(slab_sizes))
    if total == 0:
        return np.zeros((P, Q, 0), dtype=np.float32)
    dtype = np.float32
    for s in per_stage:
        if s is not None:
            dtype = s.dtype
            break
    out = np.zeros((P, Q, total), dtype=dtype)
    off = 0
    for k, sz in enumerate(slab_sizes):
        if sz == 0:
            continue
        cliff = per_stage[k]
        if cliff is None:
            off += sz
            continue
        for r in range(P):
            for c in range(Q):
                out[r, c, off : off + sz] = cliff[r, c]
        off += sz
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
    host_dtype = m.get("host_dtype", "f32")
    if num_stages == 1:
        A = rng.random((M, K), dtype=np.float32)
        B = rng.random((K, N), dtype=np.float32)
        D = rng.random((M, N), dtype=np.float32)
        gamma = rng.random((N,), dtype=np.float32)
        if host_dtype == "bf16":
            # Round inputs to bf16 precision (host-boundary policy
            # DESIGN.md §5.4). The kernel widens losslessly back to f32.
            A = cast_host(A, "bf16")
            B = cast_host(B, "bf16")
            D = cast_host(D, "bf16")
            gamma = cast_host(gamma, "bf16")
        by_dev = {ent["device_name"]: ent for ent in m["inputs"]}
        has_D = "D" in by_dev
        has_gamma = "gamma" in by_dev
        A_cliff = to_cliff(A, P, P)
        B_cliff = to_cliff(B, P, P)
        D_cliff = to_cliff(D, P, P)
        if host_dtype == "bf16":
            A_cliff = pack_bf16_pairs(A_cliff)
            B_cliff = pack_bf16_pairs(B_cliff)
            D_cliff = pack_bf16_pairs(D_cliff)
        a_elems = Mt * Kt // 2 if host_dtype == "bf16" else Mt * Kt
        b_elems = Kt * Nt // 2 if host_dtype == "bf16" else Kt * Nt
        d_elems = Mt * Nt // 2 if host_dtype == "bf16" else Mt * Nt
        with CerebrasRuntime(args.artifact) as rt:
            rt.h2d("A", A_cliff, P, P, a_elems, x=Cb, y=Rb)
            rt.h2d("B", B_cliff, P, P, b_elems, x=Cb, y=Rb)
            if has_D:
                rt.h2d("D", D_cliff, P, P, d_elems, x=Cb, y=Rb)
            if has_gamma:
                # Gamma is length N, sliced by column across the block.
                # PE (px, py) needs gamma[px*Nt:(px+1)*Nt] in its Nt slot.
                # Replicate across rows: build a (P, P, Nt) array.
                g_blocks = np.zeros((P, P, Nt), dtype=np.float32)
                for px in range(P):
                    for py in range(P):
                        g_blocks[py, px] = gamma[px * Nt:(px + 1) * Nt]
                if host_dtype == "bf16":
                    # Gamma stays f32 — pre_gamma in the kernel is not
                    # bf16-packed (small length-N vector replicated per row).
                    pass
                rt.h2d("gamma", g_blocks, P, P, Nt, x=Cb, y=Rb)
            rt.launch(m["launch"])
            c_elems = Mt * Nt // 2 if host_dtype == "bf16" else Mt * Nt
            flat = rt.d2h("C", P, P, c_elems, dtype=np.float32, x=Cb, y=Rb)
            if host_dtype == "bf16":
                packed = flat.reshape(P, P, c_elems)
                flat = unpack_bf16_pairs(packed, Mt * Nt).reshape(-1)
        Y = from_cliff(flat, P, P, Mt * Nt, M, N)
        if kernel not in REF:
            print(f"[dist-gen] no reference for kernel {kernel}")
            return 1
        # Select reference operand based on the kernel.
        if kernel == "spatial_distributed_rmsnorm":
            Y_ref = REF[kernel](A, B, gamma)
        elif kernel == "spatial_distributed_softmax":
            Y_ref = REF[kernel](A, B, None)
        else:
            Y_ref = REF[kernel](A, B, D)
    elif m.get("chain_mode") == 1:
        # Slice-3 shared-input multi-gemm (Q/K/V-style). The kernel name
        # is "spatial_distributed_shared_add_n<N>". A is loaded once;
        # each stage's B is stacked into B_all. Output = Σ_k A @ B_k.
        A_full = rng.random((M, K), dtype=np.float32)
        Bs = [rng.random((M, M), dtype=np.float32) for _ in range(num_stages)]
        B_all = stack_per_stage([to_cliff(B, P, P) for B in Bs],
                                P, P, Kt * Nt)
        with CerebrasRuntime(args.artifact) as rt:
            rt.h2d("A", to_cliff(A_full, P, P), P, P, Mt * Kt, x=Cb, y=Rb)
            rt.h2d("B", B_all, P, P, num_stages * Kt * Nt, x=Cb, y=Rb)
            rt.launch(m["launch"])
            flat = rt.d2h("C", P, P, Mt * Nt, dtype=np.float32, x=Cb, y=Rb)
        Y = from_cliff(flat, P, P, Mt * Nt, M, N)
        Y_ref = sum((A_full @ Bs[k] for k in range(num_stages)),
                    start=np.zeros((M, N), dtype=np.float32))
        err = float(np.max(np.abs(Y - Y_ref)))
        np.testing.assert_allclose(Y_ref, Y, rtol=1e-4, atol=1e-4)
        print(f"[dist-gen] parity OK — max abs error {err:.3e}")
        print(f"[dist-gen] SUCCESS — {kernel} (shared A, accumulating SUMMA)")
        return 0
    else:
        # Multi-stage chained-distributed. Kernel name is
        # "spatial_distributed_chain_<k0>_<k1>_..." (per-stage kinds).
        # Stages are decoded from "post_ops" in the manifest (1=add,
        # 2=gelu, 3=mul, 4=sub, 5=div, 6=rmsnorm). D_all + gamma_all
        # are emitted in the manifest's inputs when ANY stage uses
        # them; stages without a host operand get a zero-filled slot.
        post_ops = m["post_ops"]
        assert len(post_ops) == num_stages, (post_ops, num_stages)
        pre_op = m.get("pre_op", 0)  # 6 = pre-norm rmsnorm; 0 = none
        # stage_kinds: 0 = gemm + post_op (consumes a B slab), 1 = unary
        # mid-chain (just runs post_op_<i> on C_tile, no B used). Older
        # manifests without stage_kinds default to all-gemm.
        stage_kinds = m.get("stage_kinds", [0] * num_stages)
        assert len(stage_kinds) == num_stages
        # Per-stage shapes — falls back to (Kt, Nt) for square chains
        # (matches the pre-extension behavior). stage_Kts / stage_Nts
        # are emitted by the emitter from the actual per-stage gemm
        # operand shapes.
        stage_Kts = m.get("stage_Kts", [Kt] * num_stages)
        stage_Nts = m.get("stage_Nts", [Nt] * num_stages)
        assert len(stage_Kts) == num_stages
        assert len(stage_Nts) == num_stages
        # Per-stage K / N in elements. K_0 from manifest's A input shape.
        Ks = [stage_Kts[i] * P for i in range(num_stages)]
        Ns = [stage_Nts[i] * P for i in range(num_stages)]
        K_in = Ks[0]  # chain input K = stage 0's K
        N_out = Ns[-1]  # chain output N = last stage's N
        # softmax_scale: pre-scale baked into softmax post-op stages
        # (e.g., 1/sqrt(d) for scaled-dot-product attention). 1.0 is
        # plain softmax. The host runner threads this into softmax_ref.
        softmax_scale = float(m.get("softmax_scale", 1.0))
        KIND_NAMES = {0: "passthrough", 1: "add", 2: "gelu", 3: "mul",
                      4: "sub", 5: "div", 6: "rmsnorm", 7: "softmax"}
        op_names = [KIND_NAMES[k] for k in post_ops]
        prefix = f"prermsnorm -> " if pre_op == 6 else ""
        labels = [("u" if sk == 1 else "") + n
                  for sk, n in zip(stage_kinds, op_names)]
        print(f"[dist-gen] stages: {prefix}{' -> '.join(labels)}")
        print(f"[dist-gen] per-stage K: {Ks}, N: {Ns}")
        any_D = any(k in (1, 3, 4, 5) for k in post_ops)
        any_gamma = any(k == 6 for k in post_ops)

        # bf16 mode (DESIGN.md §5.4): host rounds inputs to bf16 precision
        # before h2d; output is narrowed back to bf16 for parity check.
        host_dtype = m.get("host_dtype", "f32")
        A = cast_host(rng.random((M, K_in), dtype=np.float32), host_dtype)
        # Per-stage B has shape (K_<i>, N_<i>); unary stages have no B.
        Bs = [(np.zeros((Ks[k], Ns[k]), dtype=np.float32) if stage_kinds[k] == 1
               else cast_host(rng.random((Ks[k], Ns[k]), dtype=np.float32),
                              host_dtype))
              for k in range(num_stages)]
        # Pre-norm gamma — length-K_0 vector (normalizes along the K dim
        # of A_0). Used only if pre_op == 6.
        pre_gamma = (cast_host(rng.random((K_in,), dtype=np.float32), host_dtype)
                     if pre_op == 6 else None)
        # D per stage (shape (M, N_<i>)) if the kind takes one, else a
        # zero slab (the device-side apply_post_op ignores it anyway).
        Ds = [(cast_host(rng.random((M, Ns[k]), dtype=np.float32), host_dtype)
               if pk in (1, 3, 4, 5) else np.zeros((M, Ns[k]), dtype=np.float32))
              for k, pk in enumerate(post_ops)]
        # Gamma per stage (length-N_<k>) for rmsnorm stages; zeros for the rest.
        gammas = [(cast_host(rng.random((Ns[k],), dtype=np.float32), host_dtype)
                   if pk == 6 else np.zeros((Ns[k],), dtype=np.float32))
                  for k, pk in enumerate(post_ops)]

        # Per-stage cliff-distributed slabs. Each PE owns Kt_<i>*Nt_<i>
        # elements per stage; we lay them back-to-back via the variable
        # stacker. Every stage carries a slab (unary / D-less stages
        # get zero-filled slots) so the device's per-stage B_off /
        # D_off advance lands on the right offsets.
        b_slab_sizes = [stage_Kts[k] * stage_Nts[k] for k in range(num_stages)]
        b_cliffs = [None if stage_kinds[k] == 1 else to_cliff(Bs[k], P, P)
                    for k in range(num_stages)]
        B_all = stack_per_stage_var(b_cliffs, b_slab_sizes, P, P)
        # D slab is Mt * Nt_<i> per stage. Stages that don't actually
        # use D (gelu / softmax / rmsnorm / unary) still allocate the
        # slot — zero-filled — to keep the per-stage offset model.
        d_slab_sizes = [Mt * stage_Nts[k] for k in range(num_stages)]
        if any_D:
            d_cliffs = [(to_cliff(Ds[k], P, P) if pk in (1, 3, 4, 5) else None)
                        for k, pk in enumerate(post_ops)]
            D_all = stack_per_stage_var(d_cliffs, d_slab_sizes, P, P)
        if any_gamma:
            # Per-stage gamma: each stage builds a (P, P, Nt_<k>) slab as in
            # the 1-stage rmsnorm path, then we stack N of those along
            # the per-PE axis. Each PE ends up with sum(Nt_<k>) slots.
            per_stage_g = []
            for k, g in enumerate(gammas):
                g_blocks = np.zeros((P, P, stage_Nts[k]), dtype=np.float32)
                for px in range(P):
                    for py in range(P):
                        g_blocks[py, px] = g[px * stage_Nts[k]:(px + 1) * stage_Nts[k]]
                per_stage_g.append(g_blocks)
            gamma_all = np.concatenate(per_stage_g, axis=2)

        # Storage-bf16 (DESIGN.md §5.4): the chained kernel widens
        # B/D/A at every stage start (or per outer-k for A), so the
        # host packs each PE's slab as u32-packed bf16 pairs (half
        # the f32 element count). f32 mode is unchanged.
        A_cliff = to_cliff(A, P, P)
        if host_dtype == "bf16":
            A_cliff = pack_bf16_pairs(A_cliff)
            B_all = pack_bf16_pairs(B_all)
            if any_D:
                D_all = pack_bf16_pairs(D_all)
        Kt_in = stage_Kts[0]
        a_elems = Mt * Kt_in // 2 if host_dtype == "bf16" else Mt * Kt_in
        b_total = int(sum(b_slab_sizes))
        b_elems = b_total // 2 if host_dtype == "bf16" else b_total
        d_total = int(sum(d_slab_sizes)) if any_D else 0
        d_elems = d_total // 2 if host_dtype == "bf16" else d_total
        Nt_out = stage_Nts[-1]
        # Streaming mode: the kernel was compiled with streaming:1, so
        # B_all / D_all are replaced by B_stream / D_stream (one
        # stage's slab each). Per-stage h2d between launches. Gamma /
        # pre_gamma stay resident (they're small).
        streaming_on = ("streaming:1" in m.get("cslc_params", ""))
        with CerebrasRuntime(args.artifact) as rt:
            rt.h2d("A", A_cliff, P, P, a_elems, x=Cb, y=Rb)
            if not streaming_on:
                rt.h2d("B", B_all, P, P, b_elems, x=Cb, y=Rb)
                if any_D:
                    rt.h2d("D", D_all, P, P, d_elems, x=Cb, y=Rb)
            if any_gamma:
                gamma_total = int(sum(stage_Nts))
                rt.h2d("gamma", gamma_all, P, P, gamma_total, x=Cb, y=Rb)
            if pre_op == 6:
                # Pre-norm gamma — length-K_0 vector sliced by column
                # across the block; per-PE owns Kt_0 = stage 0's Kt.
                g_blocks = np.zeros((P, P, Kt_in), dtype=np.float32)
                for px in range(P):
                    for py in range(P):
                        g_blocks[py, px] = pre_gamma[px * Kt_in:(px + 1) * Kt_in]
                rt.h2d("pre_gamma", g_blocks, P, P, Kt_in, x=Cb, y=Rb)
            if streaming_on:
                # Per-stage h2d + launch loop. The kernel's
                # finish_current_stage unblocks the cmd stream between
                # stages — each rt.launch runs ONE stage and returns.
                # Stage 0 includes the pre-op prefix (rmsnorm) plus
                # stage 0's SUMMA; subsequent stages just run their
                # SUMMA + post-op. Unary stages skip both B and D
                # h2ds but still launch to advance current_stage; D-
                # less post-ops (gelu/softmax/rmsnorm) skip the D h2d.
                for k in range(num_stages):
                    sz_k = int(b_slab_sizes[k])
                    if sz_k > 0:
                        off_k = int(sum(b_slab_sizes[:k]))
                        sz_h2d = sz_k // 2 if host_dtype == "bf16" else sz_k
                        off_h2d = off_k // 2 if host_dtype == "bf16" else off_k
                        slab = B_all[:, :, off_h2d:off_h2d + sz_h2d]
                        rt.h2d("B", slab, P, P, sz_h2d, x=Cb, y=Rb)
                    if any_D:
                        d_sz_k = int(d_slab_sizes[k])
                        if d_sz_k > 0:
                            d_off_k = int(sum(d_slab_sizes[:k]))
                            d_sz_h2d = d_sz_k // 2 if host_dtype == "bf16" else d_sz_k
                            d_off_h2d = d_off_k // 2 if host_dtype == "bf16" else d_off_k
                            d_slab = D_all[:, :, d_off_h2d:d_off_h2d + d_sz_h2d]
                            rt.h2d("D", d_slab, P, P, d_sz_h2d, x=Cb, y=Rb)
                    rt.launch(m["launch"])
            else:
                rt.launch(m["launch"])
            # Storage-bf16 narrows C_tile → C_out (Mt*Nt_out/2 packed slots)
            # on device; read half the count and unpack back to f32.
            c_per_pe = Mt * Nt_out
            c_elems = c_per_pe // 2 if host_dtype == "bf16" else c_per_pe
            flat = rt.d2h("C", P, P, c_elems, dtype=np.float32, x=Cb, y=Rb)
            if host_dtype == "bf16":
                # Reshape per-PE then unpack each PE's slab.
                packed = flat.reshape(P, P, c_elems)
                flat = unpack_bf16_pairs(packed, c_per_pe).reshape(-1)
            # Per-region timing: d2h the timer buffer from ALL P*P PEs
            # in the sub-block if the kernel was compiled with
            # enable_timing:1. We report PE (Cb, Rb)'s detailed
            # decomposition plus a per-PE variance summary across the
            # block (min/median/max + per-stage SUMMA spread).
            timing_on = ("enable_timing:1" in m.get("cslc_params", ""))
            if timing_on:
                timer_raw = rt.d2h("timer", P, P, TIMER_U32_SLOTS,
                                   dtype=np.uint32, x=Cb, y=Rb)
                _timer_all = timer_raw.reshape(P, P, TIMER_U32_SLOTS)
                _timer_pe = _timer_all[0, 0]  # PE at (px=0, py=0)
                                              # = corner of the P*P slab
        Y = from_cliff(flat, P, P, c_per_pe, M, N_out)
        if 'timing_on' in locals() and timing_on:
            print_timing(_timer_pe, P, Cb, Rb, num_stages)
            print_per_pe_variance(_timer_all, P, Cb, Rb, num_stages)
        if pre_op == 6:
            Y_ref = rmsnorm_ref(A, pre_gamma)
        else:
            Y_ref = A
        for k in range(num_stages):
            kind = op_names[k]
            # Unary stages skip the gemm — just run the op in place on
            # the prior result. Gemm stages do `prev @ B[k]` first.
            C_stage = Y_ref if stage_kinds[k] == 1 else Y_ref @ Bs[k]
            if kind == "rmsnorm":
                Y_ref = rmsnorm_ref(C_stage, gammas[k])
            elif kind == "softmax":
                Y_ref = softmax_ref(C_stage, softmax_scale)
            else:
                Y_ref = apply_op(kind, C_stage, Ds[k])

    # bf16 narrows the output to bf16 precision before the parity check
    # and uses the bf16 tolerance band (DESIGN.md §5.4).
    host_dtype_out = m.get("host_dtype", "f32")
    if host_dtype_out == "bf16":
        Y, Y_ref = round_bf16(Y), round_bf16(Y_ref)
    tol = TOLERANCE.get(host_dtype_out, dict(rtol=1e-4, atol=1e-4))
    err = float(np.max(np.abs(Y - Y_ref)))
    np.testing.assert_allclose(Y_ref, Y, **tol)
    print(f"[dist-gen] parity OK — {host_dtype_out} band, max abs error {err:.3e}")
    print(f"[dist-gen] SUCCESS — {kernel} (cliff in/out, no gather)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
