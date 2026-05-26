# LLaMA-shape FFN ceiling probes

Shape probes for the slice-3 substrate with per-stage B+D streaming.
Goal: find the largest expand-project FFN that fits per-PE SRAM
now that B_all and D_all are no longer resident.

## Findings

The streaming MVP saves resident-weight SRAM (B_all → B_stream,
D_all → D_stream) but does **not** change the per-PE per-stage
scratch buffers — `B_curr`, `D_curr`, `A_widened`, `C_tile`,
`C_out`. Those are sized by per-PE per-stage shape and are the
dominant SRAM consumer at LLaMA-style ratios.

**Empirical ceiling** at P=4, bf16+A+C+Bbuf+streaming:
`per-PE max(Kt_i × Nt_i)` ≤ ~2048 fits; ≥ 4096 overflows.

| Shape (M, D, 4D) | P | Per-PE Kt_max×Nt_max | Compiles? |
|---|---:|---:|:---:|
| 64, 64, 256 (`ffn_nonsq`) | 4 | 1024 (4 KB) | ✅ |
| 64, 128, 256 | 4 | 2048 (8 KB) | ✅ |
| 128, 128, 512 | 8 | 1024 (4 KB) | ✅ |
| 128, 128, 512 (f32) | 8 | 1024 (4 KB) | ✅ |
| 64, 128, 512 | 4 | 4096 (16 KB) | ❌ overflow |
| 64, 256, 1024 | 4 | 16384 (64 KB) | ❌ overflow |
| 128, 256, 1024 | 8 | 4096 (16 KB) | ❌ overflow |

So streaming gives **2-4× shape headroom on D** at the same fabric
P, but NOT enough for LLaMA-7B (D=4096) which would need
per-PE Kt_max × Nt_max ≈ 11008 × 4096 / P² ≈ 700k at P=8 — over
4000× the per-PE budget.

## What streaming does NOT solve

The B_curr / D_curr widened scratches (bf16 mode) are sized to
`max(Kt_i × Nt_i)` and `Mt × Nt_max` respectively. These grow with
per-PE per-stage shape regardless of chain length. Streaming only
helps with the resident weights (B_all / D_all) which scale with
*chain length*.

The proper LLaMA-7B path needs **bigger P** (more PEs sharing
per-stage work — kGridCap=8 today, need 128+). That's the next
unlock, and it's primarily an SDK c2d_subrect validation exercise
(the kernel + emitter generalize trivially; the question is whether
the SDK's collectives work at P=16, 32, 64, 128 and whether the
simulator can handle that fabric size).

## Files

| File | Status |
|---|---|
| `ffn_M64_D128_H256_bf16.xern.mlir` | ✅ compiles, runs (sim slow) |
| `ffn_M128_D128_H512_bf16.xern.mlir` | ✅ compiles |
| `ffn_M128_D128_H512_f32.xern.mlir` | ✅ compiles |
