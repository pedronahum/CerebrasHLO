# LLaMA-shape FFN probes (slice-3 distributed)

Shape probes for the slice-3 substrate. Two regimes documented here:

1. **At P=4 (old default kGridCap=8 ceiling)** — even with B+D streaming,
   per-PE per-stage widened scratches (`B_curr`, `D_curr`, …) cap the
   per-PE budget. The bottleneck is `max(Kt_i × Nt_i)` per stage, not
   chain length.
2. **At P=16 (new kGridCap=16 after `bench/p_sweep_distributed.sh`
   validated SDK c2d_subrect scales)** — splitting work across 4× more
   PEs drops per-stage per-PE work by 16× in the square case. Shapes
   that previously overflowed now fit cleanly.

## What the kGridCap bump unlocked

| Shape (M, D, 4D) | P=4 | P=8 | P=16 |
|---|:---:|:---:|:---:|
| 64, 64, 256 (`ffn_nonsq`) | ✅ | — | — |
| 64, 128, 256 | ✅ | — | — |
| 128, 128, 512 | — | ✅ | ✅ |
| 64, 128, 512 | ❌ overflow | — | ✅ NEW |
| 128, 256, 1024 | ❌ | ❌ overflow | ✅ NEW |
| 64, 256, 1024 | ❌ | — | — |

At P=16 the **largest FFN that compiles** is M=128 D=256 4D=1024 — about
8× the per-PE work density vs the P=4 baseline (`ffn_nonsq`). Above that
we hit the per-PE scratch ceiling again, the same way streaming hit it
at P=4 — the substrate scales square in P, but D pushes per-PE
proportionally.

For LLaMA-7B (D=4096, 4D=11008) we'd need P ≈ 32-64 plus a tiling step
inside each PE — out of reach of the simulator but the kernel itself is
unchanged: only kGridCap (and possibly D_ALL_LEN / B_ALL_LEN max
defaults) need bumping.

## P-sweep cycles (standalone SUMMA + per-PE add)

From `bench/p_sweep_distributed.sh`:

| P | Mt | M=K=N | PEs | Cycles | Parity |
|---:|---:|---:|---:|---:|---:|
| 4 | 4 | 16 | 16 | 10,998 | 9.5e-7 |
| 8 | 4 | 32 | 64 | 17,149 | 1.9e-6 |
| 8 | 8 | 64 | 64 | 58,890 | 5.7e-6 |
| 16 | 2 | 32 | 256 | 13,941 | 1.9e-6 |
| 16 | 4 | 64 | 256 | 37,134 | 5.7e-6 |
| 16 | 8 | 128 | 256 | 138,839 | 7.6e-6 |

Key data points:
* **M=64**: P=8 → P=16 = 58,890 → 37,134 = **1.59× speedup** from 4× more PEs.
* **Same Mt across P** (constant per-PE work): going P=4 → P=16 means 16×
  more total work but only 3.4× more cycles — 4.7× efficiency.
* The per-PE @fmacs is the same; only the broadcast hops grow with P (each
  SUMMA step takes O(P) cycles). Spatial parallelism saturates around the
  M ÷ P ≥ 8 boundary; below that broadcast overhead dominates.

## Files

### P=4 baseline (compile + run validated)
| File | Status |
|---|---|
| `ffn_M64_D128_H256_bf16.xern.mlir` | ✅ compiles, runs |
| `ffn_M128_D128_H512_bf16.xern.mlir` | ✅ compiles |
| `ffn_M128_D128_H512_f32.xern.mlir` | ✅ compiles |

### P=16 unlock
| File | Status |
|---|---|
| `ffn_M64_D128_H512_bf16.xern.mlir` | ✅ **runs at P=16** — 634,721 cycles (was OVERFLOW at P=4) |
| `ffn_M128_D256_H1024_bf16.xern.mlir` | ✅ compiles at P=16 (was OVERFLOW at P=8) |

For context: `ffn_nonsq` (M=64 D=64 4D=256, P=4, bf16) ran in 904k
cycles. The new `ffn_M64_D128_H512` shape has 4× the parameter weight
(D=128 vs 64, 4D=512 vs 256, so 4× the total flops) and runs in 70%
of the cycles — the spatial dividend pays out at the larger P.

Run via:
```
build/bin/cerebras-hlo-opt --xern-to-fabric="gemm-grid=16" \
  examples/p2_llama_ffn/ffn_M64_D128_H512_bf16.xern.mlir -o /tmp/x.fabric.mlir
build/bin/cerebras-hlo-translate --prefer-distributed /tmp/x.fabric.mlir \
  -o examples/p2_llama_ffn/csl_M64_D128_H512_bf16_P16
```

`bench/p_sweep_distributed.sh` validates the SUMMA-only standalone path
at any P (no on-fabric routing); the slice-3 emitter does the FFN
end-to-end with the per-stage post-op.
