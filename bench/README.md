# CerebrasHLO benchmark harness

`bench/bench.sh` runs each kernel example through its full pipeline
(Fabric IR → CSL → `cslc` → WSE simulator) and captures the simulator's
**cycle count** from `sim_stats.json` — the metric for DESIGN.md §12's C.

```sh
./bench/bench.sh
```

It writes `bench/results/summary.csv` and a per-kernel `*.sim_stats.json`
snapshot.

## Results (WSE-3 simulator)

| Kernel | Cycles | Sim. tiles | Fabric |
|---|---:|---:|---|
| `gemm_single_pe` (16×16) | 130,131 | 14 | 8×3 |
| `gemm_spatial_16pe` (56×56 SUMMA) | 91,158 | 44 | 11×6 |
| `attention_single_pe` (16×16) | 318,330 | 14 | 8×3 |
| `attention_spatial_16pe` (64×32, row-parallel) | 582,040 | 44 | 11×6 |
| `flash_attention_16pe` (64×32, on-fabric two-pass) | 894,645 | 44 | 11×6 |
| `rmsnorm_single_pe` (16×32) | 61,679 | 14 | 8×3 |
| `pipeline_gemm_rmsnorm` (16×16, composed) | 43,221 | 17 | 11×3 |
| `pipeline_attention_rmsnorm` (16×16×32, composed) | 161,008 | 17 | 11×3 |

The composer's kernel bodies were scalar triple-loops; rewriting them to DSD
tensor-engine ops sped up the composed pipelines markedly:

- `pipeline_gemm_rmsnorm`: **144,029 → 43,221** cycles (**3.3×**) — the gemm
  contraction is a chain of whole-row `@fmacs`.
- `pipeline_attention_rmsnorm`: **589,192 → 161,008** cycles (**3.7×**) — the
  QKᵀ scores and the P·V product are `@fmacs` chains; the row max and the
  softmax `exp` (via `1/sig(-y)-1`) stay scalar.

The gap widens with the tensor width.

## Slice-3 stays-distributed (DESIGN.md §17.5)

The slice-3 emitter lowers a slice-2-shaped composed graph to ONE PxP
sub-block where every stage stays cliff-sharded — no per-stage gather,
scatter, or inter-block route. `bench/results/slice3.csv` is the
curated table; refresh with `bash bench/slice3.sh`. M=K=N=64 P=4:

| Case | slice-2 cycles | slice-3 cycles | Speedup |
|---|---:|---:|---:|
| `gemm_add` | 359,873 (2d) | 130,019 | **2.77×** |
| `gemm_gelu` | 766,698 (2d) | 141,649 | **5.41×** |
| `gemm_rmsnorm` | 525,898 (2d) | 140,466 | **3.74×** |
| `chain_add_add` (2-stage) | 458,869 (2b.3) | 212,382 | **2.16×** |

And the slice-3-only cases (no slice-2 equivalent) — five-op transformer
sub-blocks fused into a single dispatch:

| Case | Cycles | Stages | Note |
|---|---:|---:|---|
| `gemm_softmax` | 162,303 | 1 | two-phase mpi_x reduce (max + sum-of-exp) |
| `attention_fused` | 249,089 | 2 | softmax(Q@Kᵀ)·V + R |
| `prenorm_ffn` | 244,540 | 2 | rmsnorm(X)·W1 → gelu → ·W2 + R |
| `prenorm_attention` | 264,012 | 2 | softmax(rmsnorm(X)·Kᵀ)·V + R |
| `transformer_block` | 468,603 | 5* | full pre-norm attn + pre-norm FFN, ONE dispatch |
| `attention_scaled` | 249,600 | 2 | attention with 1/√d softmax pre-scale |
| `two_layer_block` | 895,775 | 11* | TWO transformer blocks stacked into ONE dispatch |

(*) `transformer_block` runs five chain stages including a mid-chain
unary rmsnorm between the attention output and the FFN's pre-norm:
`prermsnorm → softmax → add → urmsnorm → gelu → add` (six fused ops).

`attention_fused` at 249k cycles is **~1.7× faster** than running its
constituents standalone (2× gemm @ 130k + softmax @ 162k = 422k, before
counting the inter-stage gather/scatter slice-2 would need). Pre-norm
costs only ~6% (264k − 249k = 15k) on top of plain attention fusion.
The fused `transformer_block` at 468k cycles is ~8% faster than running
pre-norm-attention + pre-norm-FFN as two dispatches (264k + 244k = 508k)
— the mid-chain unary keeps the residual cliff-sharded across the
attention→FFN boundary. Stacking two blocks (`two_layer_block`) costs
**1.91× one block** (895k vs 468k) — only 4% overhead from the
inter-block unary rmsnorm, so depth scales nearly linearly in cycles.

### `transformer_block` scaling sweep (M, P)

| M | P | PEs | Cycles | Cycles / M² | Note |
|---:|---:|---:|---:|---:|---|
| 16 | 4 | 16 | 34,529 | 135 | small-M validation |
| 32 | 4 | 16 | 106,114 | 104 | 3.07× M=16 (≈compute) |
| 64 | 4 | 16 | 469,115 | 115 | 4.42× M=32 (baseline) |
| 64 | 8 | 64 | 197,750 | 48 | **strong scaling**: 2.37× speedup on 4× PEs at same M |
| 128 | 8 | 64 | 943,880 | 58 | **weak scaling**: 4× compute on 4× PEs ⇒ 2.01× cycles |
| 128 | 4 | — | — | — | per-PE SRAM overflow (expected — keep P×M proportional) |

Slice-3 is a real perf-per-PE story: at the same M=64 problem, going
P=4→P=8 gives 2.37× speedup; at the same per-PE footprint (Mt=Kt=Nt=16),
doubling M with proportional P-scaling gives ~2× cycles for 4× compute.

### Storage-bf16 (halved B/D footprint + wire bandwidth)

DESIGN.md §5.4. The SDK requires `MEMCPY_32BIT` (16-bit memcpy isn't
accepted), so storage-bf16 packs **2 bf16 values per u32 word**:
B_all + D_all are declared half-size in f32 (each slot holding the
bit pattern of 2 packed bf16), the kernel widens one stage's slab
into B_curr / D_curr at every stage start. f32 mode is unchanged
(bit-identical to before).

| Case | f32 cycles | bf16 cycles | Δ |
|---|---:|---:|---:|
| `transformer_block` (M=64 P=4) | 468,603 | 487,974 | +4.1% |
| `two_layer_block` (M=64 P=4)   | 895,775 | 938,422 | +4.7% |
| `transformer_block` (M=128 P=8) | 943,880 | **901,642** | **−4.5%** |

At small M the per-stage widen loop is overhead; at larger M the
halved h2d bandwidth dominates and bf16 storage runs **faster** than
f32. SRAM headroom for B/D is halved across the board — useful as
chain length grows and B_all dominates per-PE memory.

### Storage-bf16 + A_tile/A_buffer extension

The A extension halves the SUMMA broadcast source/dest for the
left operand (A_tile + A_buffer go from `Mt*Kt` f32 to `Mt*Kt/2` f32
packing 2 bf16 each), saves another ~4 KB of per-PE SRAM, and halves
the A broadcast bandwidth on every SUMMA step. Compute widens one
column at a time into `A_col[Mt]` f32 (128 bytes scratch); the
chain's C→A promote uses `narrow_c_to_a_packed`; pre-norm rmsnorm's
`rms_target == 1` path uses `read_a_packed_f32` + `write_a_packed`
helpers to read-modify-write the bf16-packed A_tile in place.

| Case | f32 | bf16 B/D | bf16 B/D + A |
|---|---:|---:|---:|
| `transformer_block` (M=64) | 468,603 | 487,974 | 532,536 |
| `two_layer_block` (M=64)   | 895,775 | 938,422 | 1,025,278 |
| `attention_fused` (M=64)   | 249,089 | — | 270,764 |
| `transformer_block` M=128 P=8 | 943,880 | 901,642 | 961,776 |

The A extension adds ~5–10% cycles on top of B/D bf16 (the per-step
column widen + the read-modify-write `_a_packed` helpers in the
pre-norm rmsnorm path). At M=128 P=8 the halved h2d bandwidth still
keeps bf16+A within +2% of f32 — and SRAM headroom grows another
~4 KB, useful when the chain length pushes the f32 budget.

### Storage-bf16 + C output narrowing

C_tile stays f32 across the chain (it's the SUMMA accumulator), but
at every unblock point in bf16 mode the kernel narrows it into a
half-size `C_out` mirror via `narrow_c_to_c_out_packed`. The "C"
export aliases the bf16-packed mirror via a comptime if, so the
host's d2h reads `Mt*Nt/2` packed words instead of `Mt*Nt` f32 —
halves the d2h wire bandwidth.

| Case | f32 | bf16+A | bf16+A+C | Δ vs f32 |
|---|---:|---:|---:|---:|
| `attention_fused` | 249,089 | 270,764 | 254,747 | +2.3% |
| `attention_scaled` | 249,600 | 271,276 | 255,260 | +2.3% |
| `prenorm_attention` | 264,012 | 295,361 | 279,185 | +5.7% |
| `transformer_block` | 468,603 | 532,536 | 516,553 | +10.2% |
| `two_layer_block` | 895,775 | 1,025,278 | 1,009,385 | +12.7% |

The C narrowing offsets the bf16+A widen overhead — at small chains
bf16+A+C lands within 2-3% of f32 cycles while sending half the
host↔device bytes for B/D/A and half the bytes back for C. Real
SRAM savings still hold across the chain (the B/D/A halving stays);
C_out adds Mt*Nt/2 f32 (~0.5 KB at M=64, 2 KB at M=128) — small
overhead next to the multi-stage savings.

### Storage-bf16 + B_buffer narrowing

The y-broadcast receive buffer (`B_buffer`) now halves too: sender
broadcasts FROM `B_all` (already bf16-packed) directly, receiver
writes packed bytes into a half-size `B_buffer`, and `y_done`
widens whichever B is live for this step (own from `B_all` if root,
or received from `B_buffer` if not) into `B_curr` before compute.
The per-step widen adds ~8% cycles but halves the B broadcast wire
bandwidth and saves another 2 KB of per-PE SRAM (B_buffer: 4 KB →
2 KB at M=64).

| Case | f32 | bf16+A+C | bf16+A+C+Bbuf | Δ vs f32 |
|---|---:|---:|---:|---:|
| `attention_fused` | 249,089 | 254,747 | 277,854 | +11.5% |
| `attention_scaled` | 249,600 | 255,260 | 278,366 | +11.5% |
| `prenorm_attention` | 264,012 | 279,185 | 302,786 | +14.7% |
| `prenorm_ffn` | 244,540 | — | 283,337 | +15.9% |
| `transformer_block` | 468,603 | 516,553 | 558,660 | +19.2% |
| `two_layer_block` | 895,775 | 1,009,385 | 1,089,509 | +21.6% |

The cycle tax compounds as we keep halving SRAM, but every wire
into and out of the PE block is now bf16 — B and D streamed inputs,
A and its in-block broadcasts, and the C output streamed back. The
M=128 P=4 ceiling did NOT lift (3 sections still overflow:
.bss + task table + .data.hi) — it needs a separate task-table
shrink to unlock.

**Remaining f32**: C_tile (the SUMMA accumulator — kept f32 so every
@fmacs accumulates in f32 throughout the chain), B_curr/D_curr (per-
PE widened scratches — necessary to feed @fmacs without a per-fmacs
unpack).

### Non-square shapes (single-stage)

Slice-3 now handles `M != K != N` for the single-stage emitter
(`emitComposedSpatialDistributed`). The kernel's SUMMA / compute /
post-op already uses `Kt` and `Nt` as independent params throughout
(inner b read is `Bp[j*Kt + k]` — Kt-strided, no Kt==Nt assumption);
the emitter just relaxes its shape validation. Both directions and
all post-ops work:

| Case | Shape (M, K, N) | Cycles | Note |
|---|---|---:|---|
| `nonsq_gemm_add_expand` | 64, 64, 256 | 496,128 | FFN expand (N > K) |
| `nonsq_gemm_gelu_expand` | 64, 64, 256 | 544,378 | FFN expand + activation |
| `nonsq_gemm_add_proj` | 64, 256, 64 | 374,301 | FFN project back (K > N) |
| `nonsq_gemm_rmsnorm` | 64, 64, 128 | 272,356 | non-square + rmsnorm |
| `nonsq_gemm_add_bf16` | 64, 64, 256 | 495,271 | + full bf16+A+C+Bbuf |

Multi-stage non-square chains land too — see below.

### Multi-stage non-square chains (FFN-shape fusion)

The slice-3 substrate now fuses **real-shape FFN** in one dispatch.
Stage 0 expands `(M, D) @ (D, 4D) → (M, 4D)` with gelu; stage 1
projects `(M, 4D) @ (4D, D) → (M, D)` and adds the residual — both
in a single P×P sub-rect with the intermediate staying cliff-sharded
through the inter-stage boundary. The kernel threads per-stage
`Kt_<i>` / `Nt_<i>` params through SUMMA / compute / post-op, with
running `B_off` / `D_off` offsets advancing by `cur_B_LEN_packed()`
/ `cur_D_LEN_packed()` at every `finish_current_stage`. `B_curr` /
`B_buffer` are sized to the largest per-stage `Kt_<i> * Nt_<i>`
(not `Kt_max * Nt_max`) so the FFN footprint stays bounded.

| Case | Shape | Cycles | Storage |
|---|---|---:|---|
| `ffn_nonsq` | M=64 D=64 4D=256 (gelu+add) | 746,477 | f32 |
| `ffn_nonsq_bf16` | same | 904,031 | bf16+A+C+Bbuf |
| `megatron_ffn_slice3` | same (gelu+passthrough) | 728,685 | f32 — REAL XERN dump |

### 3-layer pre-norm transformer in one dispatch

The chain cap is now 24 (up from 16). The full 3-layer transformer
fits as a SINGLE slice-3 dispatch with 17 chain stages + 1 leading
pre-norm prefix — see `examples/p2_three_layer_block`. f32 mode
overflows per-PE SRAM at this stage count (B_all + D_all alone = 34
KB at M=64 P=4); bf16+A+C+Bbuf halves it and fits.

| Layers | Stages | Cycles | Storage |
|---:|---:|---:|---|
| 1 | 5  | 558,660  | bf16+A+C+Bbuf |
| 2 | 11 | 1,089,615 | bf16+A+C+Bbuf |
| 3 | 17 | 1,622,318 | bf16+A+C+Bbuf |

Depth scales nearly linearly: 2L ≈ 1.95× 1L, 3L ≈ 2.91× 1L (= 97%
of perfect linear scaling). Each additional layer costs roughly the
same — the per-stage SUMMA + post-op cost dominates and the inter-
layer urmsnorm boundary is cheap (the residual stays cliff-sharded
across layers).

This is the deepest single-dispatch transformer we've benchmarked.
The bf16 storage path is what unlocks it — f32 mode hits the per-PE
SRAM ceiling well before 17 stages.

---

`megatron_ffn_slice3` is the real `examples/14_megatron_tp.xern` dump
(`xernc lower --stop-after=manual-computation` output, plumbed through
`--xern-to-fabric` + `--prefer-distributed`). It's the FFN above but
without a trailing residual — the second gemm IS the chain's output.
The slice-3 chain emitter handles this as a final stage with `post_op
= 0` (passthrough): a trailing [P,P] gemm rect whose `fabric.collect`
lives inside the gemm rect itself, no following [1,1] consumer.
Slightly faster than `ffn_nonsq` because there's no extra add at the
end. **This is the first real-XERN dump end-to-end through slice-3.**

At M=64 with D=64 the expand is 4× compute vs the square case — so
the fused FFN is naturally heavier than the square `prenorm_ffn`
(244k cycles) which only ran (16, 16, 16) gemms. The real win is
the cross-stage boundary: the 4D-wide intermediate stays distributed
across all P×P PEs without a gather/route/scatter to redistribute
it. f32 transformer_block stays at 467,996 cycles (the cur_Kt /
cur_Nt function-call overhead vs the prior 468,603 baseline is
~0.13% — square chains still constant-fold through the helper).

### Per-stage B+D streaming

Per-stage weight streaming replaces the resident `B_all` and `D_all`
(all stages' weights stacked in SRAM) with `B_stream` / `D_stream`
(one stage's slab each). The host h2ds stage k's operands between
launches; CSL globals (`current_stage`, `B_off`, `D_off`,
`mpi_inited`, …) persist across launches so the chain resumes from
where it left off via the `finish_current_stage` unblock-and-return
pattern. Gated by the `streaming` cslc param — default 0 leaves the
resident path bit-identical.

Per-stage SRAM saved (bf16-packed, M=64 P=4):

| Chain | B_all → B_stream | D_all → D_stream | total |
|---|---:|---:|---:|
| 1L (5 stages) | 2 KB → 0.5 KB | 2 KB → 0.5 KB | **3 KB** |
| 2L (11 stages) | 4 KB → 0.5 KB | 4 KB → 0.5 KB | **7 KB** |
| 3L (17 stages) | 6 KB → 0.5 KB | 6 KB → 0.5 KB | **11 KB** |

Scales linearly with chain length. At a hypothetical 20-layer chain
the savings (~50+ KB per PE) exceed the entire 48 KB per-PE budget.

Cycle impact across patterns:

| Pattern | Resident | B+D Streaming | Δ |
|---|---:|---:|---:|
| `transformer_block` f32 (5 stages) | 468,193 | 452,121 | **−3.4%** |
| `transformer_block` bf16 | 543,326 | 539,086 | −0.8% |
| `two_layer` bf16 (11 stages) | 1,059,576 | 1,047,306 | −1.2% |
| `three_layer` bf16 (17 stages) | 1,572,170 | 1,554,369 | −1.1% |
| `ffn_nonsq` f32 (2 stages) | 746,477 | 733,295 | **−1.8%** |

Streaming is slightly FASTER than resident, not slower —
because smaller per-launch h2ds (one stage's slab) have less RPC
overhead than the single huge h2d of all stages' weights, and the
extra launch boundaries don't cost much. Unary / D-less stages skip
the D h2d entirely (same predicate as the kernel's `post_op_needs_d`
gate — combined, non-D stages pay no D cost in either time or
memory).

What this MVP doesn't yet do:
- Double-buffering for h2d/compute overlap — the per-launch RPC is
  serial today.
- Emitter doesn't emit `streaming:1` automatically; users append it
  via `bench/streaming_run.sh <csl_dir>` or hand-edit the manifest.

### Per-PE timing variance (load-balance check)

When timing is on, the runner now d2h's ALL P×P PEs' timer slabs
(not just PE(Cb, Rb)) and prints per-PE TOTAL distribution +
per-stage SUMMA min/max/median across the block. The question
this answers: *is the cycle bottleneck a specific straggler PE,
or is the block balanced?*

**1-layer transformer_block (5 stages), bf16, M=64 P=4 (16 PEs):**

| Stat | Cycles |
|---|---:|
| min | 492,267 |
| median | 492,297 |
| max | 492,396 |
| **spread** | **129 (0.03%)** |

**3-layer (17 stages), same fabric:**

| Stat | Cycles |
|---|---:|
| min | 1,469,215 |
| median | 1,469,240 |
| max | 1,469,344 |
| **spread** | **129 (0.01%)** |

Per-stage SUMMA spreads are 0-113 cycles across the 16 PEs at every
stage — the 113-cycle outlier is stage 0 only (the SUMMA following
the pre-norm rmsnorm reduce, where mpi_x.broadcast ordering causes
microscopic skew). All other stages: 0-9 cycle spread.

**Concrete conclusion**: slice-3 is achieving near-ideal load balance.
The 16 PEs are equally utilized — there's no "stretched" PE waiting
for others. Cycle savings must come from kernel-level work
(widen / fmacs / post-op) on EVERY PE, not from load-balancing.
This is the strongest possible confirmation that the spatial
composer is doing the work right; the next optimization frontier is
purely the per-PE compute cost.

The py=3 row is consistently the slowest by ~99 cycles (~0.01% off
the median) — likely an artifact of the broadcast root-ordering in
mpi_x being last-to-finish on row 3. Negligible.

### bf16 widen cost reduction (post-timing)

After per-region timing exposed that 83% of bf16 cycles is SUMMA and
the bf16 widen overhead is the only material thing the f32 path
doesn't pay for, two cheap optimizations land:

1. **Skip the D widen when the post-op doesn't read D** — gelu /
   softmax / rmsnorm / passthrough don't consume D_curr. Saves ~3.8k
   cycles per such stage at M=64 P=4 (`cur_D_LEN_packed = 128`
   widens × ~30 cycles).
2. **Move the per-step B widen from `y_done` into `compute()`'s top**
   — same total work, but the widen body now lives in the same task
   scope as the inner @fmacs, giving the compiler more freedom to
   interleave the widen ops with the first @fmacs iterations.

| Pattern | Before | After | Δ |
|---|---:|---:|---:|
| `attention_fused`     |   277,854 |   273,066 | **−1.7%** |
| `attention_scaled`    |   278,366 |   273,578 | **−1.7%** |
| `prenorm_ffn`         |   283,337 |   278,261 | **−1.8%** |
| `prenorm_attention`   |   302,786 |   297,802 | **−1.6%** |
| `transformer_block` (1L) | 558,660 | 545,027 | **−2.4%** |
| `two_layer_block` (2L)   | 1,089,615 | 1,059,576 | **−2.8%** |
| `three_layer_block` (3L) | 1,622,318 | 1,572,170 | **−3.1%** |

Savings scale with chain length because deeper chains have more
non-D stages (softmax / gelu / urmsnorm) whose D widen we skip. f32
transformer_block stays bit-identical at 468,193 cycles. Three
other potential optimizations (pre-widen all of A upfront per step;
remove the redundant SHR-then-SHL micro-pattern; vectorized DSD
widen) all turned out neutral or worse — the CSL compiler is
already optimizing the obvious patterns away, and the per-column
widen pattern pipelines better than a single pre-widen.

### Per-region timing — where cycles go

`pe_distributed.csl` now has SDK `<time>`-based instrumentation
gated by `enable_timing` (default off — bit-identical to before
when 0). At each stage boundary the kernel writes a 48-bit cycle
stamp to a per-PE `timer_buf` (74 stamps × 2 u32 = 148 u32 = 592 B);
the runner reads PE(Cb, Rb)'s slab back and decomposes:

  `bash bench/timing_run.sh <csl_dir>`  or  `bash examples/p2_transformer_block/run_timing.sh [bf16]`

**1-layer transformer_block (5 stages + prefix), f32:**

| Region | Cycles | % of total |
|---|---:|---:|
| Setup (pre-norm rmsnorm)    | 13,645  | 3.6% |
| SUMMA × 4 gemms (~74k each) | 296,159 | 78.6% |
| Post-op softmax             |  36,834 | 9.8% |
| Post-op urmsnorm (mid-chain)|  13,635 | 3.6% |
| Post-op gelu                |  15,994 | 4.2% |
| Post-op add × 2             |     510 | 0.1% |
| Promote C->A + widen × 4    |     190 | 0.1% |
| Final narrow + unblock      |      33 | 0.0% |
| **TOTAL (kernel)**          | 377,000 |   |

vs sim's 479,033 — the gap is h2d + kernel-launch RPC + d2h.

**3-layer transformer (17 stages + prefix), bf16+A+C+Bbuf:**

| Region | Cycles | % |
|---|---:|---:|
| SUMMA × 12 gemms (~104k each)        | 1,264,764 | 83.2% |
| Post-op softmax × 3 (37k each)       |   112,002 | 7.4% |
| Post-op urmsnorm × 5 (14k each)      |    69,040 | 4.5% |
| Post-op gelu × 3 (16k each)          |    48,003 | 3.2% |
| Post-op add × 6 (~258 each)          |     1,549 | 0.1% |
| Setup (pre-norm rmsnorm)             |    23,196 | 1.5% |
| Promote × 16 (~50 each) + final      |       834 | 0.1% |
| **TOTAL (kernel)**                   | 1,519,401 |   |

**Concrete insight**: the compute IS the bottleneck (83% SUMMA). The
per-gemm SUMMA cost jumps from ~74k cycles (f32) to ~104k cycles
(bf16) — that's the per-step `y_done` widen + per-outer-k A-column
widen + chain-stage `narrow_c_to_a_packed`. Halving the bf16 widen
overhead would save ~36% × ½ = 6% off TOTAL across the 3-layer
chain. The promote/zero work between stages is essentially free
(~50 cycles per transition).

---

## Honest caveats

- **`cycle_count` is the whole run** — host↔device `memcpy`, kernel launch,
  compute, and idle. It is not isolated compute time. Per-region cycles would
  need kernel-side instrumentation with the SDK `<time>` library; that is a
  later refinement.
- **The numbers are not directly comparable across kernels** — each example
  uses a different problem size (the single-PE GEMM is 16×16; the spatial
  GEMM is 56×56; etc.). Raw cycle counts are per-kernel-run, not normalized.
  Meaningful cross-kernel comparison needs matched shapes or a throughput
  (FLOPs/cycle) / roofline normalization — future work.
- These are **simulator** cycle estimates, not measured hardware throughput.
