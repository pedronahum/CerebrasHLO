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

The composed `pipeline_gemm_rmsnorm` was **144,029 cycles** when the composer's
kernel bodies were scalar triple-loops; rewriting them to DSD tensor-engine ops
(the contraction is a chain of whole-row `@fmacs`) brought it to **43,221** —
a **3.3× speedup** at this size, and the gap widens with the tensor width.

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
