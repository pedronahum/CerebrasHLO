# CerebrasHLO

A standalone compiler and runtime that executes **XERN** programs on the
Cerebras Wafer-Scale Engine (WSE-2 / WSE-3).

CerebrasHLO consumes XERN's intermediate representation, lowers it through an
MLIR **Fabric dialect** that models the wafer (PE rectangles, distributed
tensor layouts, routing colours, dataflow tasks), composes hand-tuned spatial
CSL kernels, and runs the result on the WSE via the Cerebras SDK.

See **[DESIGN.md](DESIGN.md)** for the full architecture, the decision log
(D1–D14), and the roadmap.

## Status

P0–P4 are implemented, plus on-fabric multi-kernel composition (B):

- **P0** — runtime: the `cslc` toolchain driver and the SdkRuntime wrapper.
- **P1** — the `fabric` MLIR dialect, `cerebras-hlo-opt`, the CSL emitter
  (`cerebras-hlo-translate`), and single-kernel programs (`@gemm`, `@rmsnorm`,
  `@attention`, `@flash_attention`, …) verified on the WSE simulator.
- **P2** — the **Xern MLIR front door** (`--xern-to-fabric`): it consumes real,
  unmodified `xernc` dumps — SDY sharding, kernel composition (`xern.call`),
  collectives, shape-polymorphic dumps (`--index-sizes`), batched contracts,
  and the full `xat` transformer dialect (fused/decomposed attention, masked
  attention, fused matmul, SwiGLU, layernorm).
- **P3 / P4 / B** — spatial kernel templates, route insertion + colour
  allocation, and composed on-fabric multi-kernel programs.

~40 end-to-end examples run on the WSE simulator with numeric parity; the lit
suite is green.

## Pipeline

```
 program.xern
   │  xernc lower --stop-after=manual-computation        (in the XERN repo)
   ▼
 Xern MLIR dump
   │  cerebras-hlo-opt --xern-to-fabric                  → Fabric IR
   │  cerebras-hlo-translate                             → CSL (layout/pe/manifest)
   │  cslc                                               → compiled WSE artifact
   ▼
 CerebrasHLO runtime (SdkRuntime)  → run on the simulator + verify
```

## Layout

| Path | What |
|------|------|
| `include/`, `lib/Dialect/Fabric/` | the `fabric` MLIR dialect — types, ops, passes |
| `lib/Dialect/{XernImport,SdyImport,XatImport}/` | import dialects for the `xern` / `sdy` / `xat` dialects of a dump |
| `lib/Dialect/Fabric/Transforms/` | `--xern-to-fabric` (front door), route insertion, placement, scheduling, colour allocation, layout assignment |
| `lib/Emit/` | the CSL emitter |
| `tools/cerebras-hlo-opt/` | the optimizer driver (parse / transform / verify Fabric IR) |
| `tools/cerebras-hlo-translate/` | Fabric IR → CSL |
| `kernels/` | hand-tuned spatial CSL kernel templates (embedded into the emitter) |
| `runtime/cerebrashlo/` | the `cslc` driver and the SdkRuntime wrapper |
| `examples/` | end-to-end examples (`p0_*` … `p5_*`), each with a `run` script |
| `test/` | the lit regression suite + the composer fuzzer |
| `bench/` | the simulator cycle-count harness |

## Building

Out-of-tree MLIR project; needs Homebrew LLVM/MLIR 22 (DESIGN.md §8/§9):

```sh
cmake -G Ninja -B build \
  -DMLIR_DIR=/opt/homebrew/opt/llvm/lib/cmake/mlir \
  -DLLVM_DIR=/opt/homebrew/opt/llvm/lib/cmake/llvm
cmake --build build
```

Run the regression suite:

```sh
cmake --build build --target check-cerebras-hlo
```

## Running an example

End-to-end examples need the Cerebras SDK in the `cs_sdk` Lima VM (DESIGN.md
§8). Each example directory has a `run` script that flows the whole pipeline —
Xern MLIR → Fabric IR → CSL → `cslc` → the WSE simulator — and checks numeric
parity against a host NumPy reference:

```sh
examples/p2_megatron/run.sh        # XERN's 14_megatron_tp, end to end
examples/p2_masked_attention/run.sh
examples/p1_gemm/p1.sh
```

See **[ONBOARDING.md](ONBOARDING.md)** to get set up and find your way around.
