# Onboarding — CerebrasHLO

A working guide to the repo: what it is, how to build and test it, how the
compiler is structured, and how to add to it. For the *why* — the architecture
rationale and the decision log — read **[DESIGN.md](DESIGN.md)**; this document
is the *how*.

## 1. What CerebrasHLO is

CerebrasHLO is a compiler and runtime for the **Cerebras Wafer-Scale Engine**
(WSE-2 / WSE-3). Programs are lowered through the **`fabric` MLIR dialect**,
which models the wafer — PE rectangles, distributed tensor layouts
(`!fabric.dtensor`), routing colours, dataflow tasks — composed into CSL from
hand-tuned spatial kernels and generated per-PE code, compiled with `cslc` and
run through the Cerebras SDK.

It is the back end of **CerebrasStableHLO** (the sibling checkout), the PJRT
plugin that brings JAX and tlaloc programs to the wafer: CerebrasStableHLO
lowers StableHLO to Fabric IR and CerebrasHLO places, routes and emits it.
CerebrasHLO also builds and runs standalone — see [README.md](README.md) for
the which-repository-do-I-need table and the current status.

It is a **spatial kernel composer** (D5): it composes hand-tuned spatial CSL
kernels — GEMM, attention, norms — via a placement + routing layer. It does
*not* do general auto-placement.

Two front doors into Fabric IR:

- **`--stablehlo-to-fabric`** (in CerebrasStableHLO) — StableHLO from JAX /
  tlaloc, the main path today; and
- **`--xern-to-fabric`** (here, §6–§7) — XERN MLIR dumps, the original front
  door. XERN's `TileBackend` is HBM-shaped and cannot express WSE spatial
  placement, which is why Cerebras gets its own compiler, IR, runtime, and
  toolchain (DESIGN.md §0, D5).

## 2. Prerequisites

- **Homebrew LLVM/MLIR 22** — `/opt/homebrew/opt/llvm` (provides MLIR + the
  TableGen toolchain CerebrasHLO builds against).
- **`lit`** — pip-installed; not on `PATH`. Typically
  `~/Library/Python/3.14/bin/lit`. CMake finds it automatically.
- **The Cerebras SDK** (v2.10.0) in the **`cs_sdk` Lima VM** — only needed to
  run examples end to end (compile CSL with `cslc` and run on the simulator).
  Building and the lit suite do *not* need it. See DESIGN.md §8.
- **XERN**, built, if you need to produce fresh dumps (see §7).

## 3. Build & test

Out-of-tree MLIR project:

```sh
cmake -G Ninja -B build \
  -DMLIR_DIR=/opt/homebrew/opt/llvm/lib/cmake/mlir \
  -DLLVM_DIR=/opt/homebrew/opt/llvm/lib/cmake/llvm
cmake --build build
```

The two tools land in `build/bin/`:
- **`cerebras-hlo-opt`** — parse / transform / verify Fabric IR (and run
  `--xern-to-fabric`, the front door).
- **`cerebras-hlo-translate`** — Fabric IR → CSL.

Run the regression suite (lit) — fast, no VM needed:

```sh
cmake --build build --target check-cerebras-hlo
# or directly:  <lit> build/test
```

The composer fuzzer (random Fabric DAGs → asserts valid CSL or a typed error):

```sh
python3 test/fuzz/fuzz_composer.py [iters] [seed]
```

## 4. The pipeline

A program reaches the WSE through Fabric IR, from either front door:

```
 front door A: StableHLO (JAX / tlaloc, via CerebrasStableHLO)
                 └─ --stablehlo-to-fabric          [CerebrasStableHLO repo]
 front door B: XERN dump (xernc lower --stop-after=manual-computation)
                 └─ cerebras-hlo-opt --xern-to-fabric
                              ▼
                          Fabric IR
                              └─ cerebras-hlo-translate → CSL + manifest.json
                                   └─ cslc      [cs_sdk VM] → WSE artifact
                                        └─ CerebrasHLO runtime [cs_sdk VM] → run + verify
```

The XERN interception point is **after `ManualComputationPass`** in XERN's pass
pipeline: autodiff and sharding lowering are done, SDY attributes are present,
nothing has been lowered to StableHLO/TileIR yet (DESIGN.md §10).

## 5. Source map

| Path | What |
|------|------|
| `include/cerebrashlo/Dialect/Fabric/`, `lib/Dialect/Fabric/IR/` | the `fabric` dialect — `dtensor`/`color` types, `program`/`rect`/`dist`/`collect`/`kernel`/`route`/`relayout` ops, verifiers |
| `lib/Dialect/Fabric/Transforms/` | the passes: `XernToFabric.cpp` (the front door), route insertion, placement, scheduling, colour allocation, layout assignment, redist legalisation |
| `lib/Dialect/XernImport/`, `SdyImport/`, `XatImport/` | minimal import dialects so a dump *parses* — they mirror only the types/attrs needed; ops are walked generically by name (D12) |
| `lib/Emit/CslEmitter.cpp` | the CSL emitter — one `match*`/`build*`/`emit*` family per kernel template, plus the composed-pipeline generators |
| `kernels/` | hand-tuned spatial CSL templates (`spatial_gemm`, `flash_attention`, `pipeline`), embedded into the emitter at configure time |
| `tools/` | the `cerebras-hlo-opt` / `cerebras-hlo-translate` drivers |
| `runtime/cerebrashlo/` | `cslc_driver.py` (the toolchain driver) and `sdk_runtime.py` (the SdkRuntime wrapper — `h2d`/`d2h`/`launch`) |
| `examples/` | end-to-end examples — `p0_*`/`p1_*` (runtime + single kernels), `p2_*` (the front door), `p3_*` (spatial kernels), `p5_*` (composition) |
| `test/` | the lit suite (`Dialect/Fabric/`, `XernImport/`, `SdyImport/`, `XatImport/`) + `fuzz/` |

## 6. What the front door handles (`--xern-to-fabric`)

The P2 front door consumes real, unmodified `xernc` dumps. In one place —
`lib/Dialect/Fabric/Transforms/XernToFabric.cpp` — it:

- maps Xern compute ops to Fabric kernels (`xern.contract`→`@gemm`,
  `xern.rmsnorm`→`@rmsnorm`, `xern.add`→`@add`, `xern.unary{gelu}`→`@gelu`,
  `xern.attention`→`@attention`);
- **inlines `xern.call`** (kernel composition flattens to one graph), folds
  `xern.collective` to identity, treats `xern.constant` as a host input;
- **ingests SDY sharding** — classifies each axis and records the intent
  rather than transcribing a device mesh into a wafer layout (§17.2);
- **monomorphises** shape-polymorphic dumps via `--index-sizes=Name=Size,…`;
- collapses **batched contracts** (N-D activations) to 2-D gemms;
- ingests the **`xat` transformer dialect** — `xat.quantize`, the
  `qk/softmax/sv` attention triple, `fused_attention` (+masked, +4-D),
  `fused_matmul`→`@linear`, `fused_swiglu`→`@swiglu`,
  `layernorm_reduce`→`@layernorm`.

DESIGN.md §10 is the authority on all of the above.

## 7. Producing a dump from XERN

In the XERN repo (branch `xern-cerebras`), build `xernc`, then:

```sh
xernc lower path/to/program.xern --stop-after=manual-computation
```

prints the Xern MLIR dump CerebrasHLO consumes. A dump from a program with no
concrete entry point leaves tensor indices dynamic (`-1`) — pass
`--index-sizes` to `--xern-to-fabric` to bind them.

## 8. Dev workflow — adding a kernel template

The recurring pattern (see `@layernorm`, `@linear`, `@swiglu` for recent,
self-contained examples):

1. **Emitter** (`lib/Emit/CslEmitter.cpp`) — add a `KernelSpec` struct, a
   `matchKernel` (validates the Fabric IR shape), `buildKernelPeCsl` /
   `…LayoutCsl` / `…Manifest`, and an `emitKernel`; wire it into the `emitCsl`
   dispatch.
2. **Front door** (`XernToFabric.cpp`) — map the Xern/xat op to the kernel
   name in `calleeFor`, set its operand count in `arityFor`, carry any
   attributes onto the `fabric.kernel`.
3. **Test** — a lit test under `test/XatImport/` or `test/XernImport/`
   (`cerebras-hlo-opt --xern-to-fabric %s | FileCheck %s`).
4. **Example** — a `examples/p2_<name>/` directory: the dump, a `run.sh`
   orchestrator, and a `run_<name>.py` that verifies parity against NumPy.
   Add the example's `csl/` and `*.fabric.mlir` to `.gitignore`.

Every example verifies on the WSE simulator against a host reference with the
§5.4 tolerance bands; the device computes in f32 (bf16 is a host-boundary
dtype).

## 9. Gotchas

- **lit lives in the source tree** — `test/*.mlir` files are discovered
  directly; just add a file. The build only needs reconfiguring for new CMake
  targets.
- **Generated CSL is gitignored** per example (`csl/`, `*.fabric.mlir`) — add
  the entry when you add an example.
- **`xat` / `sdy` ops parse generically** — the import dialects register the
  dialect (so a dump parses) but mirror no ops; the front door walks ops by
  name. `-allow-unregistered-dialect` does *not* cover pretty-form dialect
  *attributes*, which is why `sdy` mirrors `#sdy.mesh` / `#sdy.sharding`.
- **The runtime VM** — `cslc` and `cs_python` run inside the `cs_sdk` Lima VM;
  the `run.sh` scripts shell into it via `limactl`.
