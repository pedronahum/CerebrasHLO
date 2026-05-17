# CerebrasHLO — Design Document

**Status:** Draft v0.1 — design phase, no code yet
**Last updated:** 2026-05-17
**Repository:** `/Users/pedro/programming/CerebrasHLO` (standalone, sibling to `XERN/` and `MetalHLO/`)

CerebrasHLO is a standalone compiler + runtime that takes a high-level tensor
program and executes it on the Cerebras Wafer-Scale Engine (WSE-2 / WSE-3). It
is the Cerebras analogue of `MetalHLO` (StableHLO → Apple Metal) — but, as
explained below, it cannot be a clone of it.

---

## 0. Decision log

These are the decisions that fix the shape of the project. Defaults marked
*(default)* were adopted on the project owner's recommendation-acceptance and
may be revisited at the noted phase.

| # | Decision | Choice | Status |
|---|----------|--------|--------|
| D1 | Standalone repository, sibling to XERN/MetalHLO | **Yes** | Confirmed 2026-05-17 |
| D2 | Build / simulate / CI host | **`cs_sdk` Lima VM** (already provisioned) | Confirmed 2026-05-17 |
| D3 | Primary compiler front door | **Xern MLIR** (richer than StableHLO: named indices, autodiff, sharding) *(default)* | Revisit at P2 |
| D4 | Secondary front door | **StableHLO + PJRT plugin** (JAX compatibility) *(default)* | Revisit at P6 |
| D5 | P4 placement strategy | **Kernel-library-anchored composition**, not a general auto-placer *(default)* | Revisit at P4 |
| D6 | Initial workload | **Inference-first**; training (spatial backward templates) phased in later *(default)* | Revisit at P2 |
| D7 | Implementation language | **C++ / MLIR** (to consume Xern MLIR and reuse `xatlib`) | Confirmed 2026-05-17 |
| D8 | Core IR | A new **Fabric dialect** (MLIR), distinct from the StableHLO-shaped front door | Confirmed 2026-05-17 |

---

## 1. Executive summary

MetalHLO works because an Apple GPU is a *conventional* machine that StableHLO
already describes well: global addressable memory, an op-by-op dataflow DAG
executed over time on one device. The Cerebras WSE shares **none** of that. It
is a spatial dataflow machine — ~900,000 processing elements (PEs), each with
~48 KB of local SRAM, **no global memory**, connected by a routed, color-limited
on-wafer fabric. Different operations literally run on different physical
regions of the wafer simultaneously.

Therefore the single most important job of CerebrasHLO — the one MetalHLO never
had to do — is to **compile spatial placement**: decide where every computation
physically sits on the wafer and how data flows between regions.

StableHLO has no vocabulary for placement, routing, or distributed tensor
layout. So CerebrasHLO is **not** "StableHLO → kernels + executor." It is a
two-IR compiler: a graph/algebraic level (≈ MetalHLO) on top, and a new
**Fabric dialect** underneath that models PE rectangles, distributed layouts,
colors/routes, DSDs, and dataflow tasks. The Fabric dialect is the heart of the
project; the "HLO" in the name refers only to the front door.

---

## 2. Why a dedicated compiler (and not a XERN backend)

XERN already has a backend abstraction — `TileBackend` in `xern/tile_ir/`, with
`TpuBackend`, `GpuBackend`, `NkiBackend`, `CpuBackend`. The obvious move is "add
a fifth backend." It is the wrong move for Cerebras, for two structural reasons:

1. **Granularity / memory model.** `TileIR` is a *per-fused-kernel* IR whose ops
   are `Load` (HBM→SRAM tile) / `Matmul` / `Store` (SRAM→HBM). It hard-codes the
   GPU/TPU memory hierarchy. The WSE has no HBM and no global memory; a tensor
   is *distributed across PEs*, and which PEs hold what is a placement decision
   TileIR cannot express. A `CerebrasBackend : TileBackend` could only ever emit
   a single-kernel program onto a tiny PE rectangle — correct, but using a
   wafer-scale machine as one small core.

2. **Composition / execution.** XERN's other three accelerator backends emit a
   *fragment* (a StableHLO `custom_call` or a NEFF binary); **XLA + PjRt does
   everything else** — runs the non-fused ops, stitches fragments into the
   model, manages buffers and transfers. There is no Cerebras XLA and no
   Cerebras PjRt plugin. The composition and execution layer simply does not
   exist and must be built.

The conclusion is that "fully leveraging Cerebras" is a compiler in its own
right, with its own IR, its own runtime, and its own toolchain dependency
(`cslc`, delivered as a Linux container). That is why it is a standalone repo.

The earlier-considered `CerebrasBackend : TileBackend` is therefore superseded —
but the *low-level pieces* it would have needed (a CSL emitter, a `cslc` driver,
an SdkRuntime-based runtime, a simulator parity harness) are all still required
and become **Phase 1 of CerebrasHLO** rather than throwaway work.

---

## 3. Why MetalHLO's recipe does not transfer 1:1

| Aspect | Apple GPU (MetalHLO) | Cerebras WSE-3 (CerebrasHLO) |
|---|---|---|
| Memory | Global, addressable, unified | **No global memory** — ~900k PEs × ~48 KB SRAM; a tensor is *distributed across PEs* |
| Execution | Temporal: an op sequence on one device | **Spatial**: different ops run on different physical wafer regions concurrently |
| Dataflow | Ordered kernel launches | Event-driven wavelets over **routed, color-limited** fabric wires |
| What "compile" means | Fuse + select kernels | Fuse + **decide placement, routing, distributed layout, pipeline schedule** |
| IR | StableHLO directly, no custom dialect | StableHLO-shaped front door **plus** a new Fabric dialect |
| Runtime | Own executor over Metal, unified-memory buffers | Own runtime over **SdkRuntime** (memcpy + RPC); no XLA, no PjRt backend |
| Autodiff | Punted to JAX (receives pre-differentiated StableHLO) | Inherited from XERN's autodiff pass (forward+backward arrive as one graph) |

MetalHLO is ~85K LOC of Swift and is the *easy* case. CerebrasHLO inherits
XERN's frontend, autodiff, and `xatlib` patterns (a large saving — no parser, no
autodiff to write) but **adds** a placement + Fabric-IR + routing layer that has
no MetalHLO analogue and carries the genuine research risk.

---

## 4. Architecture

```
   Xern MLIR  ──┐                          (StableHLO ──┐  secondary
 (primary, post-│                           + PJRT      │  compat door,
  autodiff,     ▼                            door)      ▼  P6)
  D3)   ┌───────────────────────────────────────────────┐
        │  Graph optimizer  — fusion, pattern recognition │  ≈ MetalHLO's
        │  (reuse xatlib attention/norm/matmul patterns)  │    5-phase pipeline
        └───────────────────────┬───────────────────────┘
                                ▼
        ┌───────────────────────────────────────────────┐
        │  PLACEMENT & PARTITIONING                       │  ◄── the NEW
        │  map ops/tensors onto PE rectangles;            │      hard layer
        │  spatially tile large tensors across PEs        │      (P4)
        └───────────────────────┬───────────────────────┘
                                ▼
        ┌───────────────────────────────────────────────┐
        │  FABRIC DIALECT  (the core IR)                  │  ◄── the heart
        │  PE rectangles · distributed tensor layouts ·   │
        │  colors/routes · DSDs · dataflow tasks          │
        │  → routing & color allocation → pipeline sched  │
        └───────────────────────┬───────────────────────┘
                                ▼
        CSL emitter → cslc driver (Linux container in the   ──► artifact
                       cs_sdk VM, place-and-route cached)
                                ▼
        SdkRuntime runtime  — memcpy host↔fabric, RPC, collect outputs
                              (simulator or real CS-2/CS-3)
```

Supporting components: a **spatial kernel library** (hand-tuned CSL templates,
see §6), a **C API**, and the **XERN integration hook**.

### 4.1 The two IRs

- **Graph level.** Consumes Xern MLIR (D3). Performs algebraic simplification,
  fusion, and pattern recognition — directly reusing `xatlib`'s attention /
  norm / matmul recognizers. This level is conceptually equivalent to MetalHLO's
  5-phase optimizer.
- **Fabric dialect (the core IR).** A new MLIR dialect that models the wafer
  explicitly. Placement, routing, color allocation, spatial-tiling, and
  pipeline-scheduling passes all operate here. This is what makes CerebrasHLO a
  spatial compiler rather than an op-by-op lowering. See §5.

### 4.2 The two front doors

- **Primary — Xern MLIR (D3).** XERN's IR keeps three things StableHLO discards
  and placement needs: **named indices** (natural axes to spread across the
  fabric), **sharding/mesh annotations** (placement hints), and the
  `@kernel_impl` / TileIR structure. CerebrasHLO branches off *before* XERN's
  `lower_to_stablehlo`, and *after* XERN's autodiff pass — so forward and
  backward arrive together as one graph to be placed on the wafer.
- **Secondary — StableHLO + PJRT (D4, P6).** A StableHLO importer and a PJRT
  plugin give JAX users a front door, accepting that StableHLO-sourced programs
  carry no named-index hints and will place less optimally.

---

## 5. The Fabric dialect

The Fabric dialect is the representation in which the WSE becomes visible. It
must be able to express, at minimum:

- **PE rectangles** — a region of the fabric (`x, y, width, height`) that a
  computation occupies.
- **Distributed tensor layouts** — how a logical tensor is partitioned across
  the PEs of a rectangle (which axis maps to the PE-x dimension, which to PE-y,
  what lives in each PE's SRAM).
- **Colors and routes** — the fabric wires that carry tensors between regions;
  color allocation is a finite-resource problem (the WSE has a limited number of
  routable colors).
- **DSDs** — data-structure descriptors (1D/2D/3D/4D memory and fabric vectors)
  that drive the tensor engines; the natural lowering target for tiled
  elementwise / reduction / GEMM work.
- **Dataflow tasks** — event-driven units that fire on wavelet arrival; the
  lowering target for the WSE's spatial pipeline execution model.

Passes operating on the Fabric dialect:

1. **Placement** — assign each graph op (or fused cluster) to a PE rectangle.
2. **Spatial tiling** — partition large tensors across the PEs of their
   rectangle (e.g. a `[4096, 4096]` matrix across a 32×32 PE block).
3. **Routing & color allocation** — construct routes between producer and
   consumer rectangles; allocate colors under the finite-color constraint.
4. **Pipeline scheduling** — order and overlap the spatial dataflow.

The CSL emitter then lowers a fully-placed, fully-routed Fabric module to CSL
source: a `layout.csl` (the `@set_rectangle` / `@set_tile_code` / color wiring)
plus per-PE programs. `cslc` performs the final place-and-route to an artifact.

---

## 6. Build strategy — kernel-library-anchored

Auto-placing arbitrary graphs onto a 2-D fabric with finite routing colors is
genuinely hard — it is the reason Cerebras' own production model compiler is a
large, closed effort that does **not** use CSL. The project does not bet on a
general auto-placer (D5).

Instead, it mirrors what MetalHLO actually does (custom kernels for the patterns
that matter, a generic path for the rest):

- **Hand-tuned spatial CSL templates** for the few primitives that dominate
  runtime — WSE GEMM, attention, normalization — each parameterized by
  PE-rectangle size. The Cerebras SDK already ships a proven spatial GEMM
  benchmark to start from.
- **The compiler's job is composition** — placement + routing to stitch these
  placed kernels across the wafer — plus a **generic per-PE fallback** for the
  long tail of elementwise ops.

Because CerebrasHLO consumes Xern MLIR *after* XERN's autodiff pass, the forward
and backward graphs are placed together. This is an advantage over both MetalHLO
(which punts autodiff entirely to JAX) and the closed Cerebras stack. Spatial
*backward* templates remain extra work and are deferred under D6.

---

## 7. Environment & toolchain

**The Cerebras SDK is installed and working.** The toolchain runs inside a Lima
Linux VM; macOS host shells cannot call `cslc` directly (no `singularity` on the
host) — this is the normal macOS workflow, not a blocker.

| Item | Value |
|---|---|
| SDK version | 2.10.0 (`sdk-cbcore-2.10.0-sdk-202604101435-4586d3f0d8.sif`) |
| SDK location | `/Users/pedro/programming/cerebras/sdk/` (shared host↔VM) |
| Build/sim/CI host | Lima VM **`cs_sdk`** — Ubuntu, `aarch64`, kernel 6.8, 4 CPU / 4 GiB / 100 GiB |
| Container runtime | `apptainer 1.5.0` (as `/usr/bin/singularity`) inside the VM |
| Toolchain | `cslc`, `cs_python` — host wrapper scripts that exec `singularity` against the `.sif` |
| Examples | `csl-extras-*/examples/` — tutorials + benchmarks |
| Validation evidence | ~56 SDK examples smoke-tested 2026-05-17 (gemv, pipeline, topics, FFT, BiCGStab, Cholesky, conjugate gradient, GEMM collectives, Mandelbrot, power method, PCG) — all passing; logs in `/Users/pedro/programming/cerebras/smoketest-logs/` |

**Implications for the build:**

- The `cs_sdk` VM is the build/simulate/CI host. CerebrasHLO's `cslc` driver
  invokes the toolchain either by running inside the VM or from the host via
  `limactl shell cs_sdk -- …`. The SDK directory is a shared mount, so artifacts
  cross the host↔VM boundary for free.
- The C++/MLIR compiler itself builds and unit-tests on the macOS host; only
  `cslc` place-and-route and the simulator need the VM.
- **Caveat (not a blocker):** the VM is 4 CPU / 4 GiB RAM. Fine for
  tutorial-scale fabrics; large-rectangle place-and-route and simulation
  (P3/P4) will likely need more — plan to grow `~/.lima/cs_sdk` before the
  spatial-GEMM work.
- `cslc` place-and-route is slow; artifact caching is mandatory from P1.

---

## 8. Tech stack & repository layout

**Language:** C++ / MLIR (D7) — required to consume Xern MLIR and reuse
`xatlib`. The Fabric dialect (D8) is a real MLIR dialect.

**Dependency on XERN:** CerebrasHLO depends on XERN *as a library* for the
frontend, the Xern dialect, the autodiff pass, and the `xatlib` pattern
recognizers. It does not fork them. XERN's own build stays free of the
Linux-container dependency.

Proposed layout:

```
CerebrasHLO/
├── DESIGN.md                  ← this document
├── README.md
├── docs/
├── include/cerebrashlo/
│   ├── FabricDialect/         ← the core IR (§5)
│   ├── frontend/              ← Xern MLIR importer; StableHLO importer (P6)
│   ├── passes/                ← graph optimizer, placement, routing, scheduling
│   ├── emit/                  ← CSL emitter
│   └── runtime/               ← SdkRuntime wrapper, cslc driver, artifact cache
├── lib/                       ← implementations mirroring include/
├── kernels/                   ← spatial CSL kernel-template library (§6)
├── tools/
│   └── cerebras-hlo/          ← CLI driver
├── test/
│   ├── parity/                ← numeric parity vs XERN CPU reference (simulator)
│   └── conformance/
└── bench/                     ← simulator-based benchmarks + baselines
```

---

## 9. Relationship to XERN

- CerebrasHLO consumes **Xern MLIR** emitted by XERN, intercepted *after*
  autodiff and *before* StableHLO lowering.
- XERN gains a thin hook: a `--device cerebras` (or equivalent) path that, in
  lieu of running the StableHLO/XLA/PjRt pipeline, hands the post-autodiff Xern
  MLIR module to CerebrasHLO and executes via CerebrasHLO's runtime.
- All numeric validation is against XERN's existing `CpuBackend` reference
  implementations, run on the WSE simulator.

---

## 10. Phased roadmap

| Phase | Goal | Exit criterion |
|---|---|---|
| **P0** | Environment wiring | `cslc` driver invokes the `cs_sdk` VM; a stock SDK gemv example compiles + simulates through the CerebrasHLO driver |
| **P1** | Vertical slice | Repo skeleton, Fabric dialect stub, CSL emitter for **one** primitive on a single small PE rectangle, `cslc` driver, SdkRuntime runtime, artifact cache — numeric parity vs XERN CPU reference on the simulator |
| **P2** | Graph front door | Xern MLIR importer + graph optimizer (reuse `xatlib` patterns); generic per-PE lowering for whole small programs |
| **P3** | Spatial kernel templates | Hand-tuned spatial GEMM across a PE rectangle (from the SDK GEMM benchmark), then attention + norm; rectangle-size parameterized — **proves the performance ceiling** |
| **P4** | Placement & routing | Fabric dialect's real passes: op placement, color allocation, route construction, pipeline scheduling — composing placed kernels (D5). **The research-risk phase** |
| **P5** | Scale-up | Whole transformer blocks / models on the wafer; weight residency; multi-program composition |
| **P6** | Compat front door | StableHLO importer + PJRT plugin for JAX (D4) |

De-risking principle: **P1 and P3 must prove the toolchain and the performance
ceiling before P4 is committed.**

---

## 11. Scope & risks

- **Scope.** Inheriting XERN's frontend/autodiff/`xatlib` is a large saving, but
  the net-new placement + Fabric-IR + routing layer has no MetalHLO analogue.
  Net: a comparable-to-larger compiler effort than MetalHLO (~85K LOC Swift),
  multi-quarter, with P4 carrying the genuine uncertainty.
- **P4 is research-grade.** Spatial placement/routing on a finite-color fabric
  is hard; D5 (kernel-library-anchored) is the hedge.
- **Precision.** XERN uses bf16 pervasively; WSE is f16/f32. A precision policy
  is required at P2; numerics will diverge from TPU/GPU.
- **`cslc` is slow.** Place-and-route caching is mandatory from P1.
- **VM resources.** 4 CPU / 4 GiB will not suffice for large-fabric P&R/sim;
  grow the VM before P3.
- **Hardware vs simulator.** If only the simulator is available, P3/P4
  performance numbers are cycle-estimates, not measured throughput.
- **Training.** Deferred under D6; spatial backward templates are extra work
  even though the backward *graph* is inherited for free from XERN's autodiff.

---

## 12. Memory / persisted context

The following facts are recorded in this session's project memory so they
survive across sessions (the project owner asked for them to also live here):

- **CerebrasHLO** is a standalone repository at
  `/Users/pedro/programming/CerebrasHLO`, sibling to `XERN/` and `MetalHLO/`. It
  is a Cerebras WSE compiler + runtime for XERN. It is **not** a
  `TileBackend` inside XERN (see §2) and **not** a MetalHLO clone (see §3).
- The architecture is two IRs: a graph-level optimizer reusing XERN's `xatlib`,
  over a new **Fabric dialect** that models the wafer (PE rectangles, routes,
  colors, DSDs, dataflow tasks). Primary input is **Xern MLIR**; runtime is
  **SdkRuntime** (no XLA / no PjRt backend).
- The Cerebras SDK (v2.10.0) is installed at
  `/Users/pedro/programming/cerebras/sdk/` and **works** — validated by ~56
  passing SDK example smoke-tests on 2026-05-17.
- The build / simulate / CI host is the **`cs_sdk` Lima VM** (Ubuntu, aarch64,
  apptainer 1.5.0). `cslc` / `cs_python` only run inside the VM; the macOS host
  cannot call them directly. This is expected, not a blocker.
- See the Decision log (§0) for D1–D8.
