# CerebrasHLO — Design Document

**Status:** Draft v0.6 — P0–P4 complete; multi-kernel composition (B) under way
**Last updated:** 2026-05-17
**Repository:** `/Users/pedro/programming/CerebrasHLO` (standalone, sibling to `XERN/` and `MetalHLO/`)

CerebrasHLO is a standalone compiler + runtime that takes a high-level tensor
program and executes it on the Cerebras Wafer-Scale Engine (WSE-2 / WSE-3). It
is the Cerebras analogue of `MetalHLO` (StableHLO → Apple Metal) — but, as §3
explains, it cannot be a clone of it.

> **v0.6 note.** P0–P4 are implemented: the Fabric dialect, `cerebras-hlo-opt`/
> `-translate`, the CSL emitter (kernel library: GEMM, attention, flash
> attention, RMSNorm), the routing/scheduling/color-allocation passes, the
> cslc driver + runtime. Multi-kernel composition (B) is done — the emitter
> *generates* composed on-fabric CSL: a generic graph composer for an
> arbitrary `fabric.route` DAG, plus topology-specialised fast paths (linear
> chains, fan-out, fan-in, residual). **§12.6 describes the composer and its
> remaining refinements (2-D layout, P4-driven placement).**
> Earlier decisions: D12 (Xern MLIR as textual interchange), D13 (color as an
> allocator-set attribute). Review-response history is in §16.

---

## 0. Decision log

Decisions that fix the shape of the project. *(default)* marks a choice adopted
on a recommendation that may be revisited at the noted phase.

| # | Decision | Choice | Status |
|---|----------|--------|--------|
| D1 | Standalone repository, sibling to XERN/MetalHLO | **Yes** | Confirmed 2026-05-17 |
| D2 | Build / simulate / CI host | **`cs_sdk` Lima VM** + a documented backup (§8) | Confirmed 2026-05-17 |
| D3 | Primary compiler front door | **Xern MLIR** (named indices, autodiff, sharding) | Confirmed v0.2 |
| D4 | StableHLO + PJRT front door | **Out of scope for v1.** Revisit only after the Xern MLIR path runs a real model on hardware | Deferred v0.2 |
| D5 | What CerebrasHLO *is* | **A spatial kernel composer with a placement/routing DSL** — hand-tuned spatial CSL kernels composed by a routing layer. **Not** a general auto-placer | Core architecture, v0.2 |
| D6 | Initial workload | **Inference-first**; training is a distinct workstream, not a kernel add-on (D10) | Confirmed v0.2 |
| D7 | Implementation language | **C++ / MLIR** (to consume Xern MLIR and reuse `xatlib`) | Confirmed 2026-05-17 |
| D8 | Core IR | A new **Fabric dialect** (MLIR), distinct from the front door | Confirmed 2026-05-17 |
| D9 | How placement is encoded in the IR | **Layout in types** (verifiable), **rectangle placement in attributes** (mutated in place by the placement pass), **routing & dataflow as explicit ops** | Confirmed v0.2 — see §5.2 |
| D10 | Training | A distinct workstream: stateful Fabric IR (resident weights/optimizer state) + multi-step runtime orchestration. Inheriting the backward *graph* from XERN is necessary but not sufficient | Confirmed v0.2 — see §11 |
| D11 | How kernel templates declare their interface | `fabric.kernel_decl` MLIR symbols — one parameterized symbol per kernel family; cost-model-driven variant selection; structurally verified call sites | Confirmed v0.3 — see §6.1 |
| D12 | How CerebrasHLO consumes Xern MLIR | As a **textual interchange format** — a CerebrasHLO-side import dialect mirrors the Xern op/type subset it needs. CerebrasHLO does **not** link XERN's `xern_dialect` C++ library: XERN builds against XLA's bundled LLVM, CerebrasHLO against Homebrew LLVM 22, and the two are ABI-incompatible | Confirmed v0.4 — see §10 |
| D13 | How an allocated fabric color is represented | An integer `color` attribute on `fabric.route`, set in place by the `fabric-allocate-colors` pass (mirroring how placement sets `origin`). Supersedes the §5.2 strawman's SSA-`!fabric.color`-value idea — color allocation is an in-place annotation pass, not a structural rewrite | Confirmed v0.5 — see §5.3 |

---

## 1. Executive summary

MetalHLO works because an Apple GPU is a *conventional* machine that StableHLO
already describes well: global addressable memory, an op-by-op dataflow DAG
executed over time on one device. The Cerebras WSE shares **none** of that. It
is a spatial dataflow machine — ~900,000 processing elements (PEs), each with
~48 KB of local SRAM, **no global memory**, connected by a routed,
**color-limited** on-wafer fabric (WSE-3: 24 routable colors). Different
operations literally run on different physical regions of the wafer at once.

CerebrasHLO is therefore **a spatial kernel composer** (D5). It does not attempt
general auto-placement of arbitrary graphs. It composes a library of hand-tuned
spatial CSL kernels — each with a *declared* rectangle / color / DSD interface —
by solving the bounded problem of constructing routes between them that satisfy
the color constraint. This is a different, more achievable product than a
general spatial compiler, and the doc is organized around it.

The implementation is a two-IR compiler: a graph/algebraic level (≈ MetalHLO,
reusing XERN's `xatlib`) on top, and a new **Fabric dialect** underneath that
makes the wafer explicit — PE rectangles, distributed tensor layouts, colors,
routes, DSDs, dataflow tasks. The Fabric dialect is the heart of the project
(§5); the "HLO" in the name refers only to the front door.

---

## 2. Why a dedicated compiler (and not a XERN backend)

XERN already has a backend abstraction — `TileBackend` in `xern/tile_ir/`, with
`TpuBackend`, `GpuBackend`, `NkiBackend`, `CpuBackend`. "Add a fifth backend" is
the wrong move, for two structural reasons:

1. **Granularity / memory model.** `TileIR` is a *per-fused-kernel* IR whose ops
   are `Load` (HBM→SRAM tile) / `Matmul` / `Store` (SRAM→HBM). It hard-codes the
   GPU/TPU memory hierarchy. The WSE has no HBM and no global memory; a tensor
   is *distributed across PEs*, and which PEs hold what is a placement decision
   TileIR cannot express. A `CerebrasBackend : TileBackend` could only emit a
   single-kernel program onto a tiny PE rectangle — correct, but using a
   wafer-scale machine as one small core.

2. **Composition / execution.** XERN's other accelerator backends emit a
   *fragment* (a StableHLO `custom_call` or a NEFF binary); **XLA + PjRt does
   everything else**. There is no Cerebras XLA and no Cerebras PjRt plugin. The
   composition and execution layer does not exist and must be built.

The earlier-considered `CerebrasBackend : TileBackend` is superseded — but the
low-level pieces it would have needed (a CSL emitter, a `cslc` driver, an
SdkRuntime-based runtime, a simulator parity harness) are all still required and
become **Phase 0/1 of CerebrasHLO**, not throwaway work.

---

## 3. Why MetalHLO's recipe does not transfer 1:1

| Aspect | Apple GPU (MetalHLO) | Cerebras WSE-3 (CerebrasHLO) |
|---|---|---|
| Memory | Global, addressable, unified | **No global memory** — ~900k PEs × ~48 KB SRAM; a tensor is *distributed across PEs* |
| Execution | Temporal: an op sequence on one device | **Spatial**: different ops run on different physical wafer regions concurrently |
| Dataflow | Ordered kernel launches | Event-driven wavelets over **routed, color-limited** fabric wires (24 colors) |
| What "compile" means | Fuse + select kernels | Fuse + **place kernels + construct routes + allocate colors + schedule the pipeline** |
| IR | StableHLO directly, no custom dialect | Xern-MLIR-shaped front door **plus** a new Fabric dialect |
| Runtime | Own executor over Metal, unified-memory buffers | Own runtime over **SdkRuntime** (memcpy + RPC); no XLA, no PjRt backend |
| Autodiff | Punted to JAX | Backward *graph* inherited from XERN's autodiff (forward+backward arrive together) |

MetalHLO is ~85K LOC of Swift and is itself a very large project — and it is the
*easy* case. CerebrasHLO inherits XERN's frontend, autodiff, and `xatlib`
patterns (no parser, no autodiff to write) but **adds** a custom MLIR dialect
with real passes, a color-constrained routing problem MetalHLO never had, a CSL
emitter, an artifact cache, and a runtime over SdkRuntime. See §13 for the
honest scope.

---

## 4. Architecture — a spatial kernel composer

CerebrasHLO is, end to end, **a kernel composer with a placement/routing DSL**
(D5). Stating this plainly changes what every later phase means:

- It is **not** a general spatial compiler. There is no ambition, even
  long-term, to auto-place arbitrary op graphs onto the fabric. That door is
  closed at the design phase.
- The unit of execution is a **placed kernel**: a hand-tuned spatial CSL kernel
  (§6) that comes with a *declared interface* — the PE-rectangle shape it needs,
  the distributed layout of each input/output, the colors it consumes, and the
  DSD descriptors at its boundary.
- The compiler's job is **composition**: choose which placed kernel implements
  each graph cluster, assign each kernel a concrete rectangle, and **construct
  routes between kernels that satisfy the 24-color constraint** — plus a generic
  per-PE fallback for the long tail of elementwise ops.

```
   Xern MLIR  ──────┐
 (primary front door,│
  post-autodiff, D3) ▼
        ┌───────────────────────────────────────────────┐
        │  Graph optimizer  — fusion, pattern recognition │  ≈ MetalHLO's
        │  (reuse xatlib attention/norm/matmul patterns)  │    5-phase pipeline
        └───────────────────────┬───────────────────────┘
                                ▼
        ┌───────────────────────────────────────────────┐
        │  Kernel selection — match graph clusters to     │
        │  spatial kernel templates (§6); emit fabric.    │
        │  kernel ops with declared rect/color/DSD ifaces │
        └───────────────────────┬───────────────────────┘
                                ▼
        ┌───────────────────────────────────────────────┐
        │  FABRIC DIALECT  (the core IR, §5)              │  ◄── the heart
        │  placement (attr) → route construction →        │
        │  color allocation → pipeline scheduling         │
        └───────────────────────┬───────────────────────┘
                                ▼
        CSL emitter → cslc driver (in the cs_sdk VM, P&R-cached)  ──► artifact
                                ▼
        SdkRuntime runtime  — memcpy host↔fabric, RPC, collect outputs
                              (simulator or real CS-2/CS-3)
```

Supporting components: the **spatial kernel library** (§6), the **observability
layer** (§7), a **C API**, and the **XERN integration hook** (§10).

---

## 5. The Fabric dialect

The Fabric dialect is the representation in which the WSE becomes visible. §5.1
is a concrete strawman — it *will* change, but writing it now pins down P1's
"Fabric dialect stub" as defined work and makes the phase exits in §12
evaluable.

### 5.1 Strawman: types, ops, invariants

**Types** (`.td`-defined):

| Type | Meaning |
|---|---|
| `!fabric.dtensor<elem, shape, layout>` | A distributed tensor. `layout` maps each tensor axis to a destination: PE-x, PE-y, or in-PE memory. Example: `!fabric.dtensor<f16, [4096,4096], {px=0, py=1}>` — axis 0 spread across PE-x, axis 1 across PE-y. |
| `!fabric.color` | An SSA value for an allocated fabric color (0–23 on WSE-3). Pre-allocation, routes carry a symbolic color; the color-allocation pass materializes these. |
| `!fabric.dsd<rank, kind>` | A data-structure descriptor (memory/fabric vector) at the emitter boundary; `kind ∈ {mem1d, mem2d, fabin, fabout, fifo}`. |

**Ops**:

| Op | Role |
|---|---|
| `fabric.program { ... }` | Top-level container; carries the target `fabric_dims` attribute. |
| `fabric.rect { ... }` | A region op binding its body to one PE rectangle. Carries `shape : [w,h]` (set at kernel-selection time) and, **after the placement pass, an `origin : [x,y]` attribute** (D9 — placement mutates the attribute in place, not the IR structure). |
| `fabric.dist %t {layout}` | Establish a `dtensor` from a host/graph tensor with a chosen layout. |
| `fabric.redist %dt {layout}` | Re-layout a `dtensor` (an on-fabric reshuffle; may lower to routing). |
| `fabric.route %dt : src → dst` | Move a `dtensor` from the producer rectangle to a consumer rectangle. Carries a symbolic color pre-allocation, a concrete `!fabric.color` after. |
| `fabric.kernel @tmpl(%ins) {iface}` | Invoke a spatial kernel template (§6) — the unit of composition. `iface` declares required rectangle shape, per-operand layout, and colors. |
| `fabric.task @fn {color}` | A dataflow task bound to a color; lowers to a CSL `task` + `@bind_*`. |
| `fabric.yield` | Region terminator. |

**Verifier invariants** (structural, checked on every IR mutation):

1. Every `!fabric.dtensor` value is **anchored to exactly one rectangle** —
   either by being defined inside that `fabric.rect` region, or, for
   host-boundary ops (`fabric.dist`), by an explicit `anchor` symbol-ref
   attribute naming the rectangle.
2. A value's producer and consumer must have **matching `layout`**, or be
   bridged by an explicit `fabric.redist` / `fabric.route`. (Layout lives in the
   type, so this is a verification-time check, not a runtime surprise.)
3. After color allocation: no two `fabric.route`s whose fabric segments overlap
   **and** whose timing windows overlap may share a color.
4. Each `fabric.rect`'s `shape` plus the memcpy infrastructure must fit within
   `fabric_dims`.

The **per-PE SRAM budget** (~48 KB) is deliberately *not* a structural verifier
invariant — checking it needs per-PE liveness analysis across the rectangle. It
is the output of a named **SRAM-pressure analysis pass**; the verifier only
checks that an SRAM-pressure annotation, once attached, is internally
consistent. Overflow is a typed diagnostic from that pass (§7).

**Op-level clarifications.**

- **`fabric.dist`** is a *program-level* op (not nested in a rect): it represents
  the host→fabric ingest and produces a `dtensor` anchored, per invariant 1, by
  an `anchor` attribute. `fabric.collect` is its host-egress dual.
- **`fabric.color` is an SSA value, so color allocation *inserts* the ops that
  produce it** — color allocation is therefore a **structural rewrite**, unlike
  placement (§5.2), which only mutates a `fabric.rect` attribute in place. The
  two passes' costs must not be conflated: placement is cheap and re-runnable;
  color allocation rewrites the IR.
- **`fabric.redist` always lowers to one or more `fabric.route`s** in a
  pre-color-allocation *redist-legalization* pass. Consequence: every layout
  change consumes color budget, and does so *visibly to the color allocator*.

### 5.2 Where placement decisions live (D9)

The review's sharp question — ops, attributes, or types? — is answered
deliberately, with each kind of decision in the representation that makes its
checking and mutation cheapest:

- **Distributed layout → types.** Layout mismatch between a producer and a
  consumer is the most common and most silent class of bug; putting layout in
  the type makes the verifier catch it for free.
- **Rectangle placement → attributes.** The placement pass assigns `origin` by
  mutating an attribute on `fabric.rect`. Placement is then an in-place
  annotation pass, not a structural rewrite — cheap to run, re-run, and revert.
- **Routing & dataflow → explicit ops.** `fabric.route` / `fabric.task` make
  data movement first-class: schedulable, color-allocatable, and visible to the
  observability layer.

### 5.3 Color allocation

WSE-3 exposes **24 routable colors**. Allocation is a hard, finite-resource
problem (interval-graph coloring + scheduling) and is a first-class compiler
pass, not a detail.

- **Interface.** Input: the route graph — every `fabric.route` as an edge with
  its fabric segments and a timing window from the pipeline schedule. Output:
  either a color assignment (`route → 0..23`) **or** a typed
  `ColorAllocationFailure` naming the conflicting routes and a suggested remedy
  (serialize a window, re-place a rectangle, shrink a kernel).
- **v1 algorithm.** A greedy heuristic — interval-graph coloring over
  timing windows, conflict-ordered. Not optimal; documented as such.
- **Failure is a first-class diagnostic.** Color exhaustion must surface as an
  actionable CerebrasHLO error with source mapping (§7), never as a `cslc` crash
  three layers down.

### 5.4 Precision policy

XERN uses **bf16** pervasively; the WSE is **fp16 / fp32**. This is a semantic
gap, not a calibration knob, and the policy is fixed at **P1**:

- bf16 graph inputs are **widened to fp16** at `fabric.dist` boundaries (or
  fp32 where range demands it — flagged per-op by a precision analysis).
- Matmul/reduction **accumulation is fp32**; outputs are narrowed at the kernel
  boundary per the consumer's declared layout dtype.
- Expected divergences from the XERN CPU reference are **documented per
  primitive**, and the parity harness (§12, P1) carries **explicit per-op
  tolerance bands** rather than a single global epsilon — so "numeric parity" is
  an unambiguous, non-flaky exit criterion.

### 5.5 Pipeline scheduling

Color allocation (§5.3) consumes per-route **timing windows**, so the schedule
must be representable before it runs. v1 keeps the representation minimal: a
scheduling pass annotates each `fabric.route` and `fabric.kernel` with a
**timing-window attribute** — a `[start, end]` stage interval. There is no
separate `fabric.stage` op in v1; the schedule *is* attributes, produced by the
scheduling pass and consumed by color allocation. A richer explicit schedule
representation is deferred until P4 demonstrates attributes are insufficient.

---

## 6. The spatial kernel library

Per D5, this is the dominant architecture, not a fallback. CerebrasHLO does not
generate spatial kernels from scratch; it **composes hand-tuned ones**.

- **Hand-tuned spatial CSL templates** for the primitives that dominate
  runtime — WSE GEMM, attention, normalization — each parameterized by
  PE-rectangle size and precision, and each shipping a **declared interface**
  (rectangle shape, per-operand `dtensor` layout, color count, boundary DSDs)
  that the compiler reads during kernel selection. The Cerebras SDK ships a
  proven spatial GEMM benchmark as the starting point.
- **The compiler composes** these placed kernels: kernel selection → placement →
  route construction → color allocation → schedule. P4 is exactly this
  composition over kernels with declared interfaces — a bounded problem — and
  explicitly **not** research-grade auto-placement.
- **Generic per-PE fallback** for the long tail of elementwise / shape ops that
  do not warrant a hand-tuned kernel.

### 6.1 Strawman: the kernel template ABI

Each spatial kernel template ships two artifacts — a `.csl` implementation and a
**declaration** the composer consumes. The declaration is the contract the
entire composer reads, so it gets a strawman now, the same way §5.1 gave the
dialect one (D11):

- **Declarations are MLIR symbols.** Each kernel family is a `fabric.kernel_decl`
  symbol op. The build harvests every template's declaration into a single
  registry module the composer imports. (Not external JSON — keeping the
  declaration in MLIR lets the verifier check call sites and lets the cost model
  read it natively.)
- **One symbol per family, parameterized** — not a symbol per combination:
  ```
  fabric.kernel_decl @gemm {
    params  = { precision : {f16, f32}, rect : {16x16, 32x32, 64x64} },
    inputs  = [ dtensor<precision, [M,K], {px=0,py=1}>,
                dtensor<precision, [K,N], {px=1,py=0}> ],
    outputs = [ dtensor<f32, [M,N], {px=0,py=1}> ],
    colors  = fn(rect) -> i32,        // color demand as a function of params
    csl     = "kernels/gemm.csl"
  }
  ```
  The composer instantiates a concrete variant — `@gemm<precision=f16,
  rect=32x32>` — rather than the library exporting a symbol per combination.
- **Selection is cost-model-driven, annotation-overridable.** When several
  families match a graph cluster, kernel selection queries a cost model keyed on
  the cluster shape and the device descriptor; an explicit Xern-MLIR annotation
  overrides it; ties break deterministically. The v1 cost model can be a lookup
  table seeded by P3 benchmark numbers.
- **Call sites are verified structurally.** A `fabric.kernel` call carries a
  resolved `iface`; the verifier checks it matches the resolved variant's
  declared interface exactly — operand/result count, each `dtensor` layout and
  dtype, color demand, rectangle shape. A mismatch is a compile error, not a
  `cslc` failure three layers down.

This strawman is made real as P3 builds the first templates, just as §5.1 is
made real by P1.

Because CerebrasHLO consumes Xern MLIR *after* XERN's autodiff pass, forward and
backward graphs are composed together. The backward *graph* is inherited; the
backward *kernels* are still authored spatial templates (deferred under D6/D10).

---

## 7. Debugging & observability

Spatial dataflow programs fail silently — a misrouted wavelet or a color
conflict yields garbage, not a stack trace. Observability is a first-class
deliverable, threaded through P1/P3 with its own exit criteria, and hardened in
a dedicated sub-phase (§12).

- **Source maps, end to end.** Every Fabric op carries a provenance attribute
  tracing back to its Xern MLIR op; the CSL emitter records Fabric-op → CSL-line
  mappings. A failure at any layer resolves to a source location at every layer
  above it.
- **Placement inspection.** A `cerebras-hlo` subcommand answers "where did op X
  land?" — rectangle origin, shape, neighbors, allocated colors, per-PE
  footprint — and renders a fabric map.
- **Runtime tracing.** Integrate the SDK's `sdk_debug_shell` and perfdumper:
  which tasks fired when, per-route wavelet counts, per-PE occupancy.
- **Typed compiler errors.** Color exhaustion, layout mismatch, SRAM overflow,
  rectangle-out-of-fabric — each an actionable diagnostic with source mapping,
  never a deep `cslc` crash.

---

## 8. Environment & toolchain

**The Cerebras SDK is installed and working.** The toolchain runs inside a Lima
Linux VM; macOS host shells cannot call `cslc` directly (no `singularity` on the
host) — the normal macOS workflow, not a blocker.

| Item | Value |
|---|---|
| SDK version | 2.10.0 (`sdk-cbcore-2.10.0-sdk-202604101435-4586d3f0d8.sif`) |
| SDK location | `/Users/pedro/programming/cerebras/sdk/` (shared host↔VM) |
| Build/sim/CI host | Lima VM **`cs_sdk`** — Ubuntu, `aarch64`, kernel 6.8, 4 CPU / 4 GiB / 100 GiB |
| Container runtime | `apptainer 1.5.0` (as `/usr/bin/singularity`) inside the VM |
| Toolchain | `cslc`, `cs_python` — host wrapper scripts that exec `singularity` against the `.sif` |
| Validation | ~56 SDK examples smoke-tested 2026-05-17 (gemv, pipeline, topics, FFT, BiCGStab, Cholesky, conjugate gradient, GEMM collectives, Mandelbrot, power method, PCG) — all passing; logs in `/Users/pedro/programming/cerebras/smoketest-logs/` |

**Implications:**

- The `cs_sdk` VM is the build/simulate/CI host. CerebrasHLO's `cslc` driver
  invokes the toolchain inside the VM or from the host via
  `limactl shell cs_sdk -- …`. The SDK directory is a shared mount.
- The C++/MLIR compiler builds and unit-tests on the macOS host; only `cslc`
  place-and-route and the simulator need the VM.
- `cslc` place-and-route is slow; artifact caching is mandatory from P1.
- **Resourcing.** 4 CPU / 4 GiB suffices for tutorial-scale fabrics only.
  Large-rectangle P&R/sim (P3/P4) needs more — grow `~/.lima/cs_sdk` before P3.
- **Backup plan (operational risk).** The Lima + apptainer + slow `cslc` stack
  is fragile. The documented fallback is a dedicated **Linux x86 box or a cloud
  builder** running the same `.sif`; CI must be portable to it. A wedged CI
  during P0/P1 is a tracked risk, not an accepted one.

---

## 9. Tech stack & repository layout

**Language:** C++ / MLIR (D7). The Fabric dialect (D8) is a real MLIR dialect.

**Dependency on XERN:** CerebrasHLO consumes XERN's *output* — Xern MLIR — as a
**textual interchange format**, not by linking XERN's C++ libraries (D12, §10).
XERN's frontend and autodiff still do the heavy lifting upstream; CerebrasHLO
re-declares the Xern op/type subset it needs as an import dialect. This keeps
the two builds — XERN on XLA's bundled LLVM, CerebrasHLO on Homebrew LLVM 22 —
fully decoupled.

Layout follows **standard MLIR conventions** so anyone with MLIR muscle memory
navigates it natively:

```
CerebrasHLO/
├── DESIGN.md / README.md / docs/
├── include/cerebrashlo/
│   ├── Dialect/Fabric/IR/         ← FabricDialect.td, FabricOps.td,
│   │                                FabricTypes.td, FabricAttrs.td
│   ├── Dialect/Fabric/Transforms/ ← placement, routing, color allocation,
│   │                                scheduling passes
│   ├── Frontend/                  ← XernImporter (StableHLO importer: out of v1)
│   ├── Emit/                      ← CSL emitter
│   ├── Runtime/                   ← SdkRuntime wrapper, cslc driver, artifact cache
│   └── Debug/                     ← source maps, placement inspection, tracing
├── lib/                           ← implementations mirroring include/
├── kernels/                       ← spatial CSL kernel-template library (§6)
├── tools/cerebras-hlo/            ← CLI driver + cerebras-hlo-opt
├── test/
│   ├── Dialect/Fabric/            ← IR / verifier / pass tests (lit)
│   ├── parity/                    ← numeric parity vs XERN CPU reference
│   └── conformance/
└── bench/                         ← simulator-based benchmarks + baselines
```

---

## 10. Relationship to XERN

CerebrasHLO consumes **Xern MLIR** — XERN's intermediate representation — as a
textual interchange format (D12).

**The interception point — pinned.** XERN's `xernc` runs this pass order
between "AST → Xern MLIR" and StableHLO (`xern/tools/xernc.cc:955–970`):

```
autodiff → xat-decompose → xat-quantize-kv-cache
  → LowerMeshToSdy → ShardingGate → LowerShardingToSdy
  → FsdpLifecycle → RingAttention → ManualComputation
  → [xat late pipeline: xat-lower-causal → xat-tile-fusion
                        → xat-lower-to-stablehlo]
  → LowerToStableHlo
```

CerebrasHLO intercepts **after `ManualComputationPass` and before
`xat-lower-causal`**. At that boundary: autodiff is done (forward+backward are
one graph), mesh/sharding is lowered to the SDY dialect, and **no kernel body
has been lowered to TileIR or StableHLO** — the module is still Xern + SDY ops.
TileIR for `@kernel_impl` kernels is a separate AST→TileIR transform and never
appears in this pipeline, so there is nothing to bypass.

**The dump hook — landed in XERN.** `xernc lower --stop-after=manual-computation`
halts the lowering pipeline right after `ManualComputationPass` and prints the
module as Xern MLIR in **generic op form** (`"dialect.op"(operands) <{attrs}>`)
— the dialect-agnostic interchange the importer below parses without linking
XernDialect. Verified front to back: `examples/00_matmul.xern` → `xernc` dump
→ `--xern-to-fabric` → `cerebras-hlo-translate` → CSL → `cslc` → a compiled
WSE artifact. (On the XERN side, on the `xern-cerebras` branch.)

**The import dialect.** To parse the dumped Xern MLIR, CerebrasHLO registers a
CerebrasHLO-side mirror of the Xern op/type subset it needs — `!xern.tensor`
(named-index tensors via `#xern.index`) is a real type; the Xern *ops* are
parsed generically (D12), so no XERN C++ is linked.

**Multi-op lowering — done.** The `--xern-to-fabric` pass lowers a `xern.kernel`
of N operations into an N-rectangle Fabric program: one `fabric.rect` +
`fabric.kernel` per op, with each op's result threaded into the rectangles that
consume it. The supported ops map operand-order-preserving onto the kernel
library — `xern.contract → @gemm`, `xern.rmsnorm → @rmsnorm`, `xern.add → @add`,
`xern.gelu → @gelu`, `xern.attention → @attention`; graph inputs (kernel block
arguments) become `fabric.dist` host-ingest ops. The lowered program flows
straight through route insertion and the composer, so an arbitrary supported
Xern graph becomes composed on-fabric CSL. A graph input shared by several ops
yields one `fabric.dist` per consumer; the composer loads it onto each
consuming PE and routes such a program to the generic graph composer. Examples:
`p2_multiop` (a matmul→rmsnorm MLP-block fragment), `p2_shared`
(`y = (A@B) + (A@C)`, with `A` shared), `p2_ffn` (a transformer FFN block
`y = gelu(x @ W1) @ W2`), `p2_ffn_bf16` (the same in bf16), and
`p2_transformer` (a full pre-norm transformer layer — attention and FFN
sublayers with norms and residuals, 12 ops) run end to end from Xern MLIR. The front door preserves the tensor element type; a bf16
dtensor routes the program to the generic composer, which records the
per-tensor host dtype in the manifest while the device CSL stays f32 (§5.4 —
bf16 is widened on-device, the runtime rounds at the host boundary).

**SDY ingestion — done.** A real `xernc` dump is *faithful*: it keeps the full
`sdy.mesh` op and the `#sdy.sharding` attributes (XERN feeds many backends and
never strips sharding). Two things follow. First, a sharded dump must *parse*:
`-allow-unregistered-dialect` covers unknown ops but not pretty-form dialect
*attributes*, so CerebrasHLO registers a minimal `sdy` import dialect (D12,
mirroring `xern`) — the `sdy.mesh` op is parsed generically, and `#sdy.mesh`
/ `#sdy.sharding` are real attributes with hand-written parsers (their nested
grammar — `"name"=N` pairs, brace-delimited per-dimension axis lists — cannot
be a TableGen `assemblyFormat`). Second, `--xern-to-fabric` *consumes* the
sharding — but the mapping is **semantic, not mechanical** (§17.2,
[[cerebras-execution-model]]): Cerebras scales by weight streaming + pure data
parallelism (one layer on the whole wafer, no tensor/model parallelism), so
XERN's logical device-mesh axes live at a different abstraction level than the
within-wafer `dtensor` layout. The front door reads XERN's native
`arg_shardings` (plain builtin attrs, named indices — the friendlier source)
with axis sizes from `sdy.mesh`, **classifies** each sharded graph input
(`kind="fsdp"` → data-parallel; any other `shard` → tensor/model-parallel),
records the classification, factor and decision as a `xern.sharding_intent`
attribute on the `fabric.program`, and deliberately leaves every dtensor
**unsharded** — `fabric-assign-layouts` re-decides the within-wafer layout.
The recorded intent makes the drop auditable rather than silent. Example:
`p2_sharded` (a `model`-axis tensor-parallel matmul) runs end to end from a
real sharded XERN dump. Honouring a shard as a within-wafer tiling hint is a
later workstream.

**Real-dump ops — done.** Beyond the primitive compute ops, a real xernc
dump carries more op kinds, all now handled by `--xern-to-fabric`:

- **`xern.unary`** — XERN emits an activation as one `xern.unary` op tagged
  with an `op_kind`, not a distinct op per activation. The importer dispatches
  on `op_kind`: `gelu` keeps its own `@gelu` kernel (every composer path uses
  it), and `relu`/`silu`/`sigmoid`/`tanh`/`exp`/`neg`/`abs`/`rsqrt`/`sqrt`/
  `sign` share one parametrised `@activation` kernel that carries the
  `op_kind`. CSL `<math>` has only `sig` and `invsqrt_f32`, so `tanh`/`exp`
  use the sigmoid identities (`tanh z = 2·sig(2z)−1`, `exp z = 1/sig(−z)−1`);
  a kind with no CSL form (`log`, `sin`, `cos`, `tan`, `expm1`, `log1p`,
  `ceil`, `floor`, `round`, `cbrt`, `is_finite`, `clz`, `population_count`,
  …) is a typed error.
- **`xern.elementwise`** — a binary elementwise op dispatched on `op_kind`:
  `add` reuses the `@add` kernel, `sub`/`mul`/`div` take new `@sub`/`@mul`/
  `@div` graph-composer kernels (a per-element scalar pass; both operands are
  row activations, sharing every named index). Any other `op_kind` is a typed
  error.
- **`xern.reduce`** — over the trailing index. A shape-preserving
  **softmax** (`kind = softmax`) lowers to `@softmax` — a row-wise,
  max-shifted softmax (CSL `<math>` has no `exp`, so `exp(z) = 1/sig(-z) - 1`,
  the form the attention kernel already uses). The **rank-reducing kinds**
  `sum`/`mean`/`max`/`min` lower to `@reduce` — one scalar per row, the
  trailing index dropped from the xern type; the dtensor is `[R,1]` so the
  graph composer (which needs 2-D kernel outputs) accepts it. Other kinds
  (`prod`/`log_softmax`/`cumsum`/…) and non-trailing reductions are a typed
  error.
- **The shape ops** — `xern.reshape`, `xern.transpose`, `xern.broadcast` —
  each lowers to a single-PE buffer transform: `@reshape` is a flat copy (a
  reshape preserves row-major order, so the only requirement is an equal
  element count); `@transpose` is an N-D permutation (rank 2–6) — the kernel
  walks the result's coordinates with a rank-deep loop nest and re-strides
  into the row-major input, so any valid permutation works, including the
  attention head-split swap `[B,S,H,D] → [B,H,S,D]`; `@broadcast` runs in
  one of two modes — leading new axes tile the input buffer (`result[i] =
  input[i % inCount]`, the input is the result's trailing suffix), trailing
  new axes repeat each element (`result[i] = input[i / repeat]`, the input
  is the result's leading prefix — the shape a `@reduce` result broadcasts
  back through).
  A graph with any shape op is not row-replicated — the shape ops re-arrange
  or re-stride rows, so splitting rows across PE bands would be incorrect.
- **`xat.rope_apply`** — rotary positional encoding (rotate-half). The
  ternary op `(input, cos, sin)` lowers to a `@rope` graph-composer kernel:
  the trailing (head) dimension splits in half and each half mixes with the
  other through the per-position `cos`/`sin` tables. Input, cos, sin and the
  result must share a shape with an even head dimension.
- **`xern.slice`** — a strided window. `@slice` lowers a per-dimension
  `start`/`limit`/`stride` to a window on the 2-D collapsed `[R,C]` view:
  either a rank-2 input (an arbitrary row+column window) or a rank-N input
  with every leading dimension taken whole (a trailing-axis window — the
  fused-QKV split). A window that the collapse cannot express is a typed
  error.
- **`xern.concatenate`** — `@concat` joins 2 or 3 inputs along the collapsed
  view's row axis (the first dimension — a flat buffer stack) or its column
  axis (the last dimension — a per-row interleave, e.g. re-fusing QKV). A
  join along a middle dimension is a typed error.
- **`xern.gather`** — the general StableHLO gather, supported for the
  **embedding-lookup pattern** only: a rank-2 table `[V,D]` indexed by a
  row-wise id vector, `result[t,:] = table[ids[t],:]` (`slice_sizes [1,D]`,
  `collapsed_slice_dims [0]`). `@gather` is a single-PE kernel; the table is
  replicated and the id vector is the row activation. Ids are host-supplied
  as f32 (embedding ids are small integers, exact in f32 — the device has
  no integer host buffer); the kernel truncates each to a row index. Any
  other gather shape is a typed error.
- **`xern.scatter`** — the mirror of the gather, supported for the
  **row-scatter pattern**: a rank-2 base `[V,D]` with whole rows overwritten
  at indexed positions, `result[v,:] = operand[v,:]` except
  `result[ids[t],:] = updates[t,:]` (`inserted_window_dims [0]`,
  `scatter_dims_to_operand_dims [0]`). `@scatter` is a single-PE kernel — it
  copies the base, then writes the update rows; the indices are f32 like the
  gather's. The KV-cache write. An accumulating or windowed scatter is a
  typed error.
- **The ternary elementwise ops** — `xern.select` and `xern.clamp` — take
  the `@select` (`P ? A : B`, predicate treated as `P != 0`) and `@clamp`
  (`max(lo, min(x, hi))`) kernels. All three operands and the result share
  one shape; broadcasting a scalar bound is the caller's responsibility
  (insert a `xern.broadcast` first).
- **`xern.pad`** — `@pad` lays the input into a larger, value-filled buffer.
  Only the leading and trailing dimensions may be padded (interior dims must
  be unpadded on both sides — the 2-D collapse loses the per-axis position
  info otherwise); `interior_padding` must be zero; `padding_value` must be
  a `xern.constant` scalar (its value is baked into the kernel).
- **`xern.reverse`** — `@reverse` flips along the given dimensions on a
  rank-1..6 tensor, walking the result with a rank-deep loop nest and
  reflecting each flipped axis's index.
- **`xern.one_hot`** — `@one_hot` expands labels[…] → result[…, num_classes]
  with `result[i, c] = (c == labels[i]) ? 1 : 0`. The new axis must be the
  trailing dim; labels are f32 (small integers, exact in f32).
- **Quantization / precision-tag ops** — `xat.quantize`, `xern.quantize`,
  `xern.dequantize`, `xern.uniform_quantize`, `xern.uniform_dequantize`, and
  a same-element-type `xern.convert` — all fold to identity. The device is
  f32-only, so the host boundary is the precision boundary; an actual
  precision-changing variant is a typed error.
- **`xern.custom_call{call_target_name = "sc_embedding_lookup"}`** — the
  Sparsecore embedding lookup (recsys / quantized-embedding examples).
  Decomposed at the importer into `gather + transpose + reduce`: gather
  each id's row, transpose to put the MaxIds axis trailing, reduce with
  the combiner from `backend_config`'s leading token (`sum` / `mean` /
  `max`). The special types `xern.embedding_table` and `xern.sparse_batch`
  are accepted by the import dialect as aliases of `xern.tensor`; the
  `builtin.unrealized_conversion_cast` ops that XERN inserts to wrap a
  `xern.tensor` as one of these specialised types fold to identity. Other
  `call_target_name`s are typed errors.
- **`xern.iota`** and **`xern.rng`** — both are deterministic from attrs
  (rng takes two scalar `xern.constant` bounds plus a `distribution` —
  `uniform` or `normal`). The importer evaluates them at compile time and
  emits a `xern.constant` with the materialised dense buffer; the host
  receives the values via `xern.host_constants` like any other constant.
  rng uses a per-op-counter-seeded `std::mt19937` so two rngs in one program
  differ but the same dump is reproducible. Polymorphic results need
  `--index-sizes`; an unknown distribution is a typed error.
- **Two normalisations of decomposed graphs** — the import pre-pass also
  reshapes the IR so the downstream kernels (which assume single-axis
  trailing reduce, prefix/suffix broadcast) accept patterns XERN emits
  after its own decompositions:
  - **Multi-axis trailing reduce** (`xern.reduce` over the last *k* indices,
    as in groupnorm) — rewritten to a free `xern.reshape` flattening the
    *k* trailing axes into one synthetic `__rd_flat_*` index, followed by a
    single-axis reduce. Row-major preserves correctness.
  - **Interior-axis broadcast** (input indices are a contiguous *middle*
    slice of the output's, e.g. `[C] → [B, C, S]` for per-channel γ/β)
    — split into two existing-mode broadcasts: first add the trailing axes
    (input is a leading prefix → trailing/repeat mode), then the leading
    axes (intermediate is a trailing suffix → leading/tile mode).
- **Flash / causal-flash attention** — `xat.flash_attention` and
  `xat.causal_flash_attention` route to `xat.attention` (the math is
  identical — tile-loop predication is the kernel's responsibility). A
  causal variant carries the `causal` attr; `sliding_window` is rejected.
- **`xat.rms_reduce`** routes to `@rmsnorm` directly (same semantics:
  `x · rsqrt(mean(x²) + ε) · weight`).
- **`xat.fused_qks`** — `@qks` fuses the QK^T contraction and the row-wise
  softmax (the first half of attention, without the V multiply).
- **`xat.fused_rms_scale`** — `@rms_scale` is rmsnorm followed by a
  per-feature scale in one tile loop.
- **`xat.scaled_matmul`**, **`xat.dequant_matmul`**, **`xat.fused_lora_matmul`**
  — decomposed at the importer into existing kernels rather than fused into
  one. `scaled_matmul(lhs, rhs, ls, rs)` becomes
  `(lhs · broadcast(ls)) @ (rhs · broadcast(rs))` (5 ops: 2 broadcasts,
  2 muls, a contract). `dequant_matmul(lhs, W_q, scale, zp)` becomes
  `lhs @ ((W_q − broadcast(zp)) · broadcast(scale))` (5 ops). `fused_lora_matmul(x, W, A, B, α)` becomes `x@W + α · (x@A)@B` (7 ops:
  3 contracts, a scalar `xern.constant` for α, a broadcast, an
  elementwise mul, and an add). The scales / zero-points may be scalar
  (rank 0) or per-channel (rank 1) — the existing broadcast handles both;
  per-block (rank ≥ 2) is a typed error, as is LoRA without an `alpha`
  attribute.
- **`xat.fused_geglu`** — decomposed into 5 ops: `contract(x, w_g)` →
  `gelu` → `contract(x, w_v)` → elementwise `mul` → `contract(gate, w_d)`.
  A sibling of `@swiglu` with gelu instead of silu.
- **`xat.fused_norm_residual_matmul`** — the canonical Transformer
  prologue (residual-add → norm → matmul) decomposed into 3 ops: an
  elementwise `add`, then either `xat.rms_reduce` → `@rmsnorm` or
  `xat.layernorm_reduce` → `@layernorm` (depending on the `norm_kind`
  attr), then a `contract` against the projection weight. An unknown
  `norm_kind` is a typed error.
- **`xat.matmul_with_index_lookup_add`** — `y = lhs @ rhs + table[indices]`
  decomposed into 3 ops: a `contract`, the embedding-pattern `gather`, and
  an elementwise `add`. The lookup pattern matches the `@gather` kernel's
  constraints (rank-2 table indexed by a row-wise id vector).
- **`xat.groupnorm_reduce`** — channels-last GroupNorm decomposed into a
  long chain that reuses `xern.reshape`/`xern.reduce`/`xern.broadcast`/
  `xern.elementwise`/`xern.unary`. The trick is to *reshape* `[…, C]` to
  `[M·G, C/G]` (free buffer relabel), do per-row mean/variance over the
  trailing `C/G` axis with the rank-reducing `@reduce` and the trailing
  broadcast, normalise with an `rsqrt`, reshape back, and apply
  `gamma`/`beta` with the suffix broadcast. `num_groups` must divide the
  trailing channel dim.
- **`xern.collective`** — an FSDP all-gather / gradient all-reduce. These are
  cross-system orchestration ops, the same SwarmX-level concern SDY ingestion
  drops for data-parallel sharding. CerebrasHLO compiles one wafer, where the
  tensor is whole, so a shape-preserving collective is folded to identity
  (its result aliased to its operand); a shape-changing one is a typed error.
- **`xern.constant`** — the WSE has no device-resident constant (weights
  stream from the host), so a constant lowers like a graph input — a
  host-ingest `fabric.dist` named `k0, k1, …` — with its value recorded on
  the program as `xern.host_constants`.
- **`xern.call`** — kernel composition. The callee kernel body is inlined at
  the call site, recursively, flattening a call-structured composite (XERN's
  `megatron_ffn` → `column_parallel`/`row_parallel` pattern) to one graph of
  primitive ops. Compute-kernel selection unwraps the `main` driver to the
  kernel it calls, else picks the highest-`diff_order` entry kernel.

End-to-end examples: `p2_collective` (an FSDP-all-gathered weight),
`p2_call` (a feed-forward block written as a composite kernel,
`ffn`→`proj_in`/`proj_out`, inlining to a gemm→gelu→gemm graph), and
`p2_softmax_gate` (a gated-softmax graph — `S = X@W; P = softmax(S);
D = P-gate; G = D*gate; Y = G+S` — exercising `xern.reduce` and the
`xern.elementwise` sub/mul/add ops), `p2_shape_ops` (`Xf = reshape(X);
S = Xf@W; Sb = S + broadcast(bias); Y = transpose(Sb)` — the three shape
ops), `p2_rope` (`Q = X@Wq; Qr = rope(Q,cos,sin); Y = tanh(Qr) +
silu(Q)` — RoPE and the unary activations), `p2_qkv_split`
(`QKV = X@Wqkv; Q,K = slice(QKV); Y = concat(Q+K, K)` — slice and
concatenate), `p2_embedding` (`E = gather(table,ids); Y = E@W1 +
E@W2` — an embedding lookup), `p2_head_split` (`Xt = transpose(X,
[0,2,1,3]); Y = Xt@W1 + Xt@W2` — a rank-4 head-split transpose), `p2_kv_scatter`
(`P = X@W; updated = scatter(base,pos,P); Y = updated + base` — a KV-cache
write), `p2_mean_center` (`mu = mean(X over D); Y = X -
broadcast(mu)` — a rank-reducing reduce and the trailing broadcast that
fans the result back), `p2_select_clamp`
(`S = X@W; C = clamp(lo,S,hi); Y = select(gate, C, X)` — the ternary
elementwise ops), `p2_dequant_matmul` (`y = X @ ((W_q − zp) · scale)`
— a weight-only dequantised matmul, the `xat.dequant_matmul`
decomposition), and `p2_fused_geglu` (`y = (gelu(x@wg) * (x@wv)) @ wd`
— the GeGLU MLP block, decomposed into 5 graph-composer kernels). All
run end-to-end on the simulator.

**Deliberately unsupported for inference (cleanly errored).** A residual
set of ops needs deeper rewrites we have not done and isn't a
non-training-transformer concern: `xern.convolution`, `xern.sort`/
`argsort`, `xern.fft`/`cholesky`/`qr`/`triangular_solve`,
`xat.varlen_flash_attention`, `xat.paged_attention(_verify)`,
the MoE ops (`moe_dispatch`/`moe_capacity_bucket`), `xern.custom_call`
targets other than `sc_embedding_lookup`, the dynamic-shape ops (`dynamic_slice`/`dynamic_update_slice`/
`dynamic_reshape`/`dynamic_broadcast_in_dim`/`dynamic_pad`/`dynamic_gather`/
`dynamic_iota`/`dynamic_conv`/`real_dynamic_slice`/`get_dimension_size`/
`set_dimension_size`), and the complex / bit-level ops (`complex`/`real`/
`imag`/`bitcast_convert`/`reduce_precision`). Training/control-flow ops
remain out of scope by design (§11).

**Monomorphisation — `--index-sizes`.** A CSL kernel is fixed-size, so every
tensor index needs a concrete size. A dump produced from a program with a
concrete entry point already carries them (XERN's shape propagation
concretises a kernel called with concrete operands — the `00_matmul` path);
a shape-polymorphic dump — XERN named indices left dynamic (size `-1`), e.g. a
kernel library checked but never run — does not. The `--xern-to-fabric` pass
takes an `--index-sizes=Name=Size,…` option that binds each free index name
to its deployment size. Indices resolve **by name** — one size per name across
the whole program — so the importer also unifies the concrete sizes already
in the dump, reports a conflict if the flag and the dump disagree, and emits
a typed error naming any still-unbound dynamic index. `examples/p2_polymorphic`
is a megatron-style FFN of shape-polymorphic kernels that `--index-sizes`
monomorphises and runs end to end. (A real *workload* dump is already
concrete — a deployment fixes batch/seq/hidden — so the flag is for genuinely
polymorphic library/demo dumps. The longer-term ideal is a `xernc`
shape-binding option, so XERN's type checker validates the bound shapes.)

**Batched contracts.** A transformer activation is N-D — `[Batch, Seq, Dim]`
— but a CSL kernel is 2-D. A tensor with batched leading dimensions collapses
to `[prod(leading), last]`: a contract or elementwise op on it is the same op
on that 2-D view, the row-major element order unchanged (a free reshape). So
`[Batch,Seq,Dim] @ [Dim,Hidden]` lowers to a 2-D `[Batch*Seq,Dim] @
[Dim,Hidden]` gemm. A `xern.contract` is validated as a batched matmul — a
single contracted index that is operand 0's trailing index and 2-D operand
1's leading index; a leading-index contraction (a backward-pass weight
gradient) or a non-2-D weight is a typed error, not a silent miscompile.

With this, the front door handles a real, unmodified xernc dump of XERN's
`14_megatron_tp` — shape-polymorphic, call-structured, SDY-sharded *and*
batched. `examples/p2_megatron` runs it end to end on the simulator.

**xat ingestion (stage 1).** Attention is not a single op at the interception
point: XERN's `xat-decompose` pass runs *before* it, so a real attention dump
arrives as the **`xat` dialect** — XERN's transformer-accelerator dialect. A
minimal `xat` import dialect (just `allowUnknownOperations()` — `xat` ops
reuse `!xern.tensor`, no mirrored types) lets such a dump parse. Stage 1 then
handles the decomposed-attention path: `xat.quantize` (a KV-cache precision
op — the device is f32) folds to identity, and the `xat.qk_contract →
xat.softmax_reduce → xat.sv_contract` triple fuses into one `xat.attention`,
lowered to the `@attention` kernel. The QK^T `scale` rides onto the
`fabric.kernel`; the emitter bakes it in (default `1/sqrt(D)`) and records it
in the manifest. With BatchHeads bound to 1 (via `--index-sizes`), the 3-D
`[BatchHeads,Seq,HeadDim]` tensors collapse to plain 2-D attention;
`examples/p2_attention` runs XERN's `44_attention_smoke` end to end.

**Batched attention (stage 1b).** A `xat.attention` whose operands carry a
BatchHeads leading dimension > 1 is N independent 2-D attentions — one per
(batch × head) slice. It is emitted on a `[T,1]` PE strip: the generic 2-D
collapse folds the batch into the rows (`[T,S,D] → [T*S,D]`), the importer
puts the kernel on a `[T,1]` rectangle, and the emitter's `emitBatchedAttention`
splits it back — PE *t* runs the proven 2-D attention body on slice *t*, no
inter-PE routing. Every operand is `tiling: "rows"`, so the host slab
distribute/gather is the row-tiled path. `examples/p2_attention_batched` runs
`44_attention_smoke` with BatchHeads = 4 across a 1×4 PE strip.

**Stage 2** takes the remaining `xat` ops one at a time. First: **`xat.layernorm_reduce`** → a new single-PE `@layernorm` kernel — a 3-operand norm
(X, gamma, beta), `y = (x − mean)/√(var+eps)·gamma + beta`, mirroring the
`@rmsnorm` template with mean-centring and a beta bias. The norm is per-row,
so a 3-D `[BatchHeads,Seq,FeatureDim]` input collapses cleanly to a 2-D norm;
the `epsilon` rides onto the kernel. `examples/p2_layernorm` runs XERN's
`40_layernorm_smoke` end to end. Next: **`xat.fused_matmul`** → a new
single-PE `@linear` kernel, `Y = activation(A @ W + bias)` — a 3-operand
fused matmul whose 1-D bias broadcasts over the rows in the gemm epilogue
(`activation_kind` carried onto the kernel; `none`/`gelu`). `examples/p2_linear`
runs XERN's `42_fused_matmul_smoke`. Then **`xat.fused_swiglu`** → a new
single-PE `@swiglu` kernel — 4 operands (X and three weight matrices),
`Y = (silu(X@W_gate) · (X@W_up)) @ W_down`, the two projection stages fused
through a `[B*I]` intermediate. `examples/p2_swiglu` runs XERN's
`43_fused_swiglu_smoke`. Then **4-D attention**: XERN's forward attention
kernel is the decomposed triple on 4-D `[Batch,Seq,Heads,HeadDim]` tensors.
Attention is independent per (batch × head), but a `(batch,head)` slice is
strided in that layout, so the front door extends the stage-1b strip to rank
4 — `T = Batch*Heads` slabs — and tags the kernel `xat.batch_heads`; the
runtime transposes Q/K/V to a contiguous `[Batch,Heads,Seq,HeadDim]` batch
before the slab distribute. `examples/p2_fused_attention` runs XERN's
`01_attention` end to end. Finally **`xat.fused_attention_masked`**: it and
`xat.fused_attention` collapse to `@attention` (Q/K/V are operands 0..2;
only result #0 is used — the `lse`/`max` stats feed only the backward pass).
A `mask_pattern = "causal"` masked op carries a `causal` flag onto the kernel
— the attention emitters mask scores where the key index exceeds the query
index — and its redundant explicit mask/bias operands are dropped.
`examples/p2_masked_attention` runs a causal-masked attention end to end.

This completes **xat ingestion**: the front door consumes every `xat` op a
real XERN transformer dump carries.

**Spatial lowering.** Coverage is done; performance is the next axis. The
front door's kernels had all been single-PE — correct, but the wafer idle.
`--gemm-grid=P` starts the spatial path: a standalone matmul (the whole
compute kernel is one `xern.contract`) is emitted on a P×P PE rectangle
running the SUMMA template — the SDK `gemm-collectives_2d` kernel verbatim
(D5) — so the P3 exit metric (≥80 % of SDK GEMM) is met by construction.
`examples/p2_spatial_gemm` runs a 64×64 matmul across 64 PEs.

`--row-tiles=T` is the composed-graph counterpart: a multi-op graph is
**row-replicated** — every activation dtensor gains a `shard [T,1]` layout,
and the §17 composer spreads the whole graph across T independent PE bands,
each running it on M/T rows (weights replicated, intermediates on-fabric
within a band). This is batch parallelism — how the WSE scales. The front
door classifies operands (activation vs replicated weight); a graph
containing attention is a typed error, since attention couples rows (a
batch-aware split is a later increment). `examples/p2_row_tiled` runs a
matmul→rmsnorm graph across 4 PE bands.

**Automatic layout selection.** `P` and `T` are no longer flags — the front
door re-decides the layout from the problem dimensions (§17.2): a standalone
matmul large enough to be worth it gets a P×P SUMMA rectangle, a composed
graph gets row-replicated across T bands, with `P`/`T` the largest factor
leaving each PE a ≥16-wide slab of work (below that the overhead dominates,
so a small program stays single-PE — no existing example is disturbed).
`--gemm-grid` / `--row-tiles` are overrides. `examples/p2_auto_layout` is a
64-row FFN that auto-row-replicates with no flag.

**2-D spatial stages — slice 1.** A P×P GEMM stage inside a composed graph
needs to route an intermediate between PE *tiles*, not single PEs — §17's
remaining hard part. The first slice is the **2-D on-fabric relayout**: a
tensor block-distributed `shard [P,P]` over a P×P tile is gathered onto
PE(0,0) by chaining the P² PEs in boustrophedon (snake) order — the same
linear gather chain as the 1×T strip relayout, only the colour routes differ.
`examples/p2_block_relayout` runs a 4×4-tile gather on-fabric. P²−1 hop
colours bound it to P ≤ 5 (a two-phase gather lifts that).

The mirror — **slice 1b**, the `[] → [P,P]` scatter — streams a tensor from
PE(0,0) block by block along the same snake; `examples/p2_block_scatter` runs
it. With both, a tensor moves on-fabric in either direction between a single
PE and a P×P block tile — the routing primitive a spatial stage needs.

From here: slice 2 — a spatial GEMM stage inside a composed graph, bracketed
by these scatter/gather relayouts; then slice 3 (stages stay distributed);
and the SDY sharding intent as an extra layout hint.

**XERN-side hook.** XERN gains a thin `--device cerebras` path that dumps the
intercepted module and invokes CerebrasHLO's runtime instead of XLA/PjRt.

All numeric validation is against XERN's `CpuBackend` reference, on the WSE
simulator, with the §5.4 tolerance bands.

---

## 11. Training is a separate workstream (D10)

"The backward graph is inherited for free from XERN's autodiff" is true and
worth having — but it is the *graph*, not the *runtime model*. Training adds two
layers that inference does not need:

- **Stateful Fabric IR.** Weights and optimizer state must be **resident on the
  fabric across many steps** (a persistence attribute / `fabric.resident`
  notion), with gradient accumulation across micro-batches.
- **Multi-step runtime orchestration.** A step loop, host↔fabric weight sync,
  and periodic checkpointing back to host.

This is a P5 workstream in its own right; P5/P6 must not assume training is a
small lift on top of inference.

---

## 12. Phased roadmap

| Phase | Goal | Exit criterion |
|---|---|---|
| **P0** | Environment + **runtime-first milestone** | `cslc` driver invokes the `cs_sdk` VM; **a stock SDK GEMM binary executes end-to-end through CerebrasHLO's *own* SdkRuntime wrapper** — *before any compiler code*, so runtime correctness is proven independently of compiler correctness |
| **P1** | Vertical slice | Fabric dialect per the §5.1 strawman (types, ops, verifier invariants); CSL emitter for **one** primitive on a single PE rectangle; `cslc` driver + artifact cache; §5.4 precision policy implemented; **numeric parity vs XERN CPU reference on the simulator with explicit per-op tolerance bands**; source maps wired end to end (§7), gated concretely: **given a color-exhaustion, layout-mismatch, or SRAM-overflow failure, a user can locate the offending Xern MLIR op without reading CSL** |
| **P2** | Graph front door | Xern MLIR importer + graph optimizer (reuse `xatlib`); **interception point pinned against XERN's pass manager** (§10); generic per-PE lowering for whole small programs |
| **P3** | Spatial kernel templates | Hand-tuned spatial GEMM across a PE rectangle, then attention + norm. **Concrete exit:** the spatial fp16 GEMM reaches **≥ 80% of the SDK's bundled GEMM benchmark throughput** at matched matrix shape and rectangle size on the simulator cycle model (soft target, ratified at P0 against measured SDK numbers). Placement inspection + tracing (§7) usable on this kernel |
| **P4** | Composition: routing & color allocation | Given pre-placed `fabric.kernel`s with declared rectangle/color/DSD interfaces, **construct routes and allocate colors under the 24-color constraint** (§5.3); pipeline scheduling. **Not** auto-placement. Color exhaustion is a typed, source-mapped error |
| **P5** | Scale-up + **training workstream** | Whole transformer blocks on the wafer; stateful Fabric IR + multi-step runtime (D10/§11); weight residency and host↔fabric sync |
| **(out of v1)** | StableHLO + PJRT front door | **Deferred (D4).** Revisit only after the Xern MLIR path runs a real model on hardware |

### 12.6 The general composed-CSL generator

The §3 "whole-program assembler" is **built**: a generic graph composer that
turns an arbitrary `fabric.route` DAG into composed on-fabric CSL, plus four
topology-specialised composers kept as fast paths for the common shapes.

**The generic graph composer** (`emitGraphPipeline`) is the general case. It
places rect *i* at snake position *i* on a W×H **boustrophedon** PE grid
(W ≈ √n; even rows run left-to-right, odd rows right-to-left), so rect *i*+1 is
always physically adjacent to rect *i* — the program order still maps to a
contiguous path, just one that turns at row ends. It assigns one color per
`fabric.route` and emits each PE's recv/kernel/send generically: a PE receives
its incoming routes (a 2-way barrier when it has two), runs its kernel body,
and sends its result on each outgoing route; a color is forwarded along the
snake by the PEs between its endpoints (EAST/WEST within a row, SOUTH at a
turn). Trailing grid cells get idle filler tiles. Kernels are
`@gemm`/`@rmsnorm`/`@add` (binary), `@gelu` (unary), and `@attention`
(ternary — Q,K,V); each PE has ≤3 incoming and ≤3 outgoing routes.
It handles arbitrary DAGs — e.g. `p5_graph`, two stacked residual blocks
(5 rectangles, 6 routes), `p2_ffn`, an FFN block from Xern MLIR, and
`p2_transformer`, a **full pre-norm transformer layer** (12 rectangles on a
4×3 grid — attention and FFN sublayers, both norms and residuals; the norm
fans out to three projection gemms, attention joins them 3-in/3-out). Any
multi-rectangle program that the specialised composers below do not match
falls through to it.

**The specialised composers.** `emitPipeline` inspects the route topology
(resolving `fabric.route` ops back to producing rectangles) and dispatches the
common shapes to hand-tuned composers — same generated-CSL principle, fewer
colors / queues:

- **Linear chains** — `emitLinearPipeline` composes any N-stage heterogeneous
  chain (N ≥ 2): stage 0 is `@gemm`/`@attention`, stages 1..N−1 are
  `@gemm`/`@rmsnorm`. It builds a `PipePlan` (a `PipeStage` list) and *threads
  the tensor shape* through the stages — a gemm re-projects the column width,
  rmsnorm preserves it — onto a 1×N PE row with N−1 routed hop colors.
  Examples: `p5_pipeline`, `p5_attn_pipeline`, `p5_nstage`, `p5_hetero`.
- **Fan-out** — `emitFanoutPipeline` composes a diverging one-level route DAG:
  a root whose result is broadcast to K independent leaf stages, via a single
  *multicast* color (each intermediate leaf both consumes and forwards the
  stream). K outputs. Example: `p5_fanout` (`gemm → {rmsnorm, gemm}`).
- **Fan-in** — `emitFaninPipeline` composes a converging route DAG: two
  producers joined by an `@add`. The join sits between the producers on the
  PE row, with two colors converging on it; it receives both streams behind a
  2-way barrier, then adds. Example: `p5_fanin` (`{gemm, gemm} → add`).
- **Residual** — `emitResidualPipeline` composes a diamond DAG: `y = x + f(x)`
  — fan-out and fan-in in one program. The root produces `x`; `x` is multicast
  to the sublayer `f` and to the `@add`; the add barriers `x` and `f(x)` and
  sums them — a true transformer residual. The sublayer `f` is itself an
  **S-stage chain** (`rmsnorm`/`gemm`, shape-preserving): a multi-level route
  DAG, with `x` forwarded past the sublayer PEs to the add. Examples:
  `p5_residual` (`y = x + rmsnorm(x)`), `p5_residual2`
  (`y = x + gemm(rmsnorm(x))`).

Adding a composable kernel is a body emitter + a branch.

**Colour reuse — done.** `cerebras-hlo-translate` runs `fabric-schedule` then
`fabric-allocate-colors` before the emitter, and the generic composer reads the
allocated `color` attribute off each `fabric.route` instead of assigning one
colour per route. Routes whose pipeline windows do not overlap share a colour,
so the colour count is no longer bounded by the route count (the 24-colour
budget bounds only the *overlapping* routes). The allocator's interval test is
inclusive at the consumer endpoint — two routes that merely touch at one PE
(one ends there, the next begins there) still conflict, since they share that
PE's colour config. Example: `p5_graph`'s 6 routes compose with 4 colours.

**Remaining.** The generic composer lays out on a 2-D boustrophedon grid with a
≤3-in/≤3-out degree bound, and uses its own snake placement rather than the
`fabric-placement` pass's. The refinements still open: consuming
`fabric-placement`'s result (a real placement that minimises route length
rather than the fixed snake); lifting the degree bound past 3; and retiring the
specialised composers once the generic one matches their colour/queue economy.
These are optimisations, not blockers — the general generator works today, and
composes a whole transformer layer from Xern MLIR end to end.

**Tiling (in progress).** Every composed stage so far runs on a single PE, so
a tensor must fit one PE's memory — fine for the toy shapes here, not for real
model dimensions. Tiling splits a tensor across a strip of PEs. A single-rect
kernel on a non-square `fabric.rect shape [T, 1]` is emitted by
`emitRowTiledKernel` as T independent kernels on a 1×T PE strip — the output's
M rows split T ways (PE *t* computes rows `[t·M/T, (t+1)·M/T)`). An input with
M rows is distributed row-wise; any other input (a gemm weight, an rmsnorm
gamma) is replicated; the output is gathered — driven by `tiling` fields
(`"rows"` / `"replicated"`) the emitter writes into the manifest. Every PE runs
an independent kernel, so there is no inter-PE routing. Increments 1–2 done:
`@gemm`, `@rmsnorm`, `@gelu`, `@add` are all row-tileable — `p3_tiled_gemm`
(a 64×16 GEMM) and `p3_tiled_rmsnorm` run across 4 PEs. Remaining tiling
increments: the contraction dimension (SUMMA-style, with an inter-PE
reduction); and making a *composer stage* occupy a PE tile rather than one
cell — which is where tiling meets the route distribute/gather.

### 12.7 SPMD groups of `@fused` stages

A `@fused` stage (front-end CSL, commit 3562602) normally occupies one PE. With
`spmd_ranks = P` (P ≥ 2) it occupies P consecutive positions of the snake —
the ranks of a **group** — and every rank runs the same stage body; the
body tells ranks apart by `grp_rank` (0..P-1) and the param `grp_size`.
`grp_rank` is a run-time variable: `main()` reads the PE's coordinates
(`<layout>`'s `get_x_coord` / `get_y_coord`, the row taken within its
replica band), turns them into a snake position and subtracts the param
`grp_base` (rank 0's position). The only other per-rank params are
`grp_pos` (first, middle or last rank of the chain) and the chain colors,
so ranks with the same column, position and parity share one compiled
program: cslc builds a handful per group, not one per rank. All ranks of the group share the rectangle's `pe_id`, so the
stage's buffers (`[if (pe_id == k) N else 1]`) exist on each of them. This
is how CerebrasStableHLO runs a computation too big for one PE
(CerebrasStableHLO DESIGN.md §3.5).

**Fabric.** Each group gets three colors (`gc0`..`gc2`, ids 8–10): a forward
chain down the snake whose two colors alternate by rank parity (rank g sends
on `ge_send`, receives rank g-1 on `ge_recv`), and `gc2`, on which the last
rank's words travel back up the chain to every other rank (each forwards
and delivers). Groups sit on disjoint stretches of the snake, so they reuse
the same three colors; a program with a group takes no `fabric.route` and
no row replication (a typed error otherwise). The composer splices three
group primitives into pe.csl, all synchronous, called by every rank in the
same order:

- `grp_bcast(src, s, dst, n)`: rank s's n words land in `dst` on every
  rank — rank s sends them down the chain (ranks in between move them
  fabric to fabric), the last rank stores them and broadcasts them back on
  `gc2`. Two pipelined streams: about 2n cycles plus ~15 per rank of latency.
- `grp_send_next(src, n)` / `grp_recv_prev(dst, n)`: one hop down the chain
  (a chain reduction).

Queues 5 and 6 carry them (memcpy has 0–1, routes 2–4).

**Host I/O.** A group's kernel carries, per operand and for its result, the
tensor's global shape and its block distribution (`spmd_in` / `spmd_out`:
mixed-radix digits over `counts`, each selecting a block of `blocks` along
`dims`, or nothing for -1). The manifest repeats it with the position of
every rank; the host splits an input into the ranks' blocks and assembles
the result from them. Each PE sizes a host input to what it reads (a rank
its block, a one-PE stage the whole tensor). `test/Dialect/Fabric/
spmd_fused_group.mlir` checks the layout, primitives and manifest.

**Several results.** A `@fused` kernel may return several dtensors (a group
computing several results of one cone). Result 0 leaves through `Cout`;
result k > 0 through the module-scope f32 array `csl_outs[k - 1]` names
(`@@PE@@` resolved), which every PE exports under that result's collect
name, with its split in `spmd_outs[k - 1]`
(`spmd_fused_multi_result.mlir`).

De-risking principle: **P0 isolates runtime risk; P1 and P3 must prove the
toolchain and the performance ceiling before P4 commits.** P3 and P4 carry most
of the project's risk, so their exit criteria are the most concrete in this doc.

Note the division of labour: **P3's exit criterion gates the *kernel library's*
quality** — a hand-written CSL kernel measured against the SDK's, exercising no
composer — while **P4's exit criterion gates the *composer*** — generated
routing and color allocation over those kernels. They test different things, and
the composer is not exercised end to end until P4.

### 12.5 Testing strategy

The `test/` tree (§9) interlocks with the phases:

- **P1** — `lit` tests for the Fabric dialect (parsing, the §5.1 verifier
  invariants, each pass) under `test/Dialect/Fabric/`; the parity harness with
  §5.4 per-op tolerance bands under `test/parity/`.
- **P2** — a conformance suite under `test/conformance/` covering the Xern MLIR
  ops the front door accepts.
- **P4** — property / fuzz tests for the composer and the placement /
  color-allocation passes: `test/fuzz/fuzz_composer.py` generates random
  multi-rectangle Fabric programs (linear chains, fan-outs, stacked residual
  blocks of random size) and runs `cerebras-hlo-translate` on each, asserting
  "valid composed CSL **or** a typed error — never a crash, never a silently
  conflicting `(PE, color)` routing, never an over-budget color." It found a
  real gap on its first run — a long linear pipeline emitted an out-of-budget
  `@get_color` silently — now fixed: the linear and residual composers reject
  an over-budget program with a typed error (the generic composer, which
  reuses colours, has no such limit).
- **All phases** — every typed compiler error (§7) carries a regression test
  asserting both the diagnostic and its source mapping.

---

## 13. Scope & risks

- **Scope — revised upward.** MetalHLO is ~85K LOC of Swift and is itself a very
  large project. CerebrasHLO has materially more: a custom MLIR dialect with
  real passes, a color-constrained routing problem, a CSL emitter, an artifact
  cache, an SdkRuntime runtime, and the spatial kernel library. Realistic
  estimate: **250K+ LOC** across C++/MLIR + CSL templates + tests, on a
  **2–3 year horizon**, not "multi-quarter." This is why D4 (a second front
  door) is explicitly deferred — committing to it now would tax every design
  choice between here and then.
- **P3/P4 risk.** Spatial kernel performance and color-constrained routing are
  the genuine unknowns; D5 (composition, not auto-placement) is the hedge that
  keeps them bounded.
- **Precision.** §5.4 fixes the policy at P1; without it "parity" is ambiguous.
- **`cslc` is slow.** Place-and-route caching mandatory from P1.
- **CI fragility.** Lima + apptainer + 4 GiB; backup is a Linux box / cloud
  builder (§8).
- **Observability debt.** Skipping §7 means P3's spatial GEMM is undebuggable —
  hence §7 is threaded through P1/P3, not deferred.
- **Hardware vs simulator.** Simulator-only means P3/P4 numbers are
  cycle-estimates, not measured throughput.

---

## 14. Memory / persisted context

Recorded in this session's project memory so it survives across sessions (and
mirrored here at the project owner's request):

- **CerebrasHLO** is a standalone repository at
  `/Users/pedro/programming/CerebrasHLO`, sibling to `XERN/` and `MetalHLO/`: a
  Cerebras WSE compiler + runtime for XERN. It is **not** a `TileBackend` inside
  XERN (§2) and **not** a MetalHLO clone (§3).
- It is **a spatial kernel composer** (D5): it composes hand-tuned spatial CSL
  kernels via a placement/routing layer; it does **not** do general
  auto-placement. Two IRs: a graph optimizer reusing `xatlib`, over a new
  **Fabric dialect** modeling the wafer. Primary input is **Xern MLIR**; runtime
  is **SdkRuntime** (no XLA / no PjRt backend). StableHLO/PJRT is **out of scope
  for v1** (D4).
- The Cerebras SDK (v2.10.0) is installed at
  `/Users/pedro/programming/cerebras/sdk/` and **works** — ~56 passing SDK
  example smoke-tests on 2026-05-17.
- Build / simulate / CI host is the **`cs_sdk` Lima VM** (Ubuntu, aarch64,
  apptainer 1.5.0). `cslc` / `cs_python` run only inside the VM.
- See §0 for the decision log (D1–D11).

---

## 15. Glossary

- **PE** — processing element; one core of the wafer (~48 KB SRAM).
- **Fabric** — the on-wafer 2-D network connecting PEs.
- **Color** — a routable logical wire ID; WSE-3 has 24.
- **DSD** — data-structure descriptor; drives the tensor engines over strided
  memory/fabric regions.
- **Rectangle** — a placed `w×h` block of PEs running one kernel.
- **CSL** — Cerebras Software Language, the WSE kernel language.
- **SdkRuntime** — the SDK's host↔device runtime (memcpy + RPC).

---

## 16. Review-response map

### v0.1 → v0.2

| Review point | Resolution |
|---|---|
| 1. Fabric dialect underdeveloped | §5.1 strawman: types, ops, verifier invariants. §5.2 answers the ops/attrs/types question (D9) |
| 2. D5 should be the headline | D5 reworded as "what CerebrasHLO *is*"; §4 leads with it; §6 made the dominant architecture section; P4 reframed as bounded route construction |
| 3. Scope estimate low | §13 revised to 250K+ LOC, 2–3 years |
| 4. Defer D4 | D4 moved to "out of scope for v1"; P6 removed as a committed phase |
| 5. Debugging/observability missing | New §7; threaded through P1/P3 roadmap rows |
| 6. Color allocation | §5.3: interface, v1 heuristic, typed first-class failure |
| 7. P3 criterion undefined | P3 exit: ≥ 80% of the SDK bundled GEMM benchmark throughput at matched shape/rectangle |
| 8. "Training for free" overclaimed | New §11 + D10: stateful Fabric IR + multi-step runtime as a distinct P5 workstream |
| 9. Precision under-specified | §5.4: conversion policy fixed at P1, documented divergences, per-op tolerance bands |
| 10a. Repo layout vs MLIR conventions | §9 rewritten to `include/Dialect/Fabric/IR/*.td`, `lib/Dialect/Fabric/...` |
| 10b. Interception point exactness | §10 specifies the exact pass boundary and the TileIR-bypass rule; pinning is a P2 deliverable |
| 10c. CI fragility | §8 documents the Linux-box / cloud-builder backup |
| 10d. Runtime-first milestone | P0 now requires a stock SDK GEMM binary through CerebrasHLO's SdkRuntime wrapper before any compiler code |

### v0.2 → v0.3

| Review point | Resolution |
|---|---|
| 1. Kernel template ABI thinnest | §6.1 strawman (D11): declarations as `fabric.kernel_decl` MLIR symbols, one parameterized symbol per family, cost-model selection, structurally verified call sites |
| 2a. Invariant 5 not structural | §5.1: per-PE SRAM budget moved out of the verifier invariants into a named SRAM-pressure analysis pass |
| 2b. Where `fabric.dist` lives | §5.1 op-level clarifications: `fabric.dist` is program-level and anchors its `dtensor` via an `anchor` attribute |
| 2c. `fabric.color` SSA value = structural rewrite | §5.1: stated explicitly — color allocation rewrites the IR, unlike in-place placement |
| 2d. `fabric.redist` lowering point | §5.1: always lowers to `fabric.route` in a pre-color-allocation redist-legalization pass |
| 2e. Pipeline scheduling unspecified | New §5.5: timing-window attributes on routes/kernels, produced before color allocation |
| 3a. P3 gates kernels, not the composer | §12: division-of-labour paragraph distinguishing the P3 (kernel) and P4 (composer) gates |
| 3b. §10 bypass depends on body preservation | §10 tightened: interception strictly precedes TileIR lowering, so the body is always intact — nothing to bypass or save |
| 3c. Observability soft criteria | §12 P1 row: concrete UX gate added |
| 3d. No testing strategy | New §12.5 |

---

## 17. The layout-aware redesign (D14)

P1–P4 and the composer were built on a deliberate simplification: **every
`dtensor` is resident on one PE**, and a composed stage occupies a single PE.
That got the toolchain end to end — a transformer layer compiles from Xern
MLIR — but it is a performance ceiling, and it has split the project into two
worlds that should be one:

- **Composed programs** — flexible (arbitrary route DAGs, all five kernels,
  bf16, a 2-D layout) but every stage is one PE; a stage cannot use the
  fabric.
- **Standalone spatial kernels** — the `spatial_gemm` SUMMA saturates a P×P
  tile, but it is not composable.

Row tiling (a `fabric.rect shape [T,1]` strip) bridges the two for one kernel
at a time. That is a patch, not a model. **D14: the distribution of a tensor
becomes a first-class property of the IR, and every operator is spatial over
distributed tensors.** Tiling stops being a mode; it is the model, and the
`[1,1]` single-PE placement is just its degenerate case.

### 17.1 Layout in the type

`!fabric.dtensor` gains a **layout**: a per-dimension shard vector the same
rank as the shape, `layout[i]` = how many ways dimension *i* is split across
the PE grid. `[1,1]` is unsharded (a tensor resident on one PE — the P1
behaviour, and the default when the layout is absent). `[T,1]` is the
row-tiled strip; `[Tr,Tc]` is a 2-D output tiling. This is D9 ("layout in the
types") finally cashed in — the `.td` for `Fabric_DTensorType` already
reserved the word.

### 17.2 SDY is sharding *intent*, not a layout to transcribe

CerebrasHLO intercepts Xern MLIR **after `LowerShardingToSdy`** (§10) — by
design, the SDY sharding attributes are present at the interception point.
XERN has *already decided* how every tensor is sharded across its mesh.

An earlier draft of this section said the front door should "read the SDY
attributes and lower them to the `dtensor` layout." The execution-model
investigation (see [[cerebras-execution-model]]) showed that is **wrong as a
mechanical mapping**. XERN's SDY mesh expresses GPU/TPU-style *multi-device*
tensor/model/data parallelism — a logical device mesh. CerebrasHLO's `dtensor`
`layout` is a *within-one-wafer* PE tiling — a different abstraction level.
Cerebras scales by weight streaming + pure data parallelism: one layer maps
onto the *whole* wafer, no tensor/model parallelism, weights stream layer by
layer from MemoryX rather than living resident-and-sharded. So a
`mesh_dim="model", size 4` axis is **not** a `layout [4,1]` fact CerebrasHLO
must honour.

The front door therefore treats SDY as **intent/metadata**: `--xern-to-fabric`
classifies each sharded input (data-parallel/FSDP axes — a cross-system
orchestration concern — vs tensor/model-parallel axes — at most a within-wafer
tiling *hint*), records the classification as `xern.sharding_intent`, and
drops it from the layout. Layout assignment then **re-decides** the
within-wafer layout per the WSE model (§17.3, §17.5 step 4), driven by the PE
rectangle rather than by transcribing XERN's mesh. SDY ingestion is done; see
§10. Honouring a tensor-parallel hint as an actual `[T,1]`/`[Tr,Tc]` tiling is
a later workstream.

### 17.3 Spatial kernels and layout assignment

Each kernel template is compiled to operate on sharded `dtensor`s in place —
there is no separate "tiled kernel." A **layout-assignment / propagation
pass** (the classic XLA/IREE pattern) chooses each intermediate's layout so a
producer and its consumer agree; where they genuinely cannot, it inserts an
explicit **`fabric.relayout`** op — a *spatial* routing op, never a host
gather. The composer then routes intermediates between stages **in their
distributed layout** — an activation stays spread on the fabric from producer
to consumer; there is no gather-to-a-point and re-scatter at every stage
boundary.

### 17.4 Why this maximises both axes

- **Performance** — every operator uses a tile of PEs; activations stay
  distributed on-fabric across the whole program; host↔device traffic is just
  the true inputs and outputs; re-layout happens only where unavoidable, and
  on-fabric when it does. The whole program is one spatial dataflow.
- **Flexibility** — it *subsumes* the special cases: composed DAGs, standalone
  kernels, and row / 2-D / contraction tiling are all just different layouts
  of one model, driven by XERN's own sharding decisions.

### 17.5 Migration — incremental, the project stays green

The redesign is staged so every step keeps the 17 examples and the fuzzer
passing:

1. **`dtensor` gains the layout parameter** — *done*. A third type parameter,
   an `OptionalArrayRefParameter` shard `layout`; an empty layout is the
   assembly default and means unsharded. No behaviour change.
2. **`fabric.relayout`** op + a redist-legalisation pass — *done*. `relayout`
   re-shards a dtensor on-fabric (verifier + identity folder);
   `fabric-redist-legalize` drops identity relayouts and keeps real ones; the
   emitter fails typed on a surviving relayout (spatial lowering = step 5).
3. **Layout-aware kernel emitters** — *done*. The emitter selects the
   row-tiled path from the `shard [T,1]` layout on the kernel's output
   dtensor; a non-square `[T,1]` rect is the legacy selector; `[1,1]` /
   unsharded stays the scalar single-PE path.
4. **Layout assignment** — *done*. `fabric-assign-layouts` infers a `[T,1]`
   layout for a kernel on a `[T,1]` PE strip and makes it explicit in the IR
   for step 3 to consume. The front-door half is **SDY ingestion** (§10,
   §17.2): `--xern-to-fabric` classifies and records XERN's sharding as
   `xern.sharding_intent` rather than transcribing it into a layout — the
   layout is re-decided here, from the PE rectangle. Done.
5. **The composer consumes layouts** — *done*. The composer reads each
   program's shard layouts. A uniformly `shard [T,1]` program composes onto
   T independent row-replicated PE bands, each running the whole graph on
   rows/T rows with the intermediates on-fabric within the band and no
   inter-band routing. A linear chain takes the streamlined linear composer
   (`examples/p5_tiled_pipeline`); every non-linear topology — fan-out,
   fan-in, residual, an arbitrary DAG — takes the generic graph composer,
   which row-replicates its boustrophedon placement into a `Wx(H*T)` grid
   (`examples/p5_tiled_residual`). A `fabric.relayout` that re-shards
   between *differing* layouts is lowered to genuine on-fabric routing — a
   `[T,1]` → `[]` gather chains the slabs along the PE strip onto one PE
   (`examples/p3_relayout`), no host gather. All three verified end-to-end
   on the WSE-3 simulator. Sharding the composer cannot place — a
   trailing-dimension shard or mixed row factors — is a typed,
   source-mapped error. Follow-on work: the symmetric `[]` → `[T,1]`
   scatter, and a relayout sited *between* two compute stages of a composed
   program (rather than standalone).

Steps 1–2 are foundational and self-contained; 3–5 are where the two worlds
merge. The current single-PE composer remains the fallback for `[1,1]`
programs throughout, so nothing regresses.

## 18. The full-model milestone

P2 proved a single transformer layer flows the whole chain (Xern MLIR →
`--xern-to-fabric` → 12-rectangle Fabric program → composer → WSE,
`examples/p2_transformer`). The full-model milestone proves the chain holds
for a **multi-layer model**: an N-layer pre-norm transformer stacked from
that same layer, layer *l*'s output add feeding layer *l+1*'s first
RMS-norm. One Fabric program, 12·N rectangles, every op placed as its own
PE rectangle by the generic graph composer.

`examples/p2_full_model` is the milestone. `gen_model.py` emits the N-layer
Xern MLIR dump (each layer owns its 8 weights; *x* is the only shared
input); `run.sh N` flows it end to end; `run_full_model.py` recovers the
layer count from the manifest (`(distinct inputs − 1) / 8`) and verifies
against an N-layer NumPy reference. **3 layers (36 ops) run end-to-end on
the WSE-3 simulator at ~6e-5 max abs error.** 4 layers (48 ops) overflows
per-PE memory at link time (`task table` / `.data.hi`): the graph composer
is single-PE-per-op and threads every route through intervening PEs, so a
tall narrow grid piles routes onto the PEs it crosses. Lifting that ceiling
is the spatial-composer workstream (§17.5 follow-on) — distributing each
op over a tile shortens routes and frees per-PE memory; it is not a new
front-door gap. The milestone target was a real multi-layer model through
the front door, and that is met.

Why a stacked hand-built model rather than a XERN example dump: the
training-oriented examples (`12_microgpt`, `18_tpu_scaling`) either fail to
dump (compile-time-constant loop bounds) or carry training-only ops
(`xern.rng`, the `_vjp` backward kernels), and the inference toys
(`09_serving`) are single-op. The stacked transformer is the faithful
multi-layer inference shape and exercises exactly the front-door +
composer + runtime path the milestone is about.

The `xern.elementwise` and `xern.reduce` ops those examples also used are
no longer a gap — the front door handles `xern.elementwise` (add/sub/mul/
div) and `xern.reduce` (a shape-preserving softmax) directly; see §10.
