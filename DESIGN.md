# CerebrasHLO — Design Document

**Status:** Draft v0.2 — design phase, no code yet
**Last updated:** 2026-05-17
**Repository:** `/Users/pedro/programming/CerebrasHLO` (standalone, sibling to `XERN/` and `MetalHLO/`)

CerebrasHLO is a standalone compiler + runtime that takes a high-level tensor
program and executes it on the Cerebras Wafer-Scale Engine (WSE-2 / WSE-3). It
is the Cerebras analogue of `MetalHLO` (StableHLO → Apple Metal) — but, as §3
explains, it cannot be a clone of it.

> **v0.2 note.** This revision incorporates a full design review. The two
> structural changes: (a) §5.1 now gives a concrete Fabric dialect strawman;
> (b) D5 (kernel-library-anchored composition) is promoted from a hedge to **the
> defining architectural choice** — see §4 and §6. A review-response map is in
> §16.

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

**Verifier invariants** (maintained across all passes):

1. Every `!fabric.dtensor` value is defined inside exactly **one** `fabric.rect`
   region — anchored to exactly one rectangle.
2. A value's producer and consumer must have **matching `layout`**, or be
   bridged by an explicit `fabric.redist` / `fabric.route`. (Layout lives in the
   type, so this is a verification-time check, not a runtime surprise.)
3. After color allocation: no two `fabric.route`s whose fabric segments overlap
   **and** whose timing windows overlap may share a color.
4. Each `fabric.rect`'s `shape` plus the memcpy infrastructure must fit within
   `fabric_dims`.
5. Per-PE resident footprint — the sum of the in-PE-memory slice of every
   `dtensor` live on that PE — must be ≤ the PE SRAM budget (~48 KB).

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

**Dependency on XERN:** CerebrasHLO depends on XERN *as a library* for the
frontend, the Xern dialect, the autodiff pass, and the `xatlib` recognizers. It
does not fork them. XERN's build stays free of the Linux-container dependency.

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

- CerebrasHLO consumes **Xern MLIR** emitted by XERN.
- **Interception point.** XERN's autodiff runs before sharding and before
  `lower_to_stablehlo`; TileIR is emitted only for `@kernel_impl` kernels during
  the late `xat`/StableHLO lowering. CerebrasHLO intercepts the module **after
  the autodiff pass and after mesh/sharding lowering, but before the `xatlib`
  late pipeline and `lower_to_stablehlo`** — so no graph-level TileIR exists
  yet. If a particular `@kernel_impl` kernel has already been lowered to TileIR,
  CerebrasHLO **bypasses the TileIR form and re-derives from the kernel's Xern
  MLIR body** — TileIR's HBM model is precisely what §2 rules out. The exact
  pass boundary is pinned against XERN's pass manager as a **P2 deliverable**.
- XERN gains a thin `--device cerebras` hook that hands the intercepted module
  to CerebrasHLO and executes via CerebrasHLO's runtime instead of XLA/PjRt.
- All numeric validation is against XERN's `CpuBackend` reference, on the
  WSE simulator, with the §5.4 tolerance bands.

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
| **P1** | Vertical slice | Fabric dialect per the §5.1 strawman (types, ops, verifier invariants); CSL emitter for **one** primitive on a single PE rectangle; `cslc` driver + artifact cache; §5.4 precision policy implemented; **numeric parity vs XERN CPU reference on the simulator with explicit per-op tolerance bands**; source maps wired end to end (§7) |
| **P2** | Graph front door | Xern MLIR importer + graph optimizer (reuse `xatlib`); **interception point pinned against XERN's pass manager** (§10); generic per-PE lowering for whole small programs |
| **P3** | Spatial kernel templates | Hand-tuned spatial GEMM across a PE rectangle, then attention + norm. **Concrete exit:** the spatial fp16 GEMM reaches **≥ 80% of the SDK's bundled GEMM benchmark throughput** at matched matrix shape and rectangle size on the simulator cycle model (soft target, ratified at P0 against measured SDK numbers). Placement inspection + tracing (§7) usable on this kernel |
| **P4** | Composition: routing & color allocation | Given pre-placed `fabric.kernel`s with declared rectangle/color/DSD interfaces, **construct routes and allocate colors under the 24-color constraint** (§5.3); pipeline scheduling. **Not** auto-placement. Color exhaustion is a typed, source-mapped error |
| **P5** | Scale-up + **training workstream** | Whole transformer blocks on the wafer; stateful Fabric IR + multi-step runtime (D10/§11); weight residency and host↔fabric sync |
| **(out of v1)** | StableHLO + PJRT front door | **Deferred (D4).** Revisit only after the Xern MLIR path runs a real model on hardware |

De-risking principle: **P0 isolates runtime risk; P1 and P3 must prove the
toolchain and the performance ceiling before P4 commits.** P3 and P4 carry most
of the project's risk, so their exit criteria are the most concrete in this doc.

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
- See §0 for the decision log (D1–D10).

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

## 16. Review-response map (v0.1 → v0.2)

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
