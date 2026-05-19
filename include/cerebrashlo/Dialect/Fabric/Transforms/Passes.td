#ifndef CEREBRASHLO_FABRIC_PASSES_TD
#define CEREBRASHLO_FABRIC_PASSES_TD

include "mlir/Pass/PassBase.td"

def XernToFabric : Pass<"xern-to-fabric", "::mlir::ModuleOp"> {
  let summary = "Import Xern MLIR into the Fabric dialect (P2 front door).";
  let description = [{
    Translates a Xern MLIR module — consumed as a textual interchange format
    (DESIGN.md §10, D12) — into a Fabric program: each Xern compute op becomes
    a `fabric.kernel` on a rectangle, threaded into a graph.

    A CSL kernel is monomorphic, so every tensor index must have a concrete
    size. A dump produced from a program with a concrete entry point is
    already concrete; a shape-polymorphic dump (XERN named indices left
    dynamic, size -1) needs `--index-sizes` to bind each free index name to
    its deployment size, e.g. `index-sizes=Batch=8,Seq=512,Hidden=2048`.
  }];
  let dependentDialects = ["::cerebrashlo::fabric::FabricDialect"];
  let options = [
    Option<"indexSizes", "index-sizes", "std::string", /*default=*/"\"\"",
           "Bind named tensor indices to concrete sizes (monomorphisation): "
           "a comma-separated list of Name=Size pairs. Required when a dump "
           "carries shape-polymorphic (dynamic, size -1) indices.">,
    Option<"gemmGrid", "gemm-grid", "unsigned", /*default=*/"0",
           "Override the spatial SUMMA grid for a standalone matmul (PxP PE "
           "rectangle). 0 = auto-select P from M, K, N. M, K, N must divide "
           "P.">,
    Option<"rowTiles", "row-tiles", "unsigned", /*default=*/"0",
           "Override the row-replication factor for a composed (multi-op) "
           "graph (T PE bands, every activation shard [T,1]). 0 = auto-select "
           "T from the leading dimension. The leading dim must divide T.">,
  ];
}

def FabricRouteInsertion
    : Pass<"fabric-route-insertion", "::cerebrashlo::fabric::ProgramOp"> {
  let summary = "Insert fabric.route ops for cross-rectangle value uses.";
  let description = [{
    For every dtensor used inside a `fabric.rect` but produced outside it (the
    result of another rectangle), inserts a program-level `fabric.route` just
    before the consuming rectangle and rewrites the use — one route per
    (value, consuming rectangle). This legalizes inter-rectangle dataflow into
    explicit routes for the scheduler and color allocator (DESIGN.md §5.1).
  }];
}

def FabricAssignLayouts
    : Pass<"fabric-assign-layouts", "::cerebrashlo::fabric::ProgramOp"> {
  let summary = "Make dtensor shard layouts explicit (DESIGN.md §17.5 step 4).";
  let description = [{
    A layout-assignment pass — the classic XLA/IREE pattern. Where XERN's SDY
    sharding has not already fixed a layout (SDY ingestion is the front-door
    half, gated on the XERN dump hook), this pass infers one from the
    rectangle geometry: a kernel on a `[T,1]` PE strip has its M output rows
    split T ways, so every dtensor with M leading rows — the row-tiled
    operands and the result — gains a `shard [T,1]` layout; weights and other
    non-row operands stay unsharded. The layout becomes explicit in the IR,
    which the layout-aware emitter (§17.5 step 3) then consumes. Rectangles
    that are not `[T,1]` strips are left unsharded — the pass is a no-op on
    the single-PE and square-rect programs.
  }];
}

def FabricRedistLegalize
    : Pass<"fabric-redist-legalize", "::cerebrashlo::fabric::ProgramOp"> {
  let summary = "Legalise dtensor re-layouts (DESIGN.md §17.3).";
  let description = [{
    Canonicalises `fabric.relayout` ops ahead of the composer: a relayout
    whose source already carries the result layout is a no-op and is dropped,
    its uses rewired to the source. A relayout that genuinely changes the
    shard layout is left for the composer to lower to spatial routing
    (§17.5 step 5). On an all-unsharded program the pass is a structural
    no-op — there are no relayouts to legalise.
  }];
}

def FabricSchedule
    : Pass<"fabric-schedule", "::cerebrashlo::fabric::ProgramOp"> {
  let summary = "Assign pipeline timing windows to routes.";
  let description = [{
    Stages the rectangles in program order and gives each `fabric.route` a
    `[producer-stage, consumer-stage)` window (DESIGN.md §5.5). The window is
    consumed by `fabric-allocate-colors`.
  }];
}

def FabricAllocateColors
    : Pass<"fabric-allocate-colors", "::cerebrashlo::fabric::ProgramOp"> {
  let summary = "Assign fabric colors to routes under the color budget.";
  let description = [{
    Greedy interval-graph coloring over route timing windows (DESIGN.md §5.3):
    routes whose `[start, end)` windows overlap receive distinct colors. Sets
    the `color` attribute on each `fabric.route` in place. Color exhaustion is
    a typed, source-mapped error on the offending route — never a silent
    conflict.
  }];
  let options = [
    Option<"maxColors", "max-colors", "unsigned", "24",
           "number of routable fabric colors (WSE-3 has 24)">,
  ];
}

def FabricPlacement
    : Pass<"fabric-placement", "::cerebrashlo::fabric::ProgramOp"> {
  let summary = "Assign a fabric origin to every unplaced rectangle.";
  let description = [{
    Sets the `origin` attribute on each unplaced `fabric.rect`, mutating the
    attribute in place (DESIGN.md §5.2, D9). P1 targets a single PE rectangle
    placed at the fabric origin; multi-rectangle placement and routing arrive
    at P4.
  }];
}

#endif // CEREBRASHLO_FABRIC_PASSES_TD
