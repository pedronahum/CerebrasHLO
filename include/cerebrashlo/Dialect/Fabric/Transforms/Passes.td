#ifndef CEREBRASHLO_FABRIC_PASSES_TD
#define CEREBRASHLO_FABRIC_PASSES_TD

include "mlir/Pass/PassBase.td"

def XernToFabric : Pass<"xern-to-fabric", "::mlir::ModuleOp"> {
  let summary = "Import Xern MLIR into the Fabric dialect (P2 front door).";
  let description = [{
    Translates a Xern MLIR module — consumed as a textual interchange format
    (DESIGN.md §10, D12) — into a Fabric program. P2 recognizes a single
    `xern.contract` matmul kernel and lowers it to a `fabric.kernel @gemm` on a
    1x1 rectangle.
  }];
  let dependentDialects = ["::cerebrashlo::fabric::FabricDialect"];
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
