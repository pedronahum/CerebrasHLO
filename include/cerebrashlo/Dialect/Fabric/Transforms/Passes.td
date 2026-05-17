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
