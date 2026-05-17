#ifndef CEREBRASHLO_FABRIC_PASSES_TD
#define CEREBRASHLO_FABRIC_PASSES_TD

include "mlir/Pass/PassBase.td"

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
