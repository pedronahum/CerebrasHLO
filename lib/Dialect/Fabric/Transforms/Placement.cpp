//===- Placement.cpp - Fabric rectangle placement -------------------------===//
//
// Assigns a fabric `origin` to every unplaced `fabric.rect`. P1 targets a
// single PE rectangle (placed at the fabric origin); multiple rectangles are
// tiled left-to-right as a P1 placeholder. Real multi-rectangle placement and
// routing arrive at P4 (DESIGN.md §5.2, §12).
//
//===----------------------------------------------------------------------===//
#include "cerebrashlo/Dialect/Fabric/Transforms/Passes.h"

#include "mlir/IR/Builders.h"

using namespace mlir;

namespace cerebrashlo {
namespace fabric {

#define GEN_PASS_DEF_FABRICPLACEMENT
#include "cerebrashlo/Dialect/Fabric/Transforms/Passes.h.inc"

namespace {

struct FabricPlacementPass
    : public impl::FabricPlacementBase<FabricPlacementPass> {
  void runOnOperation() override {
    ProgramOp program = getOperation();
    Builder builder(program.getContext());

    int64_t cursorX = 0;
    program.getBody().walk([&](RectOp rect) {
      if (rect.getOrigin())
        return; // already placed
      ArrayRef<int64_t> shape = rect.getShape();
      rect.setOriginAttr(builder.getDenseI64ArrayAttr({cursorX, 0}));
      cursorX += shape[0];
    });
  }
};

} // namespace
} // namespace fabric
} // namespace cerebrashlo
