//===- RouteInsertion.cpp - Insert fabric.route for cross-rect uses -------===//
//
// Legalizes inter-rectangle dataflow (DESIGN.md §5.1). A `fabric.rect` body
// may reference a dtensor produced by another rectangle; this pass makes that
// crossing explicit by inserting a program-level `fabric.route` before the
// consuming rectangle and rewriting the use. One route per (value, rect).
//
//===----------------------------------------------------------------------===//
#include "cerebrashlo/Dialect/Fabric/IR/FabricOps.h"
#include "cerebrashlo/Dialect/Fabric/Transforms/Passes.h"

#include "mlir/IR/Builders.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"

using namespace mlir;

namespace cerebrashlo {
namespace fabric {

#define GEN_PASS_DEF_FABRICROUTEINSERTION
#include "cerebrashlo/Dialect/Fabric/Transforms/Passes.h.inc"

namespace {

struct FabricRouteInsertionPass
    : public impl::FabricRouteInsertionBase<FabricRouteInsertionPass> {
  void runOnOperation() override {
    ProgramOp program = getOperation();
    OpBuilder builder(program.getContext());

    SmallVector<RectOp> rects;
    program.getBody().walk([&](RectOp r) { rects.push_back(r); });

    for (RectOp rect : rects) {
      // One route per distinct value crossing into this rectangle.
      DenseMap<Value, Value> routed;
      rect.walk([&](Operation *op) {
        for (OpOperand &use : op->getOpOperands()) {
          Value v = use.get();
          if (!isa<DTensorType>(v.getType()))
            continue;
          Operation *def = v.getDefiningOp();
          if (!def || rect->isProperAncestor(def))
            continue; // produced inside this rectangle — no crossing
          Value routedVal = routed.lookup(v);
          if (!routedVal) {
            builder.setInsertionPoint(rect);
            auto route = builder.create<RouteOp>(
                rect.getLoc(), v.getType(), v,
                /*window=*/DenseI64ArrayAttr(), /*color=*/IntegerAttr());
            routedVal = route.getResult();
            routed[v] = routedVal;
          }
          use.set(routedVal);
        }
      });
    }
  }
};

} // namespace
} // namespace fabric
} // namespace cerebrashlo
