//===- FabricOps.cpp - CerebrasHLO Fabric ops -----------------------------===//
#include "cerebrashlo/Dialect/Fabric/IR/FabricOps.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/OpImplementation.h"

#define GET_OP_CLASSES
#include "cerebrashlo/Dialect/Fabric/IR/FabricOps.cpp.inc"

using namespace mlir;
using namespace cerebrashlo::fabric;

//===----------------------------------------------------------------------===//
// Verifier invariants (DESIGN.md §5.1).
//===----------------------------------------------------------------------===//

LogicalResult ProgramOp::verify() {
  ArrayRef<int64_t> dims = getFabricDims();
  if (dims.size() != 2 || dims[0] <= 0 || dims[1] <= 0)
    return emitOpError("fabric_dims must be [width, height], both positive");

  // Invariant 1: every dtensor-producing/consuming op is anchored to a
  // rectangle. For P1 that anchoring is by containment in a fabric.rect.
  WalkResult res = getBody().walk([&](Operation *op) -> WalkResult {
    if (isa<DistOp, KernelOp, CollectOp>(op) &&
        !op->getParentOfType<RectOp>()) {
      op->emitOpError("must be inside a fabric.rect "
                      "(DESIGN.md §5.1 invariant 1: dtensor anchoring)");
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  return failure(res.wasInterrupted());
}

LogicalResult RectOp::verify() {
  ArrayRef<int64_t> shape = getShape();
  if (shape.size() != 2)
    return emitOpError("shape must be [width, height]");
  if (shape[0] <= 0 || shape[1] <= 0)
    return emitOpError("shape extents must be positive");

  // The yield operands provide the rectangle's results.
  auto yield = cast<YieldOp>(getBody().front().getTerminator());
  if (yield.getOperands().size() != getNumResults())
    return emitOpError("yield operand count must match the rectangle's "
                       "result count");
  for (unsigned i = 0, e = getNumResults(); i < e; ++i)
    if (yield.getOperand(i).getType() != getResult(i).getType())
      return emitOpError("yield operand ") << i << " type must match result";

  std::optional<ArrayRef<int64_t>> origin = getOrigin();
  if (!origin)
    return success(); // unplaced — placement assigns the origin later

  if (origin->size() != 2)
    return emitOpError("origin must be [x, y]");
  if ((*origin)[0] < 0 || (*origin)[1] < 0)
    return emitOpError("origin must be non-negative");

  // Invariant 4: the placed rectangle must fit within the program's fabric.
  if (auto program = (*this)->getParentOfType<ProgramOp>()) {
    ArrayRef<int64_t> dims = program.getFabricDims();
    if ((*origin)[0] + shape[0] > dims[0] ||
        (*origin)[1] + shape[1] > dims[1])
      return emitOpError("placed rectangle exceeds program fabric_dims "
                         "(DESIGN.md §5.1 invariant 4)");
  }
  return success();
}

LogicalResult RouteOp::verify() {
  if (std::optional<ArrayRef<int64_t>> w = getWindow()) {
    if (w->size() != 2)
      return emitOpError("window must be [start, end]");
    if ((*w)[0] < 0 || (*w)[1] <= (*w)[0])
      return emitOpError("window must satisfy 0 <= start < end");
  }
  if (IntegerAttr c = getColorAttr())
    if (c.getInt() < 0)
      return emitOpError("color must be non-negative");
  if (getSource().getType() != getResult().getType())
    return emitOpError("route must preserve the dtensor type");
  return success();
}

LogicalResult RelayoutOp::verify() {
  auto src = cast<DTensorType>(getSource().getType());
  auto res = cast<DTensorType>(getResult().getType());
  if (src.getElementType() != res.getElementType())
    return emitOpError("relayout must preserve the element type");
  if (src.getShape() != res.getShape())
    return emitOpError("relayout must preserve the logical shape");
  return success();
}

OpFoldResult RelayoutOp::fold(FoldAdaptor) {
  // A relayout whose source already has the result layout is a no-op.
  if (getSource().getType() == getResult().getType())
    return getSource();
  return {};
}
