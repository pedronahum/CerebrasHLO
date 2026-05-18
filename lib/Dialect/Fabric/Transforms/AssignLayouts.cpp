//===- AssignLayouts.cpp - Make dtensor shard layouts explicit -----------===//
//
// The layout-assignment pass (DESIGN.md §17.3, §17.5 step 4). XERN's SDY
// sharding is the source of truth for layouts; where it has not fixed one —
// and until the XERN dump hook surfaces the SDY attributes — this pass infers
// a layout from the rectangle geometry.
//
// A kernel on a `[T,1]` PE strip splits its M output rows T ways across the
// strip. So every dtensor in that rectangle whose leading dimension is M —
// the row-tiled operands and the result — gains a `shard [T,1]` layout;
// weights and other non-row operands stay unsharded (empty layout). The
// layout is then explicit in the IR for the layout-aware emitter (§17.5
// step 3) to consume. Rectangles that are not `[T,1]` strips are untouched.
//
//===----------------------------------------------------------------------===//
#include "cerebrashlo/Dialect/Fabric/IR/FabricOps.h"
#include "cerebrashlo/Dialect/Fabric/Transforms/Passes.h"

#include "llvm/ADT/SmallVector.h"

using namespace mlir;

namespace cerebrashlo {
namespace fabric {

#define GEN_PASS_DEF_FABRICASSIGNLAYOUTS
#include "cerebrashlo/Dialect/Fabric/Transforms/Passes.h.inc"

namespace {

struct FabricAssignLayoutsPass
    : public impl::FabricAssignLayoutsBase<FabricAssignLayoutsPass> {
  void runOnOperation() override {
    ProgramOp program = getOperation();
    MLIRContext *ctx = &getContext();

    program.getBody().walk([&](RectOp rect) {
      // Only a `[T,1]` PE strip implies a row-shard layout.
      ArrayRef<int64_t> rs = rect.getShape();
      if (rs.size() != 2 || rs[0] <= 1 || rs[1] != 1)
        return;
      int64_t T = rs[0];

      KernelOp kernel;
      rect.walk([&](KernelOp k) { kernel = k; });
      if (!kernel || kernel.getOutputs().size() != 1)
        return;
      auto outT = dyn_cast<DTensorType>(kernel.getOutputs()[0].getType());
      if (!outT || outT.getShape().size() != 2)
        return;
      int64_t M = outT.getShape()[0];
      if (M % T != 0)
        return; // the rows do not divide evenly — leave it unsharded

      // A rank-2 dtensor with M leading rows is row-sharded T ways; an
      // already-laid-out dtensor (SDY decided it) and any non-row dtensor
      // are left as they are.
      auto retype = [&](Value v) {
        auto d = dyn_cast<DTensorType>(v.getType());
        if (!d || !d.getLayout().empty())
          return;
        if (d.getShape().size() != 2 || d.getShape()[0] != M)
          return; // a weight / 1-D operand — stays unsharded
        SmallVector<int64_t> layout(d.getShape().size(), 1);
        layout[0] = T;
        v.setType(
            DTensorType::get(ctx, d.getElementType(), d.getShape(), layout));
      };
      for (Value in : kernel.getInputs())
        retype(in);
      retype(kernel.getOutputs()[0]);
    });
  }
};

} // namespace
} // namespace fabric
} // namespace cerebrashlo
