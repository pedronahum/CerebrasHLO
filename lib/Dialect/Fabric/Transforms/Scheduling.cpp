//===- Scheduling.cpp - Assign pipeline windows to routes -----------------===//
//
// Stages the rectangles in program order and gives each `fabric.route` a
// `[producer-stage, consumer-stage)` timing window (DESIGN.md §5.5). The
// window is what `fabric-allocate-colors` reasons over.
//
//===----------------------------------------------------------------------===//
#include "cerebrashlo/Dialect/Fabric/IR/FabricOps.h"
#include "cerebrashlo/Dialect/Fabric/Transforms/Passes.h"

#include "mlir/IR/Builders.h"
#include "llvm/ADT/DenseMap.h"

using namespace mlir;

namespace cerebrashlo {
namespace fabric {

#define GEN_PASS_DEF_FABRICSCHEDULE
#include "cerebrashlo/Dialect/Fabric/Transforms/Passes.h.inc"

namespace {

struct FabricSchedulePass
    : public impl::FabricScheduleBase<FabricSchedulePass> {
  void runOnOperation() override {
    ProgramOp program = getOperation();
    Builder builder(program.getContext());

    // Each rectangle's stage is its position in program order.
    DenseMap<Operation *, int64_t> stage;
    int64_t idx = 0;
    for (Operation &op : program.getBody().front())
      if (isa<RectOp>(op))
        stage[&op] = idx++;

    // A route spans [producer-rect stage, consumer-rect stage).
    program.getBody().walk([&](RouteOp route) {
      int64_t producer = 0;
      if (Operation *def = route.getSource().getDefiningOp()) {
        auto it = stage.find(def);
        if (it != stage.end())
          producer = it->second;
      }
      int64_t consumer = producer + 1;
      for (Operation *user : route.getResult().getUsers())
        if (RectOp r = user->getParentOfType<RectOp>()) {
          auto it = stage.find(r.getOperation());
          if (it != stage.end()) {
            consumer = it->second;
            break;
          }
        }
      if (consumer <= producer)
        consumer = producer + 1;
      route.setWindowAttr(builder.getDenseI64ArrayAttr({producer, consumer}));
    });
  }
};

} // namespace
} // namespace fabric
} // namespace cerebrashlo
