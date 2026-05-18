//===- ColorAllocation.cpp - Fabric route color allocation ----------------===//
//
// Assigns a fabric color to every `fabric.route` (DESIGN.md §5.3). Routes
// whose `[start, end)` timing windows overlap must get distinct colors.
//
// The allocator is greedy interval-graph coloring: sort routes by window
// start, sweep, and give each route the lowest color not held by a route
// still overlapping it. For interval graphs this is optimal. Running out of
// colors is a typed, source-mapped error — never a silent conflict.
//
//===----------------------------------------------------------------------===//
#include "cerebrashlo/Dialect/Fabric/IR/FabricOps.h"
#include "cerebrashlo/Dialect/Fabric/Transforms/Passes.h"

#include "mlir/IR/Builders.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

using namespace mlir;

namespace cerebrashlo {
namespace fabric {

#define GEN_PASS_DEF_FABRICALLOCATECOLORS
#include "cerebrashlo/Dialect/Fabric/Transforms/Passes.h.inc"

namespace {

struct FabricAllocateColorsPass
    : public impl::FabricAllocateColorsBase<FabricAllocateColorsPass> {
  using impl::FabricAllocateColorsBase<
      FabricAllocateColorsPass>::FabricAllocateColorsBase;

  void runOnOperation() override {
    ProgramOp program = getOperation();
    Builder builder(program.getContext());

    SmallVector<RouteOp> routes;
    program.getBody().walk([&](RouteOp r) { routes.push_back(r); });

    // Every route must be scheduled before colors can be assigned.
    for (RouteOp r : routes)
      if (!r.getWindow()) {
        r.emitOpError("route has no timing window — run --fabric-schedule "
                      "before --fabric-allocate-colors");
        return signalPassFailure();
      }

    // Sweep the routes in window-start order.
    llvm::stable_sort(routes, [](RouteOp a, RouteOp b) {
      return (*a.getWindow())[0] < (*b.getWindow())[0];
    });

    // Routes still overlapping the sweep point: (window end, color).
    SmallVector<std::pair<int64_t, int64_t>> active;

    for (RouteOp route : routes) {
      int64_t start = (*route.getWindow())[0], end = (*route.getWindow())[1];

      // Retire routes whose span ends strictly before this route's start.
      // A route physically occupies PEs [start, end]; two routes that merely
      // touch at one PE (one ends there, the next starts there) still share
      // that PE's color config, so `>=` keeps the earlier one in conflict.
      SmallVector<std::pair<int64_t, int64_t>> stillActive;
      llvm::SmallDenseSet<int64_t> used;
      for (auto &a : active)
        if (a.first >= start) {
          stillActive.push_back(a);
          used.insert(a.second);
        }
      active = std::move(stillActive);

      // Lowest color not held by an overlapping route.
      int64_t color = -1;
      for (int64_t c = 0; c < static_cast<int64_t>(maxColors); ++c)
        if (!used.count(c)) {
          color = c;
          break;
        }
      if (color < 0) {
        int64_t budget = static_cast<int64_t>(maxColors);
        route.emitOpError("color allocation failed: more than ")
            << budget << " routes overlap at stage " << start
            << " — the WSE color budget is " << budget
            << " (DESIGN.md §5.3)";
        return signalPassFailure();
      }

      route.setColorAttr(builder.getI64IntegerAttr(color));
      active.push_back({end, color});
    }
  }
};

} // namespace
} // namespace fabric
} // namespace cerebrashlo
