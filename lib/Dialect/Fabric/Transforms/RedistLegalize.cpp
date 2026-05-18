//===- RedistLegalize.cpp - Legalise dtensor re-layouts ------------------===//
//
// The redist-legalisation pass (DESIGN.md §17.3, §17.5 step 2). It runs over
// a Fabric program and canonicalises `fabric.relayout` ops:
//
//   - a relayout whose source already carries the result layout is a no-op;
//     it is erased and its uses are rewired straight to the source;
//   - a relayout that genuinely changes the shard layout is left in place for
//     the composer to lower to spatial routing (§17.5 step 5).
//
// On an all-unsharded program — every dtensor the front door produces today —
// there are no relayouts, so the pass is a structural no-op.
//
//===----------------------------------------------------------------------===//
#include "cerebrashlo/Dialect/Fabric/IR/FabricOps.h"
#include "cerebrashlo/Dialect/Fabric/Transforms/Passes.h"

#include "llvm/ADT/SmallVector.h"

using namespace mlir;

namespace cerebrashlo {
namespace fabric {

#define GEN_PASS_DEF_FABRICREDISTLEGALIZE
#include "cerebrashlo/Dialect/Fabric/Transforms/Passes.h.inc"

namespace {

struct FabricRedistLegalizePass
    : public impl::FabricRedistLegalizeBase<FabricRedistLegalizePass> {
  void runOnOperation() override {
    ProgramOp program = getOperation();

    SmallVector<RelayoutOp> relayouts;
    program.getBody().walk([&](RelayoutOp r) { relayouts.push_back(r); });

    for (RelayoutOp r : relayouts) {
      // An identity relayout (source layout == result layout) carries the
      // tensor unchanged — drop it and rewire its uses to the source.
      if (r.getSource().getType() == r.getResult().getType()) {
        r.getResult().replaceAllUsesWith(r.getSource());
        r.erase();
      }
      // A non-identity relayout is a real on-fabric re-shard; the composer
      // lowers it to spatial routing at §17.5 step 5.
    }
  }
};

} // namespace
} // namespace fabric
} // namespace cerebrashlo
