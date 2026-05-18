//===- XernToFabric.cpp - Xern MLIR -> Fabric dialect ---------------------===//
//
// The P2 front door (DESIGN.md §10). Consumes Xern MLIR — parsed generically
// via the import dialect (D12) — and lowers a matmul (`xern.contract`) to a
// `fabric.kernel @gemm` on a 1x1 rectangle. Named indices collapse to static
// shapes; SDY sharding attributes are ignored (P2 is single-rectangle).
//
//===----------------------------------------------------------------------===//
#include "cerebrashlo/Dialect/Fabric/IR/FabricOps.h"
#include "cerebrashlo/Dialect/Fabric/IR/FabricTypes.h"
#include "cerebrashlo/Dialect/Fabric/Transforms/Passes.h"
#include "cerebrashlo/Dialect/XernImport/IR/XernImport.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "llvm/ADT/SmallVector.h"

using namespace mlir;

namespace cerebrashlo {
namespace fabric {

#define GEN_PASS_DEF_XERNTOFABRIC
#include "cerebrashlo/Dialect/Fabric/Transforms/Passes.h.inc"

namespace {

/// The static shape of a named-index Xern tensor (named indices -> sizes).
SmallVector<int64_t> staticShape(xern::TensorType t) {
  SmallVector<int64_t> shape;
  for (xern::IndexAttr idx : t.getIndices())
    shape.push_back(idx.getSize());
  return shape;
}

struct XernToFabricPass : public impl::XernToFabricBase<XernToFabricPass> {
  void runOnOperation() override {
    ModuleOp module = getOperation();
    MLIRContext *ctx = module.getContext();

    // Locate the xern.kernel and its single xern.contract (P2 = one matmul).
    Operation *kernelOp = nullptr;
    for (Operation &op : *module.getBody())
      if (op.getName().getStringRef() == "xern.kernel")
        kernelOp = &op;
    if (!kernelOp) {
      module.emitError("P2 importer: no xern.kernel in the module");
      return signalPassFailure();
    }
    Operation *contract = nullptr;
    kernelOp->walk([&](Operation *o) {
      if (o->getName().getStringRef() == "xern.contract")
        contract = o;
    });
    if (!contract || contract->getNumOperands() != 2 ||
        contract->getNumResults() != 1) {
      kernelOp->emitError("P2 importer expects exactly one xern.contract "
                          "(a matmul) in the kernel");
      return signalPassFailure();
    }

    auto aTy = dyn_cast<xern::TensorType>(contract->getOperand(0).getType());
    auto bTy = dyn_cast<xern::TensorType>(contract->getOperand(1).getType());
    auto cTy = dyn_cast<xern::TensorType>(contract->getResult(0).getType());
    if (!aTy || !bTy || !cTy) {
      contract->emitError("xern.contract operands must be !xern.tensor");
      return signalPassFailure();
    }
    SmallVector<int64_t> aS = staticShape(aTy), bS = staticShape(bTy),
                         cS = staticShape(cTy);
    if (aS.size() != 2 || bS.size() != 2 || cS.size() != 2) {
      contract->emitError("P2 importer supports a 2-D matmul only");
      return signalPassFailure();
    }
    Type elem = aTy.getElementType();

    // Build the Fabric program: A,B in -> @gemm -> C out, on a 1x1 rectangle.
    auto dtensor = [&](ArrayRef<int64_t> s) {
      return DTensorType::get(ctx, elem, s);
    };
    OpBuilder b(ctx);
    Location loc = kernelOp->getLoc();
    b.setInsertionPointToStart(module.getBody());

    auto program = b.create<ProgramOp>(loc, b.getDenseI64ArrayAttr({8, 3}));
    b.setInsertionPointToStart(&program.getBody().emplaceBlock());

    auto rect = b.create<RectOp>(loc, /*results=*/TypeRange{},
                                 b.getDenseI64ArrayAttr({1, 1}),
                                 /*origin=*/DenseI64ArrayAttr());
    b.setInsertionPointToStart(&rect.getBody().emplaceBlock());

    auto distA = b.create<DistOp>(loc, dtensor(aS), "A");
    auto distB = b.create<DistOp>(loc, dtensor(bS), "B");
    auto kernel = b.create<KernelOp>(
        loc, TypeRange{dtensor(cS)}, FlatSymbolRefAttr::get(ctx, "gemm"),
        ValueRange{distA, distB});
    b.create<CollectOp>(loc, "C", kernel.getResult(0));
    b.create<YieldOp>(loc);

    kernelOp->erase();
  }
};

} // namespace
} // namespace fabric
} // namespace cerebrashlo
