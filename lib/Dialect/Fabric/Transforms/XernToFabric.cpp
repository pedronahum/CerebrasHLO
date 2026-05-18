//===- XernToFabric.cpp - Xern MLIR -> Fabric dialect ---------------------===//
//
// The P2 front door (DESIGN.md §10). Consumes Xern MLIR — parsed generically
// via the import dialect (D12) — and lowers a `xern.kernel` of N operations
// into an N-rectangle Fabric program: one `fabric.rect` + `fabric.kernel` per
// op, with each op's result threaded into the rectangles that consume it.
// Route insertion and the composer then turn that into composed on-fabric CSL.
//
// Supported Xern ops (operand order preserved):
//   xern.contract  -> @gemm       (2 operands)
//   xern.rmsnorm   -> @rmsnorm    (2 operands)
//   xern.add       -> @add        (2 operands)
//   xern.attention -> @attention  (3 operands)
//
// A graph input (a `xern.kernel` block argument) becomes a `fabric.dist` in
// each rectangle that consumes it; an input shared by several ops yields one
// dist per consumer (same name) — the composer loads it onto each PE.
// Named indices collapse to static shapes; SDY sharding attributes are ignored.
//
//===----------------------------------------------------------------------===//
#include "cerebrashlo/Dialect/Fabric/IR/FabricOps.h"
#include "cerebrashlo/Dialect/Fabric/IR/FabricTypes.h"
#include "cerebrashlo/Dialect/Fabric/Transforms/Passes.h"
#include "cerebrashlo/Dialect/XernImport/IR/XernImport.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "llvm/ADT/DenseMap.h"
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

/// The Fabric kernel a Xern op lowers to, or "" if the op is unsupported.
StringRef calleeFor(StringRef xernName) {
  if (xernName == "xern.contract")
    return "gemm";
  if (xernName == "xern.rmsnorm")
    return "rmsnorm";
  if (xernName == "xern.add")
    return "add";
  if (xernName == "xern.gelu")
    return "gelu";
  if (xernName == "xern.attention")
    return "attention";
  return "";
}

/// Operand count of a Fabric kernel (gelu is unary; attention is ternary).
unsigned arityFor(StringRef callee) {
  if (callee == "gelu")
    return 1;
  if (callee == "attention")
    return 3;
  return 2;
}

struct XernToFabricPass : public impl::XernToFabricBase<XernToFabricPass> {
  void runOnOperation() override {
    ModuleOp module = getOperation();
    MLIRContext *ctx = module.getContext();

    // Locate the compute xern.kernel and its body block (graph inputs are its
    // args). A xernc dump pairs the compute kernel — whose entry block takes
    // the graph inputs as arguments — with a `main` entry kernel that has no
    // block arguments (host constants + a xern.call). CerebrasHLO compiles
    // the compute kernel; selecting by "entry block has arguments" picks it
    // without depending on the `sym_name`.
    Operation *kernelOp = nullptr;
    Operation *anyKernel = nullptr;
    for (Operation &op : *module.getBody()) {
      if (op.getName().getStringRef() != "xern.kernel")
        continue;
      anyKernel = &op;
      if (op.getNumRegions() == 1 && !op.getRegion(0).empty() &&
          op.getRegion(0).front().getNumArguments() > 0)
        kernelOp = &op;
    }
    // A lone argument-less kernel (a self-contained program) is used as-is.
    if (!kernelOp)
      kernelOp = anyKernel;
    if (!kernelOp) {
      module.emitError("P2 importer: no xern.kernel in the module");
      return signalPassFailure();
    }
    if (kernelOp->getNumRegions() != 1 || kernelOp->getRegion(0).empty()) {
      kernelOp->emitError("P2 importer: xern.kernel must have a body");
      return signalPassFailure();
    }
    Block &body = kernelOp->getRegion(0).front();

    // The op graph, in program order, plus the xern.return.
    SmallVector<Operation *> ops;
    Operation *retOp = nullptr;
    for (Operation &op : body) {
      StringRef nm = op.getName().getStringRef();
      if (nm == "xern.return") {
        retOp = &op;
        continue;
      }
      ops.push_back(&op);
    }
    if (ops.empty()) {
      kernelOp->emitError("P2 importer: xern.kernel has no operations");
      return signalPassFailure();
    }
    if (!retOp || retOp->getNumOperands() < 1) {
      kernelOp->emitError("P2 importer: xern.kernel must xern.return a value");
      return signalPassFailure();
    }
    Value returnedVal = retOp->getOperand(0);

    // Validate every op: a known kernel, the right arity, all-tensor operands.
    for (Operation *o : ops) {
      StringRef callee = calleeFor(o->getName().getStringRef());
      if (callee.empty()) {
        o->emitError("P2 importer: unsupported Xern op '")
            << o->getName().getStringRef()
            << "' (expected contract/rmsnorm/add/attention)";
        return signalPassFailure();
      }
      unsigned arity = arityFor(callee);
      if (o->getNumOperands() != arity || o->getNumResults() != 1) {
        o->emitError("P2 importer: ")
            << callee << " expects " << arity << " operands and 1 result";
        return signalPassFailure();
      }
      for (Value v : o->getOperands())
        if (!isa<xern::TensorType>(v.getType())) {
          o->emitError("P2 importer: operands must be !xern.tensor");
          return signalPassFailure();
        }
      if (!isa<xern::TensorType>(o->getResult(0).getType())) {
        o->emitError("P2 importer: result must be !xern.tensor");
        return signalPassFailure();
      }
    }

    auto dtensor = [&](xern::TensorType t) {
      // An unsharded dtensor (empty layout) — sharding is assigned later
      // by the layout-aware passes (DESIGN.md §17).
      return DTensorType::get(ctx, t.getElementType(), staticShape(t),
                              /*layout=*/{});
    };

    // Snapshot the original module body — the compute kernel, the `main`
    // entry kernel, an `sdy.mesh`, etc. — so it can be cleared once the
    // Fabric program is built (the program replaces all of it).
    SmallVector<Operation *> originalOps;
    for (Operation &op : *module.getBody())
      originalOps.push_back(&op);

    OpBuilder b(ctx);
    Location loc = kernelOp->getLoc();
    b.setInsertionPointToStart(module.getBody());
    int numOps = static_cast<int>(ops.size());
    auto program = b.create<ProgramOp>(
        loc, b.getDenseI64ArrayAttr({numOps + 12, 3}));
    b.setInsertionPointToStart(&program.getBody().emplaceBlock());

    // Name each graph input (kernel block argument): g0, g1, ...
    DenseMap<Value, std::string> argName;
    int gi = 0;
    for (BlockArgument a : body.getArguments())
      argName[a] = "g" + std::to_string(gi++);

    // Lower each Xern op to a rectangle; thread results across rectangles.
    DenseMap<Value, Value> rectResult; // xern op result -> fabric rect result
    for (Operation *o : ops) {
      StringRef callee = calleeFor(o->getName().getStringRef());
      DTensorType resDt =
          dtensor(cast<xern::TensorType>(o->getResult(0).getType()));
      bool isOut = o->getResult(0) == returnedVal;

      auto rect = b.create<RectOp>(
          loc, isOut ? TypeRange{} : TypeRange{resDt},
          b.getDenseI64ArrayAttr({1, 1}), /*origin=*/DenseI64ArrayAttr());
      {
        OpBuilder::InsertionGuard guard(b);
        b.setInsertionPointToStart(&rect.getBody().emplaceBlock());

        SmallVector<Value> kops;
        for (Value xop : o->getOperands()) {
          if (auto it = rectResult.find(xop); it != rectResult.end()) {
            kops.push_back(it->second); // a prior op's result — a cross-rect use
          } else {
            // a graph input — materialise a host-ingest dist in this rect.
            auto t = cast<xern::TensorType>(xop.getType());
            kops.push_back(
                b.create<DistOp>(loc, dtensor(t), argName[xop]).getResult());
          }
        }
        auto kernel = b.create<KernelOp>(
            loc, TypeRange{resDt}, FlatSymbolRefAttr::get(ctx, callee), kops);
        if (isOut) {
          b.create<CollectOp>(loc, "Y", kernel.getResult(0));
          b.create<YieldOp>(loc);
        } else {
          b.create<YieldOp>(loc, ValueRange{kernel.getResult(0)});
        }
      }
      if (!isOut)
        rectResult[o->getResult(0)] = rect.getResult(0);
    }

    // The Fabric program is the whole lowered module — drop every original
    // op (compute kernel, `main`, sdy.mesh, ...). They have no SSA uses
    // outside their own regions, so erase order does not matter.
    for (Operation *op : originalOps)
      op->erase();
  }
};

} // namespace
} // namespace fabric
} // namespace cerebrashlo
