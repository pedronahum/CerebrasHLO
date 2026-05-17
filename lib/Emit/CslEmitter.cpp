//===- CslEmitter.cpp - Fabric IR -> CSL source ---------------------------===//
//
// P1 CSL emitter. Supports one primitive — @gemm — on a 1x1 PE rectangle: a
// correctness-first scalar triple-loop matmul. Performance (DSDs, spatial
// tiling) is P3. CSL comments tag each section with its originating Fabric op,
// the P1 form of the §7 source map.
//
//===----------------------------------------------------------------------===//
#include "cerebrashlo/Emit/CslEmitter.h"

#include "mlir/IR/BuiltinTypes.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/raw_ostream.h"

using namespace mlir;
using namespace cerebrashlo;
using namespace cerebrashlo::fabric;
using namespace cerebrashlo::emit;

namespace {

/// A validated P1 GEMM program.
struct GemmSpec {
  int64_t m = 0, k = 0, n = 0;
  std::string aName, bName, cName;
};

/// Match the P1-supported program shape: one placed 1x1 rectangle running
/// fabric.kernel @gemm(A, B) -> C with f32 2-D operands.
FailureOr<GemmSpec> matchGemm(ProgramOp program) {
  SmallVector<RectOp> rects;
  program.getBody().walk([&](RectOp r) { rects.push_back(r); });
  if (rects.size() != 1) {
    program.emitOpError("P1 CSL emitter supports exactly one fabric.rect");
    return failure();
  }
  RectOp rect = rects.front();

  std::optional<ArrayRef<int64_t>> origin = rect.getOrigin();
  if (!origin) {
    rect.emitOpError("rectangle is unplaced — run --fabric-placement first");
    return failure();
  }
  ArrayRef<int64_t> shape = rect.getShape();
  if (shape != ArrayRef<int64_t>{1, 1}) {
    rect.emitOpError("P1 CSL emitter supports only a 1x1 rectangle");
    return failure();
  }

  KernelOp kernel;
  for (Operation &op : rect.getBody().front()) {
    if (auto k = dyn_cast<KernelOp>(op)) {
      if (kernel) {
        k.emitOpError("P1 emitter supports one kernel per rectangle");
        return failure();
      }
      kernel = k;
    }
  }
  if (!kernel) {
    rect.emitOpError("rectangle contains no fabric.kernel");
    return failure();
  }
  if (kernel.getCallee() != "gemm") {
    kernel.emitOpError("P1 emitter only supports the @gemm kernel template");
    return failure();
  }
  if (kernel.getInputs().size() != 2 || kernel.getOutputs().size() != 1) {
    kernel.emitOpError("@gemm expects 2 inputs and 1 output");
    return failure();
  }

  auto dtensor = [](Value v) { return dyn_cast<DTensorType>(v.getType()); };
  DTensorType a = dtensor(kernel.getInputs()[0]);
  DTensorType b = dtensor(kernel.getInputs()[1]);
  DTensorType c = dtensor(kernel.getOutputs()[0]);
  for (DTensorType t : {a, b, c}) {
    if (!t || !t.getElementType().isF32() || t.getShape().size() != 2) {
      kernel.emitOpError("@gemm operands must be f32 2-D dtensors");
      return failure();
    }
  }

  // A:[M,K] @ B:[K,N] -> C:[M,N].
  if (a.getShape()[1] != b.getShape()[0] ||
      a.getShape()[0] != c.getShape()[0] ||
      b.getShape()[1] != c.getShape()[1]) {
    kernel.emitOpError("@gemm operand shapes are not a valid A@B=C");
    return failure();
  }

  auto distA = kernel.getInputs()[0].getDefiningOp<DistOp>();
  auto distB = kernel.getInputs()[1].getDefiningOp<DistOp>();
  if (!distA || !distB) {
    kernel.emitOpError("@gemm inputs must come from fabric.dist");
    return failure();
  }
  CollectOp collectC;
  for (Operation *user : kernel.getOutputs()[0].getUsers())
    if (auto c0 = dyn_cast<CollectOp>(user))
      collectC = c0;
  if (!collectC) {
    kernel.emitOpError("@gemm output must be consumed by fabric.collect");
    return failure();
  }

  GemmSpec spec;
  spec.m = a.getShape()[0];
  spec.k = a.getShape()[1];
  spec.n = b.getShape()[1];
  spec.aName = distA.getName().str();
  spec.bName = distB.getName().str();
  spec.cName = collectC.getName().str();
  return spec;
}

std::string buildPeCsl(const GemmSpec &g) {
  std::string out;
  llvm::raw_string_ostream os(out);
  const std::string &A = g.aName, &B = g.bName, &C = g.cName;
  os << "// CerebrasHLO P1 emitted kernel — generated, do not edit.\n"
     << "// Source: fabric.kernel @gemm on a 1x1 PE rectangle.\n\n"
     << "param memcpy_params;\n\n"
     << "const sys_mod = @import_module(\"<memcpy/memcpy>\", memcpy_params);\n\n"
     << "const M: i16 = " << g.m << ";\n"
     << "const K: i16 = " << g.k << ";\n"
     << "const N: i16 = " << g.n << ";\n\n"
     << "// fabric.dist \"" << A << "\"\n"
     << "var " << A << ": [M*K]f32;\n"
     << "// fabric.dist \"" << B << "\"\n"
     << "var " << B << ": [K*N]f32;\n"
     << "// fabric.collect \"" << C << "\"\n"
     << "var " << C << ": [M*N]f32;\n\n"
     << "// host-writable exports need a `var` pointer (CSL mutability rule)\n"
     << "var " << A << "_ptr: [*]f32 = &" << A << ";\n"
     << "var " << B << "_ptr: [*]f32 = &" << B << ";\n"
     << "var " << C << "_ptr: [*]f32 = &" << C << ";\n\n"
     << "// fabric.kernel @gemm : " << C << " = " << A << " @ " << B << "\n"
     << "fn main() void {\n"
     << "  for (@range(i16, M)) |m| {\n"
     << "    for (@range(i16, N)) |n| {\n"
     << "      var acc: f32 = 0.0;\n"
     << "      for (@range(i16, K)) |kk| {\n"
     << "        acc += " << A << "[m*K + kk] * " << B << "[kk*N + n];\n"
     << "      }\n"
     << "      " << C << "[m*N + n] = acc;\n"
     << "    }\n"
     << "  }\n"
     << "  sys_mod.unblock_cmd_stream();\n"
     << "}\n\n"
     << "comptime {\n"
     << "  @export_symbol(" << A << "_ptr, \"" << A << "\");\n"
     << "  @export_symbol(" << B << "_ptr, \"" << B << "\");\n"
     << "  @export_symbol(" << C << "_ptr, \"" << C << "\");\n"
     << "  @export_symbol(main);\n"
     << "}\n";
  return out;
}

std::string buildLayoutCsl(const GemmSpec &g) {
  std::string out;
  llvm::raw_string_ostream os(out);
  os << "// CerebrasHLO P1 emitted layout — generated, do not edit.\n"
     << "// Source: fabric.program / fabric.rect (1x1).\n\n"
     << "const memcpy = @import_module(\"<memcpy/get_params>\", .{\n"
     << "  .width = 1,\n"
     << "  .height = 1,\n"
     << "});\n\n"
     << "layout {\n"
     << "  @set_rectangle(1, 1);\n"
     << "  @set_tile_code(0, 0, \"pe.csl\", .{\n"
     << "    .memcpy_params = memcpy.get_params(0),\n"
     << "  });\n\n"
     << "  @export_name(\"" << g.aName << "\", [*]f32, true);\n"
     << "  @export_name(\"" << g.bName << "\", [*]f32, true);\n"
     << "  @export_name(\"" << g.cName << "\", [*]f32, true);\n"
     << "  @export_name(\"main\", fn()void);\n"
     << "}\n";
  return out;
}

std::string buildManifest(const GemmSpec &g) {
  std::string out;
  llvm::raw_string_ostream os(out);
  auto io = [&](StringRef name, int64_t r, int64_t c) {
    os << "    { \"name\": \"" << name << "\", \"shape\": [" << r << ", " << c
       << "], \"dtype\": \"f32\" }";
  };
  os << "{\n"
     << "  \"arch\": \"wse3\",\n"
     << "  \"kernel\": \"gemm\",\n"
     << "  \"launch\": \"main\",\n"
     << "  \"rectangle\": { \"shape\": [1, 1], \"origin\": [0, 0] },\n"
     << "  \"fabric_dims\": [8, 3],\n"
     << "  \"fabric_offsets\": [4, 1],\n"
     << "  \"inputs\": [\n";
  io(g.aName, g.m, g.k);
  os << ",\n";
  io(g.bName, g.k, g.n);
  os << "\n  ],\n"
     << "  \"outputs\": [\n";
  io(g.cName, g.m, g.n);
  os << "\n  ]\n"
     << "}\n";
  return out;
}

} // namespace

FailureOr<EmitResult> cerebrashlo::emit::emitCsl(ProgramOp program) {
  FailureOr<GemmSpec> spec = matchGemm(program);
  if (failed(spec))
    return failure();
  EmitResult result;
  result.layoutCsl = buildLayoutCsl(*spec);
  result.peCsl = buildPeCsl(*spec);
  result.manifestJson = buildManifest(*spec);
  return result;
}
