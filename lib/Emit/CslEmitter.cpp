//===- CslEmitter.cpp - Fabric IR -> CSL source ---------------------------===//
//
// P1 CSL emitter. Supports one primitive — @gemm — on a 1x1 PE rectangle: a
// correctness-first scalar triple-loop matmul.
//
// Precision (DESIGN.md §5.4): operands may be f32 or bf16. bf16 is widened to
// f32 on the device (lossless — bf16 is a truncated f32); accumulation is f32;
// a bf16 result is narrowed at the host boundary by the runtime. The device
// CSL is therefore f32 regardless of the host dtype.
//
// Source maps (DESIGN.md §7): the emitter records, per emitted CSL line, the
// Fabric op and MLIR location it came from, written out as sourcemap.json.
//
//===----------------------------------------------------------------------===//
#include "cerebrashlo/Emit/CslEmitter.h"

#include "FlashAttention.h"      // generated: kernels/flash_attention/ embedded
#include "SpatialGemm.h"         // generated: kernels/spatial_gemm/ embedded
#include "SpatialGemmSubrect.h"  // generated: kernels/spatial_gemm_subrect/ embedded
#include "mlir/IR/BuiltinTypes.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/raw_ostream.h"

// Opt-in: route slice-2d-shaped IR (1 [P,P] gemm + 1 relayout + 1 [1,1]
// elementwise consumer) through slice-3 stays-distributed emission instead.
// 2.77x faster at M=K=N=64 P=4; cliff in/out (so existing slice-2d
// runners would need to read the manifest's tiling field — opt-in to
// preserve backward compat).
static llvm::cl::opt<bool> PreferDistributed(
    "prefer-distributed",
    llvm::cl::desc("Emit slice-3 stays-distributed CSL for slice-2d-shaped IR "
                   "(square chain, @add or @mul consumer). Default off."),
    llvm::cl::init(false));

#include <algorithm>
#include <cmath>
#include <optional>
#include <vector>

using namespace mlir;
using namespace cerebrashlo;
using namespace cerebrashlo::fabric;
using namespace cerebrashlo::emit;

namespace {

/// One operand/result of the GEMM, with its host dtype and provenance.
struct Tensor {
  std::string name;
  std::string hostDtype; // "f32" or "bf16"
  std::string loc;       // MLIR source location of the producing op
};

struct GemmSpec {
  int64_t m = 0, k = 0, n = 0;
  int64_t batch = 1;
  int64_t grid = 1; // PE-rectangle edge: 1 = single-PE, P>1 = spatial SUMMA
  Tensor a, b, c;
  // Option C: original input/output dtensor shapes (rank ≥ 2). The PE
  // body sees a flat [m,k] @ [k,n] = [m,n]; the manifest reports the
  // original rank so the host shapes match what JAX expects.
  SmallVector<int64_t> aShape, bShape, cShape;
  std::string kernelLoc;
};

/// One CSL-line -> Fabric-op mapping (DESIGN.md §7 source map).
struct SrcEntry {
  std::string file;
  int line;
  std::string fabricOp;
  std::string fabricLoc;
  std::string detail;
};

std::string locStr(Operation *op) {
  std::string s;
  llvm::raw_string_ostream os(s);
  op->getLoc().print(os);
  return s;
}

/// "f32", "bf16", "i32", or "" for an unsupported element type.
std::string hostDtypeOf(Type t) {
  if (t.isF32())
    return "f32";
  if (t.isBF16())
    return "bf16";
  if (t.isInteger(32))
    return "i32";
  return "";
}

int lineOf(const std::string &buf) {
  return 1 + (int)std::count(buf.begin(), buf.end(), '\n');
}

/// Escape a string for embedding as a JSON string value.
std::string jsonEscape(StringRef s) {
  std::string out;
  for (char c : s) {
    if (c == '"' || c == '\\')
      out += '\\';
    out += c;
  }
  return out;
}

/// Match the P1-supported program: one placed 1x1 rectangle running
/// fabric.kernel @gemm(A, B) -> C with f32/bf16 2-D operands.
FailureOr<GemmSpec> matchGemm(ProgramOp program) {
  SmallVector<RectOp> rects;
  program.getBody().walk([&](RectOp r) { rects.push_back(r); });
  if (rects.size() != 1) {
    program.emitOpError("P1 CSL emitter supports exactly one fabric.rect");
    return failure();
  }
  RectOp rect = rects.front();

  if (!rect.getOrigin()) {
    rect.emitOpError("rectangle is unplaced — run --fabric-placement first");
    return failure();
  }
  ArrayRef<int64_t> rshape = rect.getShape();
  if (rshape.size() != 2 || rshape[0] != rshape[1] || rshape[0] < 1) {
    rect.emitOpError("CSL emitter supports a square PxP rectangle");
    return failure();
  }
  int64_t grid = rshape[0];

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
    if (!t || hostDtypeOf(t.getElementType()).empty() ||
        t.getShape().size() < 2) {
      kernel.emitOpError(
          "@gemm operands must be f32 or bf16 dtensors with rank ≥ 2");
      return failure();
    }
  }
  // Option C: when the kernel carries `gemm_m`, `gemm_k`, `gemm_n` attrs
  // (the importer sets them for any batched / N-D dot_general where the
  // effective shape flattens to [M, K] @ [K, N] = [M, N]), trust the
  // attrs and just validate element-count consistency. Otherwise fall
  // back to the original rank-2 interpretation.
  auto flatElemCount = [](DTensorType t) {
    int64_t n = 1;
    for (int64_t d : t.getShape()) n *= d;
    return n;
  };
  auto mAttr = kernel->getAttrOfType<IntegerAttr>("gemm_m");
  auto kAttr = kernel->getAttrOfType<IntegerAttr>("gemm_k");
  auto nAttr = kernel->getAttrOfType<IntegerAttr>("gemm_n");
  auto bAttr = kernel->getAttrOfType<IntegerAttr>("gemm_b");
  int64_t gemmM, gemmK, gemmN;
  if (mAttr && kAttr && nAttr) {
    gemmM = mAttr.getInt();
    gemmK = kAttr.getInt();
    gemmN = nAttr.getInt();
    int64_t gemmBatch = bAttr ? bAttr.getInt() : 1;
    if (flatElemCount(a) != gemmBatch * gemmM * gemmK ||
        flatElemCount(b) != gemmBatch * gemmK * gemmN ||
        flatElemCount(c) != gemmBatch * gemmM * gemmN) {
      kernel.emitOpError(
          "@gemm flat element counts don't match gemm_m/gemm_k/gemm_n");
      return failure();
    }
  } else {
    // Backward-compat 2-D path.
    if (a.getShape().size() != 2 || b.getShape().size() != 2 ||
        c.getShape().size() != 2) {
      kernel.emitOpError(
          "@gemm without gemm_m/gemm_k/gemm_n attrs needs rank-2 operands");
      return failure();
    }
    if (a.getShape()[1] != b.getShape()[0] ||
        a.getShape()[0] != c.getShape()[0] ||
        b.getShape()[1] != c.getShape()[1]) {
      kernel.emitOpError("@gemm operand shapes are not a valid A@B=C");
      return failure();
    }
    gemmM = a.getShape()[0];
    gemmK = a.getShape()[1];
    gemmN = b.getShape()[1];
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
  spec.m = gemmM;
  spec.k = gemmK;
  spec.n = gemmN;
  if (bAttr) spec.batch = bAttr.getInt();
  spec.aShape.assign(a.getShape().begin(), a.getShape().end());
  spec.bShape.assign(b.getShape().begin(), b.getShape().end());
  spec.cShape.assign(c.getShape().begin(), c.getShape().end());
  spec.a = {distA.getName().str(), hostDtypeOf(a.getElementType()),
            locStr(distA)};
  spec.b = {distB.getName().str(), hostDtypeOf(b.getElementType()),
            locStr(distB)};
  spec.c = {collectC.getName().str(), hostDtypeOf(c.getElementType()),
            locStr(collectC)};
  spec.kernelLoc = locStr(kernel);
  spec.grid = grid;
  if (grid > 1) {
    if (spec.m % grid || spec.k % grid || spec.n % grid) {
      kernel.emitOpError("spatial @gemm dimensions must be divisible by the "
                         "grid P");
      return failure();
    }
    if (!a.getElementType().isF32() || !b.getElementType().isF32() ||
        !c.getElementType().isF32()) {
      kernel.emitOpError("the P3 spatial GEMM template is f32-only");
      return failure();
    }
  }
  return spec;
}

std::string buildPeCsl(const GemmSpec &g, std::vector<SrcEntry> &smap) {
  std::string out;
  llvm::raw_string_ostream os(out);
  const std::string &A = g.a.name, &B = g.b.name, &C = g.c.name;
  auto mark = [&](StringRef op, StringRef loc, StringRef detail) {
    os.flush();
    smap.push_back({"pe.csl", lineOf(out), op.str(), loc.str(), detail.str()});
  };

  os << "// CerebrasHLO P1 emitted kernel — generated, do not edit.\n"
     << "// Source: fabric.kernel @gemm on a 1x1 PE rectangle.\n"
     << "// Device computes in f32; bf16 operands are widened (§5.4).\n\n"
     << "param memcpy_params;\n\n"
     << "const sys_mod = @import_module(\"<memcpy/memcpy>\", memcpy_params);\n\n"
     << "const M: i16 = " << g.m << ";\n"
     << "const K: i16 = " << g.k << ";\n"
     << "const N: i16 = " << g.n << ";\n"
     << "const BCOUNT: i16 = " << g.batch << ";\n\n";

  mark("fabric.dist", g.a.loc, A);
  os << "// fabric.dist \"" << A << "\"  (host dtype " << g.a.hostDtype << ")\n"
     << "var " << A << ": [BCOUNT*M*K]f32;\n";
  mark("fabric.dist", g.b.loc, B);
  os << "// fabric.dist \"" << B << "\"  (host dtype " << g.b.hostDtype << ")\n"
     << "var " << B << ": [BCOUNT*K*N]f32;\n";
  mark("fabric.collect", g.c.loc, C);
  os << "// fabric.collect \"" << C << "\"  (host dtype " << g.c.hostDtype
     << ")\n"
     << "var " << C << ": [BCOUNT*M*N]f32;\n\n"
     << "// host-writable exports need a `var` pointer (CSL mutability rule)\n"
     << "var " << A << "_ptr: [*]f32 = &" << A << ";\n"
     << "var " << B << "_ptr: [*]f32 = &" << B << ";\n"
     << "var " << C << "_ptr: [*]f32 = &" << C << ";\n\n";

  mark("fabric.kernel", g.kernelLoc, "gemm");
  os << "// fabric.kernel @gemm : " << C << " = " << A << " @ " << B
     << (g.batch > 1 ? "  (batched)" : "") << "\n"
     << "fn main() void {\n"
     << "  for (@range(i16, BCOUNT)) |bi| {\n"
     << "    for (@range(i16, M)) |m| {\n"
     << "      for (@range(i16, N)) |n| {\n"
     << "        var acc: f32 = 0.0;\n"
     << "        for (@range(i16, K)) |kk| {\n"
     << "          acc += " << A << "[bi*M*K + m*K + kk] * "
     << B << "[bi*K*N + kk*N + n];\n"
     << "        }\n"
     << "        " << C << "[bi*M*N + m*N + n] = acc;\n"
     << "      }\n"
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
  os.flush();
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
     << "  @export_name(\"" << g.a.name << "\", [*]f32, true);\n"
     << "  @export_name(\"" << g.b.name << "\", [*]f32, true);\n"
     << "  @export_name(\"" << g.c.name << "\", [*]f32, true);\n"
     << "  @export_name(\"main\", fn()void);\n"
     << "}\n";
  return out;
}

std::string buildManifest(const GemmSpec &g) {
  std::string out;
  llvm::raw_string_ostream os(out);
  auto io = [&](const Tensor &t, ArrayRef<int64_t> shape) {
    os << "    { \"name\": \"" << t.name << "\", \"shape\": [";
    for (size_t i = 0; i < shape.size(); ++i) {
      if (i) os << ", ";
      os << shape[i];
    }
    os << "], \"dtype\": \"" << t.hostDtype << "\" }";
  };
  os << "{\n"
     << "  \"arch\": \"wse3\",\n"
     << "  \"kernel\": \"gemm\",\n"
     << "  \"launch\": \"main\",\n"
     << "  \"rectangle\": { \"shape\": [1, 1], \"origin\": [0, 0] },\n"
     << "  \"fabric_dims\": [8, 3],\n"
     << "  \"fabric_offsets\": [4, 1],\n"
     << "  \"device_dtype\": \"f32\",\n"
     << "  \"inputs\": [\n";
  io(g.a, g.aShape);
  os << ",\n";
  io(g.b, g.bShape);
  os << "\n  ],\n"
     << "  \"outputs\": [\n";
  io(g.c, g.cShape);
  os << "\n  ]\n}\n";
  return out;
}

std::string buildSourcemap(const std::vector<SrcEntry> &smap) {
  std::string out;
  llvm::raw_string_ostream os(out);
  os << "{\n  \"entries\": [\n";
  for (size_t i = 0; i < smap.size(); ++i) {
    const SrcEntry &e = smap[i];
    os << "    { \"file\": \"" << jsonEscape(e.file)
       << "\", \"line\": " << e.line << ", \"fabric_op\": \""
       << jsonEscape(e.fabricOp) << "\", \"fabric_loc\": \""
       << jsonEscape(e.fabricLoc) << "\", \"detail\": \"" << jsonEscape(e.detail)
       << "\" }" << (i + 1 < smap.size() ? "," : "") << "\n";
  }
  os << "  ]\n}\n";
  return out;
}

std::string buildSpatialManifest(const GemmSpec &g) {
  int64_t P = g.grid, Mt = g.m / P, Kt = g.k / P, Nt = g.n / P;
  std::string out;
  llvm::raw_string_ostream os(out);
  os << "{\n"
     << "  \"arch\": \"wse3\",\n"
     << "  \"kernel\": \"spatial_gemm\",\n"
     << "  \"launch\": \"main\",\n"
     << "  \"grid\": [" << P << ", " << P << "],\n"
     << "  \"tile\": { \"Mt\": " << Mt << ", \"Kt\": " << Kt << ", \"Nt\": "
     << Nt << " },\n"
     << "  \"cslc_params\": \"P:" << P << ",Mt:" << Mt << ",Kt:" << Kt
     << ",Nt:" << Nt << "\",\n"
     << "  \"fabric_dims\": [" << (P + 7) << ", " << (P + 2) << "],\n"
     << "  \"fabric_offsets\": [4, 1],\n"
     << "  \"device_dtype\": \"f32\",\n"
     << "  \"inputs\": [\n"
     << "    { \"name\": \"A\", \"shape\": [" << g.m << ", " << g.k
     << "], \"dtype\": \"f32\" },\n"
     << "    { \"name\": \"B\", \"shape\": [" << g.k << ", " << g.n
     << "], \"dtype\": \"f32\" }\n"
     << "  ],\n"
     << "  \"outputs\": [\n"
     << "    { \"name\": \"C\", \"shape\": [" << g.m << ", " << g.n
     << "], \"dtype\": \"f32\" }\n"
     << "  ]\n}\n";
  return out;
}

std::string buildSpatialSourcemap(const GemmSpec &g) {
  std::string out;
  llvm::raw_string_ostream os(out);
  os << "{\n  \"entries\": [\n"
     << "    { \"file\": \"pe.csl\", \"line\": 1, \"fabric_op\": "
     << "\"fabric.kernel\", \"fabric_loc\": \"" << jsonEscape(g.kernelLoc)
     << "\", \"detail\": \"spatial_gemm SUMMA " << g.grid << "x" << g.grid
     << "\" }\n  ]\n}\n";
  return out;
}

// Composer body emitters, defined further down; declared here for the
// row-tiled kernels, which reuse the same compute bodies.
void emitGemmComputeFn(llvm::raw_ostream &os, StringRef fn, StringRef A,
                       StringRef B, StringRef C, StringRef M, StringRef K,
                       StringRef N, StringRef Bcount = "1");
void emitRmsNormComputeFn(llvm::raw_ostream &os, StringRef fn, StringRef X,
                          StringRef G, StringRef Y, StringRef rows,
                          StringRef dim);
void emitLayerNormComputeFn(llvm::raw_ostream &os, StringRef fn, StringRef X,
                            StringRef G, StringRef B, StringRef Y,
                            StringRef rows, StringRef dim);
void emitReluGradComputeFn(llvm::raw_ostream &os, StringRef fn, StringRef Z,
                           StringRef G, StringRef O, StringRef rows,
                           StringRef cols);
void emitGeluComputeFn(llvm::raw_ostream &os, StringRef fn, StringRef X,
                       StringRef Y, StringRef rows, StringRef cols);
void emitAddComputeFn(llvm::raw_ostream &os, StringRef fn, StringRef X,
                      StringRef Y, StringRef O, StringRef rows,
                      StringRef cols);
void emitElementwiseComputeFn(llvm::raw_ostream &os, StringRef fn, StringRef X,
                              StringRef Y, StringRef O, StringRef op,
                              StringRef rows, StringRef cols);
void emitSoftmaxComputeFn(llvm::raw_ostream &os, StringRef fn, StringRef X,
                          StringRef O, StringRef rows, StringRef cols);
void emitLogSoftmaxComputeFn(llvm::raw_ostream &os, StringRef fn, StringRef X,
                             StringRef O, StringRef rows, StringRef cols);
void emitReshapeComputeFn(llvm::raw_ostream &os, StringRef fn, StringRef X,
                          StringRef O, StringRef count);
void emitTransposeComputeFn(llvm::raw_ostream &os, StringRef fn, StringRef X,
                            StringRef O, ArrayRef<int64_t> inShape,
                            ArrayRef<int64_t> perm);
void emitBroadcastComputeFn(llvm::raw_ostream &os, StringRef fn, StringRef X,
                            StringRef O, int64_t inCount, int64_t outCount,
                            int64_t mode);
void emitReduceComputeFn(llvm::raw_ostream &os, StringRef fn, StringRef X,
                         StringRef O, StringRef kind, int64_t rows,
                         int64_t cols);
void emitUnaryComputeFn(llvm::raw_ostream &os, StringRef fn, StringRef X,
                        StringRef O, StringRef kind, StringRef count);
void emitRopeComputeFn(llvm::raw_ostream &os, StringRef fn, StringRef X,
                       StringRef Cos, StringRef Sin, StringRef O,
                       StringRef rows, StringRef cols);
void emitSliceComputeFn(llvm::raw_ostream &os, StringRef fn, StringRef X,
                        StringRef O, int64_t r0, int64_t rs, int64_t c0,
                        int64_t cs, int64_t inCols, int64_t outRows,
                        int64_t outCols);
void emitConcatComputeFn(llvm::raw_ostream &os, StringRef fn,
                         ArrayRef<std::string> ins, ArrayRef<int64_t> inR,
                         ArrayRef<int64_t> inC, int64_t axis, StringRef O,
                         int64_t outRows, int64_t outCols);
void emitGatherComputeFn(llvm::raw_ostream &os, StringRef fn, StringRef Table,
                         StringRef Ids, StringRef O, StringRef rows,
                         StringRef cols);
void emitScatterComputeFn(llvm::raw_ostream &os, StringRef fn,
                          StringRef Operand, StringRef Ids, StringRef Updates,
                          StringRef O, StringRef rows, StringRef cols,
                          StringRef updRows);
void emitSelectComputeFn(llvm::raw_ostream &os, StringRef fn, StringRef P,
                         StringRef A, StringRef B, StringRef O,
                         StringRef count);
void emitClampComputeFn(llvm::raw_ostream &os, StringRef fn, StringRef Lo,
                        StringRef X, StringRef Hi, StringRef O,
                        StringRef count);
void emitPadComputeFn(llvm::raw_ostream &os, StringRef fn, StringRef X,
                      StringRef O, int64_t inRows, int64_t inCols,
                      int64_t outRows, int64_t outCols, int64_t rowLo,
                      int64_t colLo, float padVal);
void emitReverseComputeFn(llvm::raw_ostream &os, StringRef fn, StringRef X,
                          StringRef O, ArrayRef<int64_t> inShape,
                          ArrayRef<int64_t> flip);
void emitOneHotComputeFn(llvm::raw_ostream &os, StringRef fn, StringRef Labels,
                         StringRef O, int64_t labelsCount, int64_t numClasses);
void emitQksComputeFn(llvm::raw_ostream &os, StringRef fn, StringRef Q,
                      StringRef K, StringRef O, int64_t Tq, int64_t Tk,
                      int64_t D, StringRef scaleExpr);
void emitRmsScaleComputeFn(llvm::raw_ostream &os, StringRef fn, StringRef X,
                           StringRef W, StringRef S, StringRef O, int64_t rows,
                           int64_t cols);

/// If `t`'s shard layout marks it row-sharded — layout `[T,1,...,1]` with
/// T > 1 — returns T; returns 0 for an unsharded (empty-layout) dtensor or
/// one sharded on a non-leading dimension (DESIGN.md §17.1). This is the
/// layout the row-tiled emitter consumes (§17.5 step 3).
int rowShardFactor(DTensorType t) {
  ArrayRef<int64_t> layout = t.getLayout();
  if (layout.empty() || layout.size() != t.getShape().size())
    return 0; // unsharded, or a malformed layout — treat as single-PE
  if (layout[0] <= 1)
    return 0;
  for (size_t i = 1; i < layout.size(); ++i)
    if (layout[i] != 1)
      return 0; // sharded on a trailing dim — not the row-tiled case
  return static_cast<int>(layout[0]);
}

/// The square block-shard factor: a 2-D dtensor whose layout is `[P,P]` with
/// P > 1 — both dimensions split P ways across a P×P PE tile — returns P;
/// 0 otherwise (DESIGN.md §17.1).
int blockShardFactor(DTensorType t) {
  ArrayRef<int64_t> layout = t.getLayout();
  if (layout.size() != 2 || t.getShape().size() != 2)
    return 0;
  if (layout[0] <= 1 || layout[0] != layout[1])
    return 0;
  return static_cast<int>(layout[0]);
}

/// A row-tiled kernel on a 1xT PE strip — the tiling primitive (DESIGN.md
/// §12.6). The output's M rows are split T ways: PE t computes rows
/// [t*M/T, (t+1)*M/T). An input with M rows is distributed row-wise; any
/// other input (a gemm weight, an rmsnorm gamma) is replicated. The output is
/// gathered. Every PE runs an independent kernel — no inter-PE routing; the
/// manifest's `tiling` fields drive the host h2d/d2h. Kernels: @gemm,
/// @rmsnorm, @gelu (unary), @add.
FailureOr<EmitResult> emitRowTiledKernel(ProgramOp program, RectOp rect,
                                         KernelOp kernel, int T) {
  StringRef callee = kernel.getCallee();
  bool isGemm = callee == "gemm", isRms = callee == "rmsnorm",
       isGelu = callee == "gelu", isAdd = callee == "add";
  if (!isGemm && !isRms && !isGelu && !isAdd) {
    kernel.emitOpError("row-tiling supports @gemm/@rmsnorm/@add/@gelu");
    return failure();
  }
  auto dtOf = [](Value v) { return dyn_cast<DTensorType>(v.getType()); };
  unsigned arity = isGelu ? 1 : 2;
  if (kernel.getInputs().size() != arity || kernel.getOutputs().size() != 1) {
    kernel.emitOpError("row-tiled kernel arity mismatch");
    return failure();
  }
  DTensorType outT = dtOf(kernel.getOutputs()[0]);
  if (!outT || outT.getShape().size() != 2 || !outT.getElementType().isF32()) {
    kernel.emitOpError("row-tiled kernel output must be an f32 2-D dtensor");
    return failure();
  }
  int64_t M = outT.getShape()[0], N = outT.getShape()[1];
  if (M % T != 0) {
    rect.emitOpError("row-tiled kernel: M (")
        << M << ") must be divisible by the tile count " << T;
    return failure();
  }
  int64_t Mt = M / T;

  // Each input: its host name, shape, whether it is row-tiled (M rows) or
  // replicated, and the CSL extent of its per-PE buffer.
  struct In {
    std::string name;
    int64_t r, c; // c == 0 for a 1-D tensor
    bool rows;
    std::string ext;
  };
  SmallVector<In> ins;
  int64_t K = 0;
  for (unsigned i = 0; i < arity; ++i) {
    auto d = kernel.getInputs()[i].getDefiningOp<DistOp>();
    DTensorType t = dtOf(kernel.getInputs()[i]);
    if (!d || !t || !t.getElementType().isF32()) {
      kernel.emitOpError("row-tiled kernel inputs must be f32 fabric.dist "
                         "tensors");
      return failure();
    }
    int64_t r = t.getShape()[0];
    int64_t c = t.getShape().size() == 2 ? t.getShape()[1] : 0;
    bool rows = r == M;
    std::string ext;
    if (isGemm && i == 0)
      ext = "Mt*K", K = c; // gemm A[M,K]
    else if (isGemm)
      ext = "K*N"; // gemm B[K,N]
    else if (rows)
      ext = "Mt*N"; // an [M,N] row-tiled operand
    else
      ext = "N"; // the rmsnorm gamma [N]
    ins.push_back({d.getName().str(), r, c, rows, ext});
  }
  std::string outName = "Y";
  program.getBody().walk([&](CollectOp c) { outName = c.getName().str(); });

  bool needK = isGemm;
  std::string pdecl = std::string("param Mt: i16;\n") +
                      (needK ? "param K: i16;\n" : "") + "param N: i16;\n";
  std::string tparams =
      std::string(".Mt = Mt, ") + (needK ? ".K = K, " : "") + ".N = N,";
  std::string cslcp = "Mt:" + std::to_string(Mt) +
                      (needK ? ",K:" + std::to_string(K) : "") +
                      ",N:" + std::to_string(N);

  EmitResult result;
  // ---- layout.csl: a 1xT strip, every PE identical ----
  {
    llvm::raw_string_ostream os(result.layoutCsl);
    os << "// CerebrasHLO row-tiled " << callee << " layout — generated.\n"
       << "// output [" << M << "," << N << "], M split across " << T
       << " PEs.\n"
       << pdecl << "\n"
       << "const memcpy = @import_module(\"<memcpy/get_params>\", "
          ".{ .width = "
       << T << ", .height = 1 });\n\n"
       << "layout {\n  @set_rectangle(" << T << ", 1);\n";
    for (int t = 0; t < T; ++t)
      os << "  @set_tile_code(" << t << ", 0, \"pe.csl\", .{\n"
         << "    .memcpy_params = memcpy.get_params(" << t << "),\n"
         << "    " << tparams << "\n  });\n";
    for (const In &in : ins)
      os << "  @export_name(\"" << in.name << "\", [*]f32, true);\n";
    os << "  @export_name(\"" << outName << "\", [*]f32, true);\n"
       << "  @export_name(\"main\", fn()void);\n}\n";
  }
  // ---- pe.csl: each PE runs the kernel body on its Mt rows ----
  {
    // @rmsnorm's eps comes from the kernel's `eps` attr (default 1e-5);
    // gemm/gelu/add never read it, so the const is harmless for them.
    double eps = 1.0e-5;
    if (auto e = kernel->getAttrOfType<FloatAttr>("eps"))
      eps = e.getValueAsDouble();
    llvm::raw_string_ostream os(result.peCsl);
    os << "// CerebrasHLO row-tiled " << callee
       << " — generated, do not edit.\n"
       << "// This PE computes Mt rows of the output (DESIGN.md §12.6).\n\n"
       << "param memcpy_params;\n"
       << pdecl << "\n"
       << "const sys_mod = @import_module(\"<memcpy/memcpy>\", "
          "memcpy_params);\n"
       << "const math    = @import_module(\"<math>\");\n"
       << "const eps: f32 = " << llvm::format("%.8e", eps) << ";\n\n";
    for (const In &in : ins)
      os << "var " << in.name << " = @zeros([" << in.ext << "]f32);\n";
    os << "var " << outName << " = @zeros([Mt*N]f32);\n";
    for (const In &in : ins)
      os << "var " << in.name << "_ptr: [*]f32 = &" << in.name << ";\n";
    os << "var " << outName << "_ptr: [*]f32 = &" << outName << ";\n\n";
    if (isGemm)
      emitGemmComputeFn(os, "compute", ins[0].name, ins[1].name, outName,
                        "Mt", "K", "N");
    else if (isRms)
      emitRmsNormComputeFn(os, "compute", ins[0].name, ins[1].name, outName,
                           "Mt", "N");
    else if (isGelu)
      emitGeluComputeFn(os, "compute", ins[0].name, outName, "Mt", "N");
    else
      emitAddComputeFn(os, "compute", ins[0].name, ins[1].name, outName,
                       "Mt", "N");
    os << "\nfn main() void {\n  compute();\n"
       << "  sys_mod.unblock_cmd_stream();\n}\n\n"
       << "comptime {\n";
    for (const In &in : ins)
      os << "  @export_symbol(" << in.name << "_ptr, \"" << in.name
         << "\");\n";
    os << "  @export_symbol(" << outName << "_ptr, \"" << outName << "\");\n"
       << "  @export_symbol(main);\n}\n";
  }
  // ---- manifest.json: `tiling` tells the host how to distribute/gather ----
  {
    llvm::raw_string_ostream os(result.manifestJson);
    os << "{\n  \"arch\": \"wse3\",\n  \"kernel\": \"row_tiled_" << callee
       << "\",\n  \"launch\": \"main\",\n"
       << "  \"cslc_params\": \"" << cslcp << "\",\n"
       << "  \"fabric_dims\": [" << (T + 9) << ", 3],\n"
       << "  \"fabric_offsets\": [4, 1],\n"
       << "  \"device_dtype\": \"f32\",\n"
       << "  \"tiles\": " << T << ",\n  \"inputs\": [\n";
    for (size_t i = 0; i < ins.size(); ++i) {
      const In &in = ins[i];
      os << "    { \"name\": \"" << in.name << "\", \"shape\": [" << in.r;
      if (in.c)
        os << ", " << in.c;
      os << "], \"dtype\": \"f32\", \"tiling\": \""
         << (in.rows ? "rows" : "replicated") << "\" }"
         << (i + 1 < ins.size() ? "," : "") << "\n";
    }
    os << "  ],\n  \"outputs\": [\n"
       << "    { \"name\": \"" << outName << "\", \"shape\": [" << M << ", "
       << N << "], \"dtype\": \"f32\", \"tiling\": \"rows\" }\n"
       << "  ]\n}\n";
  }
  result.sourcemapJson =
      std::string("{\n  \"entries\": [\n    { \"file\": \"pe.csl\", "
                  "\"line\": 1, \"fabric_op\": \"fabric.kernel\", "
                  "\"fabric_loc\": \"") +
      jsonEscape(locStr(kernel)) + "\", \"detail\": \"row-tiled " +
      callee.str() + " 1x" + std::to_string(T) + "\" }\n  ]\n}\n";
  return result;
}

// Defined below (with the composer's reusable stage bodies); forward-declared
// so the batched-attention strip can reuse the 2-D attention body.
void emitAttentionComputeFn(llvm::raw_ostream &os, StringRef fn, StringRef Q,
                            StringRef K, StringRef V, StringRef O,
                            StringRef Tq, StringRef Tk, StringRef D,
                            StringRef Srow, StringRef scaleExpr = {},
                            bool causal = false);

/// Batched attention on a 1xT PE strip (DESIGN.md §10 — xat ingestion stage
/// 1b). Each of T (batch x head) slices is an *independent* 2-D attention;
/// the batch dimension is folded into the rows, so Q/K/V/O all arrive as
/// [T*S, D] and PE t computes slice t. No inter-PE routing — the manifest's
/// `tiling: "rows"` drives the host slab distribute/gather, exactly as for a
/// row-tiled kernel. The per-PE body is the proven 2-D attention.
FailureOr<EmitResult> emitBatchedAttention(ProgramOp program, RectOp rect,
                                           KernelOp kernel, int T) {
  auto dtOf = [](Value v) { return dyn_cast<DTensorType>(v.getType()); };
  if (kernel.getInputs().size() != 3 || kernel.getOutputs().size() != 1) {
    kernel.emitOpError("batched @attention expects 3 inputs and 1 output");
    return failure();
  }
  DTensorType q = dtOf(kernel.getInputs()[0]), k = dtOf(kernel.getInputs()[1]),
              v = dtOf(kernel.getInputs()[2]), o = dtOf(kernel.getOutputs()[0]);
  for (DTensorType t : {q, k, v, o})
    if (!t || !t.getElementType().isF32() || t.getShape().size() != 2) {
      kernel.emitOpError("batched @attention operands must be f32 2-D dtensors");
      return failure();
    }
  int64_t D = q.getShape()[1];
  if (q.getShape()[0] % T || k.getShape()[0] % T || o.getShape()[0] % T) {
    rect.emitOpError("batched @attention: row counts must be divisible by T (")
        << T << ")";
    return failure();
  }
  int64_t Sq = q.getShape()[0] / T, Sk = k.getShape()[0] / T;
  if (k.getShape()[1] != D || v.getShape()[1] != D || o.getShape()[1] != D ||
      v.getShape()[0] != k.getShape()[0] ||
      o.getShape()[0] != q.getShape()[0]) {
    kernel.emitOpError("batched @attention shapes must be Q[T*Sq,D] "
                       "K[T*Sk,D] V[T*Sk,D] -> O[T*Sq,D]");
    return failure();
  }
  auto dQ = kernel.getInputs()[0].getDefiningOp<DistOp>();
  auto dK = kernel.getInputs()[1].getDefiningOp<DistOp>();
  auto dV = kernel.getInputs()[2].getDefiningOp<DistOp>();
  if (!dQ || !dK || !dV) {
    kernel.emitOpError("batched @attention inputs must come from fabric.dist");
    return failure();
  }
  std::string Q = dQ.getName().str(), K = dK.getName().str(),
              V = dV.getName().str(), O = "Y";
  program.getBody().walk([&](CollectOp c) { O = c.getName().str(); });

  // The QK^T scale — a `scale` attribute overrides the default 1/sqrt(D).
  double effScale = 1.0 / std::sqrt((double)D);
  std::string scaleExpr;
  if (auto sc = kernel->getAttrOfType<FloatAttr>("scale")) {
    effScale = sc.getValueAsDouble();
    llvm::raw_string_ostream ss(scaleExpr);
    ss << llvm::format("%.8e", effScale);
  }
  const bool causal = kernel->hasAttr("causal");

  EmitResult result;
  // ---- layout.csl: a 1xT strip, every PE identical ----
  {
    llvm::raw_string_ostream os(result.layoutCsl);
    os << "// CerebrasHLO batched-attention layout — generated.\n"
       << "// " << T << " (batch x head) slices, one per PE.\n"
       << "param Sq: i16;\nparam Sk: i16;\nparam D: i16;\n\n"
       << "const memcpy = @import_module(\"<memcpy/get_params>\", "
          ".{ .width = "
       << T << ", .height = 1 });\n\n"
       << "layout {\n  @set_rectangle(" << T << ", 1);\n";
    for (int t = 0; t < T; ++t)
      os << "  @set_tile_code(" << t << ", 0, \"pe.csl\", .{\n"
         << "    .memcpy_params = memcpy.get_params(" << t << "),\n"
         << "    .Sq = Sq, .Sk = Sk, .D = D,\n  });\n";
    for (const std::string &n : {Q, K, V})
      os << "  @export_name(\"" << n << "\", [*]f32, true);\n";
    os << "  @export_name(\"" << O << "\", [*]f32, true);\n"
       << "  @export_name(\"main\", fn()void);\n}\n";
  }
  // ---- pe.csl: each PE runs full 2-D attention on its slice ----
  {
    llvm::raw_string_ostream os(result.peCsl);
    os << "// CerebrasHLO batched attention — generated, do not edit.\n"
       << "// This PE computes one (batch x head) attention slice.\n\n"
       << "param memcpy_params;\nparam Sq: i16;\nparam Sk: i16;\nparam D: i16;"
       << "\n\n"
       << "const sys_mod = @import_module(\"<memcpy/memcpy>\", "
          "memcpy_params);\n"
       << "const math = @import_module(\"<math>\");\n\n"
       << "var " << Q << " = @zeros([Sq*D]f32);\n"
       << "var " << K << " = @zeros([Sk*D]f32);\n"
       << "var " << V << " = @zeros([Sk*D]f32);\n"
       << "var " << O << " = @zeros([Sq*D]f32);\n"
       << "var Srow = @zeros([Sk]f32);\n"
       << "var " << Q << "_ptr: [*]f32 = &" << Q << ";\n"
       << "var " << K << "_ptr: [*]f32 = &" << K << ";\n"
       << "var " << V << "_ptr: [*]f32 = &" << V << ";\n"
       << "var " << O << "_ptr: [*]f32 = &" << O << ";\n\n";
    emitAttentionComputeFn(os, "compute", Q, K, V, O, "Sq", "Sk", "D", "Srow",
                           scaleExpr, causal);
    os << "\nfn main() void {\n  compute();\n"
       << "  sys_mod.unblock_cmd_stream();\n}\n\n"
       << "comptime {\n"
       << "  @export_symbol(" << Q << "_ptr, \"" << Q << "\");\n"
       << "  @export_symbol(" << K << "_ptr, \"" << K << "\");\n"
       << "  @export_symbol(" << V << "_ptr, \"" << V << "\");\n"
       << "  @export_symbol(" << O << "_ptr, \"" << O << "\");\n"
       << "  @export_symbol(main);\n}\n";
  }
  // ---- manifest.json: every operand row-tiled across the T-PE strip ----
  {
    llvm::raw_string_ostream os(result.manifestJson);
    auto in = [&](StringRef n, int64_t r) {
      os << "    { \"name\": \"" << n << "\", \"shape\": [" << r << ", " << D
         << "], \"dtype\": \"f32\", \"tiling\": \"rows\" }";
    };
    os << "{\n  \"arch\": \"wse3\",\n  \"kernel\": \"batched_attention\",\n"
       << "  \"launch\": \"main\",\n"
       << "  \"cslc_params\": \"Sq:" << Sq << ",Sk:" << Sk << ",D:" << D
       << "\",\n"
       << "  \"fabric_dims\": [" << (T + 9) << ", 3],\n"
       << "  \"fabric_offsets\": [4, 1],\n"
       << "  \"device_dtype\": \"f32\",\n"
       << "  \"tiles\": " << T << ",\n"
       << "  \"scale\": " << llvm::format("%.8e", effScale) << ",\n";
    // A 4-D attention: the host holds Q/K/V as [Batch,Seq,Heads,HeadDim] and
    // must transpose to [Batch,Heads,Seq,HeadDim] before the slab distribute.
    if (auto bh = kernel->getAttrOfType<DenseI64ArrayAttr>("xat.batch_heads"))
      if (bh.size() == 2)
        os << "  \"batch_heads\": [" << bh[0] << ", " << bh[1] << "],\n";
    os << "  \"inputs\": [\n";
    in(Q, q.getShape()[0]);
    os << ",\n";
    in(K, k.getShape()[0]);
    os << ",\n";
    in(V, v.getShape()[0]);
    os << "\n  ],\n  \"outputs\": [\n";
    in(O, o.getShape()[0]);
    os << "\n  ]\n}\n";
  }
  result.sourcemapJson =
      std::string("{\n  \"entries\": [\n    { \"file\": \"pe.csl\", "
                  "\"line\": 1, \"fabric_op\": \"fabric.kernel\", "
                  "\"fabric_loc\": \"") +
      jsonEscape(locStr(kernel)) + "\", \"detail\": \"batched attention 1x" +
      std::to_string(T) + "\" }\n  ]\n}\n";
  return result;
}

/// The pe.csl for an on-fabric relayout gather — a linear chain: PE r holds
/// slab r, receives the later slabs into `buf` after its own, and forwards
/// the lot to PE r-1, so PE 0 ends with the whole tensor. Topology-agnostic:
/// the physical hop direction is set by the colour routes in layout.csl, so
/// the same body serves the 1xT strip and the P×P snake.
std::string relayoutChainPeCsl(StringRef name, int64_t total, int64_t slab) {
  std::string out;
  llvm::raw_string_ostream os(out);
  os << "// CerebrasHLO on-fabric relayout gather — generated, do not edit.\n"
     << "// PE r holds slab r; it appends the slabs it receives after its\n"
     << "// own and forwards them on, so PE 0 gathers the whole tensor.\n\n"
     << "param memcpy_params;\n"
     << "param pe_id: i16;\n"
     << "param recv_ext: i16;\n"
     << "param send_ext: i16;\n"
     << "param recv_color: color;\n"
     << "param send_color: color;\n\n"
     << "const sys_mod = @import_module(\"<memcpy/memcpy>\", memcpy_params);\n\n"
     << "const send_oq = @get_output_queue(2);\n"
     << "const recv_iq = @get_input_queue(2);\n"
     << "const exit_task_id: local_task_id = @get_local_task_id(9);\n"
     << "const done_task_id: local_task_id = @get_local_task_id(10);\n"
     << "const SLAB: i16 = " << slab << ";\n\n"
     << "var buf = @zeros([" << total << "]f32);\n"
     << "var buf_ptr: [*]f32 = &buf;\n\n"
     << "fn send_prev() void {\n"
     << "  const m = @get_dsd(mem1d_dsd, "
        ".{ .base_address = &buf, .extent = send_ext });\n"
     << "  const f = @get_dsd(fabout_dsd, if (@is_arch(\"wse3\")) .{\n"
     << "              .extent = send_ext, .output_queue = send_oq\n"
     << "            } else .{\n"
     << "              .fabric_color = send_color, .extent = send_ext,\n"
     << "              .output_queue = send_oq\n"
     << "            });\n"
     << "  @fmovs(f, m, .{ .async = true, .activate = exit_task_id });\n"
     << "}\n\n"
     << "fn recv_next() void {\n"
     << "  const m = @get_dsd(mem1d_dsd, "
        ".{ .base_address = &buf[SLAB], .extent = recv_ext });\n"
     << "  const f = @get_dsd(fabin_dsd, "
        ".{ .extent = recv_ext, .input_queue = recv_iq });\n"
     << "  @fmovs(m, f, .{ .async = true, .activate = done_task_id });\n"
     << "}\n\n"
     << "task done_task() void {\n"
     << "  if (pe_id == 0) {\n"
     << "    sys_mod.unblock_cmd_stream();\n"
     << "  } else {\n"
     << "    send_prev();\n"
     << "  }\n"
     << "}\n\n"
     << "task exit_task() void {\n"
     << "  sys_mod.unblock_cmd_stream();\n"
     << "}\n\n"
     << "fn main() void {\n"
     << "  if (recv_ext == 0) {\n"
     << "    send_prev();\n"
     << "  } else {\n"
     << "    recv_next();\n"
     << "  }\n"
     << "}\n\n"
     << "comptime {\n"
     << "  @bind_local_task(done_task, done_task_id);\n"
     << "  @bind_local_task(exit_task, exit_task_id);\n"
     << "  if (recv_ext > 0) {\n"
     << "    @initialize_queue(recv_iq, .{ .color = recv_color });\n"
     << "  }\n"
     << "  if (pe_id != 0) {\n"
     << "    @initialize_queue(send_oq,\n"
     << "      if (@is_arch(\"wse3\")) .{ .color = send_color } else .{});\n"
     << "  }\n"
     << "  @export_symbol(buf_ptr, \"" << name << "\");\n"
     << "  @export_symbol(main);\n}\n";
  return out;
}

/// Lower a `[P,P]` -> `[]` relayout: a tensor block-distributed over a P×P PE
/// tile is gathered onto PE(0,0), entirely on-fabric. The P² PEs are chained
/// in boustrophedon (snake) order — every step is a physical neighbour — and
/// each PE forwards its accumulated blocks to the previous snake position
/// (DESIGN.md §17.3 — 2-D spatial stages, slice 1).
FailureOr<EmitResult> emitBlockGather(ProgramOp program, RelayoutOp relayout,
                                      DTensorType src, int P) {
  int64_t M = src.getShape()[0], N = src.getShape()[1];
  if (M % P != 0 || N % P != 0) {
    relayout.emitOpError("block-gather: M=")
        << M << " N=" << N << " must be divisible by the grid " << P;
    return failure();
  }
  int n = P * P;
  if (n - 1 > 24) {
    relayout.emitOpError("block-gather needs ")
        << (n - 1) << " hop colors, exceeding the 24-color WSE budget — a "
        << "two-phase gather is a later increment";
    return failure();
  }
  auto dist = relayout.getSource().getDefiningOp<DistOp>();
  if (!dist) {
    relayout.emitOpError("relayout emitter expects the source to be a "
                         "fabric.dist (a dist -> relayout -> collect program)");
    return failure();
  }
  std::string name = dist.getName().str();
  int64_t S = (M / P) * (N / P); // one PE's block, in elements

  // snake position k -> (col, row): even rows run left-to-right, odd rows
  // right-to-left, so consecutive positions are always physical neighbours.
  auto snake = [&](int k) -> std::pair<int, int> {
    int r = k / P, w = k % P;
    return {(r % 2 == 0) ? w : P - 1 - w, r};
  };
  auto recvExt = [&](int r) { return int64_t(n - 1 - r) * S; };
  auto sendExt = [&](int r) { return r == 0 ? int64_t(0) : int64_t(n - r) * S; };

  EmitResult result;
  // ---- layout.csl: a P×P tile, n-1 hop colors along the snake ----
  {
    llvm::raw_string_ostream os(result.layoutCsl);
    os << "// CerebrasHLO on-fabric block gather ([" << P << "," << P
       << "] -> []) layout — generated.\n"
       << "// X[" << M << "," << N << "] is block-distributed over the P×P "
       << "tile; the blocks chain along a snake onto PE(0,0).\n";
    for (int j = 0; j < n - 1; ++j)
      os << "const c" << j << ": color = @get_color(" << j << ");\n";
    os << "\nconst memcpy = @import_module(\"<memcpy/get_params>\", "
          ".{ .width = "
       << P << ", .height = " << P << " });\n\n"
       << "layout {\n  @set_rectangle(" << P << ", " << P << ");\n";
    for (int k = 0; k < n; ++k) {
      auto [col, row] = snake(k);
      int rc = k < n - 1 ? k : 0;     // recv colour c_k (PE n-1 receives none)
      int sc = k > 0 ? k - 1 : 0;     // send colour c_{k-1} (PE 0 sends none)
      os << "  @set_tile_code(" << col << ", " << row << ", \"pe.csl\", .{\n"
         << "    .memcpy_params = memcpy.get_params(" << col << "),\n"
         << "    .pe_id = " << k << ", .recv_ext = " << recvExt(k)
         << ", .send_ext = " << sendExt(k) << ",\n"
         << "    .recv_color = c" << rc << ", .send_color = c" << sc
         << ",\n  });\n";
    }
    // hop j carries snake-(j+1)'s stream to snake-j.
    for (int j = 0; j < n - 1; ++j) {
      auto [c0, r0] = snake(j);
      auto [c1, r1] = snake(j + 1);
      // direction at snake-(j+1) toward snake-j, and the reverse at snake-j.
      const char *txJ1, *rxJ;
      if (r0 == r1) {
        bool eastOfJ = c1 > c0; // snake-(j+1) east of snake-j
        txJ1 = eastOfJ ? "WEST" : "EAST";
        rxJ = eastOfJ ? "EAST" : "WEST";
      } else {
        txJ1 = "NORTH"; // snake-(j+1) is the row below — send up to snake-j
        rxJ = "SOUTH";
      }
      os << "  @set_color_config(" << c1 << ", " << r1 << ", c" << j
         << ", .{ .routes = .{ .rx = .{ RAMP }, .tx = .{ " << txJ1
         << " } } });\n"
         << "  @set_color_config(" << c0 << ", " << r0 << ", c" << j
         << ", .{ .routes = .{ .rx = .{ " << rxJ << " }, .tx = .{ RAMP } } });"
            "\n";
    }
    os << "  @export_name(\"" << name << "\", [*]f32, true);\n"
       << "  @export_name(\"main\", fn()void);\n}\n";
  }
  // ---- pe.csl: the topology-agnostic gather chain ----
  result.peCsl = relayoutChainPeCsl(name, M * N, S);
  // ---- manifest.json: X arrives block-distributed; result read from PE 0 ----
  {
    llvm::raw_string_ostream os(result.manifestJson);
    os << "{\n  \"arch\": \"wse3\",\n  \"kernel\": \"block_gather\",\n"
       << "  \"launch\": \"main\",\n  \"cslc_params\": \"\",\n"
       << "  \"fabric_dims\": [" << (P + 9) << ", " << (P + 9) << "],\n"
       << "  \"fabric_offsets\": [4, 1],\n"
       << "  \"device_dtype\": \"f32\",\n  \"grid\": " << P << ",\n"
       << "  \"inputs\": [\n    { \"name\": \"" << name << "\", \"shape\": ["
       << M << ", " << N << "], \"dtype\": \"f32\", \"tiling\": \"blocks\" }\n"
       << "  ],\n  \"outputs\": [\n    { \"name\": \"" << name
       << "\", \"shape\": [" << M << ", " << N
       << "], \"dtype\": \"f32\", \"pe\": [0, 0] }\n  ]\n}\n";
  }
  result.sourcemapJson =
      std::string("{\n  \"entries\": [\n    { \"file\": \"pe.csl\", "
                  "\"line\": 1, \"fabric_op\": \"fabric.relayout\", "
                  "\"fabric_loc\": \"") +
      jsonEscape(locStr(relayout)) + "\", \"detail\": \"on-fabric block "
                                     "gather [" +
      std::to_string(P) + "," + std::to_string(P) + "] -> []\" }\n  ]\n}\n";
  return result;
}

/// The pe.csl for an on-fabric relayout *scatter* — the gather chain run in
/// reverse: PE 0 holds the whole tensor, sends all-but-its-own block on; each
/// later PE receives the rest, keeps the head block (its own), forwards the
/// tail. Topology-agnostic, like the gather body.
std::string relayoutScatterPeCsl(StringRef name, int64_t total, int64_t slab) {
  std::string out;
  llvm::raw_string_ostream os(out);
  os << "// CerebrasHLO on-fabric relayout scatter — generated, do not edit.\n"
     << "// PE 0 holds the whole tensor; each PE keeps its head block and\n"
     << "// forwards the tail to the next snake position.\n\n"
     << "param memcpy_params;\n"
     << "param pe_id: i16;\n"
     << "param recv_ext: i16;\n"
     << "param send_ext: i16;\n"
     << "param recv_color: color;\n"
     << "param send_color: color;\n\n"
     << "const sys_mod = @import_module(\"<memcpy/memcpy>\", memcpy_params);\n\n"
     << "const send_oq = @get_output_queue(2);\n"
     << "const recv_iq = @get_input_queue(2);\n"
     << "const exit_task_id: local_task_id = @get_local_task_id(9);\n"
     << "const recv_task_id: local_task_id = @get_local_task_id(10);\n"
     << "const SLAB: i16 = " << slab << ";\n\n"
     << "var buf = @zeros([" << total << "]f32);\n"
     << "var buf_ptr: [*]f32 = &buf;\n\n"
     << "fn send_next() void {\n"
     << "  const m = @get_dsd(mem1d_dsd, "
        ".{ .base_address = &buf[SLAB], .extent = send_ext });\n"
     << "  const f = @get_dsd(fabout_dsd, if (@is_arch(\"wse3\")) .{\n"
     << "              .extent = send_ext, .output_queue = send_oq\n"
     << "            } else .{\n"
     << "              .fabric_color = send_color, .extent = send_ext,\n"
     << "              .output_queue = send_oq\n"
     << "            });\n"
     << "  @fmovs(f, m, .{ .async = true, .activate = exit_task_id });\n"
     << "}\n\n"
     << "fn recv_prev() void {\n"
     << "  const m = @get_dsd(mem1d_dsd, "
        ".{ .base_address = &buf, .extent = recv_ext });\n"
     << "  const f = @get_dsd(fabin_dsd, "
        ".{ .extent = recv_ext, .input_queue = recv_iq });\n"
     << "  @fmovs(m, f, .{ .async = true, .activate = recv_task_id });\n"
     << "}\n\n"
     << "task recv_task() void {\n"
     << "  if (send_ext == 0) {\n"
     << "    sys_mod.unblock_cmd_stream();\n"
     << "  } else {\n"
     << "    send_next();\n"
     << "  }\n"
     << "}\n\n"
     << "task exit_task() void {\n"
     << "  sys_mod.unblock_cmd_stream();\n"
     << "}\n\n"
     << "fn main() void {\n"
     << "  if (recv_ext == 0) {\n"
     << "    if (send_ext == 0) {\n"
     << "      sys_mod.unblock_cmd_stream();\n"
     << "    } else {\n"
     << "      send_next();\n"
     << "    }\n"
     << "  } else {\n"
     << "    recv_prev();\n"
     << "  }\n"
     << "}\n\n"
     << "comptime {\n"
     << "  @bind_local_task(recv_task, recv_task_id);\n"
     << "  @bind_local_task(exit_task, exit_task_id);\n"
     << "  if (recv_ext > 0) {\n"
     << "    @initialize_queue(recv_iq, .{ .color = recv_color });\n"
     << "  }\n"
     << "  if (send_ext > 0) {\n"
     << "    @initialize_queue(send_oq,\n"
     << "      if (@is_arch(\"wse3\")) .{ .color = send_color } else .{});\n"
     << "  }\n"
     << "  @export_symbol(buf_ptr, \"" << name << "\");\n"
     << "  @export_symbol(main);\n}\n";
  return out;
}

/// Lower a `[]` -> `[P,P]` relayout: a tensor resident on PE(0,0) is
/// scattered, block by block, across a P×P PE tile, entirely on-fabric — the
/// mirror of emitBlockGather. The P² PEs are chained in the same snake order;
/// the stream flows forward (PE 0 -> 1 -> ...), each PE keeping its block.
FailureOr<EmitResult> emitBlockScatter(ProgramOp program, RelayoutOp relayout,
                                       DTensorType res, int P) {
  int64_t M = res.getShape()[0], N = res.getShape()[1];
  if (M % P != 0 || N % P != 0) {
    relayout.emitOpError("block-scatter: M=")
        << M << " N=" << N << " must be divisible by the grid " << P;
    return failure();
  }
  int n = P * P;
  if (n - 1 > 24) {
    relayout.emitOpError("block-scatter needs ")
        << (n - 1) << " hop colors, exceeding the 24-color WSE budget";
    return failure();
  }
  auto dist = relayout.getSource().getDefiningOp<DistOp>();
  if (!dist) {
    relayout.emitOpError("relayout emitter expects the source to be a "
                         "fabric.dist (a dist -> relayout -> collect program)");
    return failure();
  }
  std::string name = dist.getName().str();
  int64_t S = (M / P) * (N / P);

  auto snake = [&](int k) -> std::pair<int, int> {
    int r = k / P, w = k % P;
    return {(r % 2 == 0) ? w : P - 1 - w, r};
  };
  // PE r receives blocks r..n-1 (PE 0 receives none) and forwards r+1..n-1.
  auto recvExt = [&](int r) { return r == 0 ? int64_t(0) : int64_t(n - r) * S; };
  auto sendExt = [&](int r) { return int64_t(n - 1 - r) * S; };

  EmitResult result;
  // ---- layout.csl: the snake, the stream flowing forward ----
  {
    llvm::raw_string_ostream os(result.layoutCsl);
    os << "// CerebrasHLO on-fabric block scatter ([] -> [" << P << "," << P
       << "]) layout — generated.\n"
       << "// X[" << M << "," << N << "] resident on PE(0,0) is scattered "
       << "block by block along the snake across the P×P tile.\n";
    for (int j = 0; j < n - 1; ++j)
      os << "const c" << j << ": color = @get_color(" << j << ");\n";
    os << "\nconst memcpy = @import_module(\"<memcpy/get_params>\", "
          ".{ .width = "
       << P << ", .height = " << P << " });\n\n"
       << "layout {\n  @set_rectangle(" << P << ", " << P << ");\n";
    for (int k = 0; k < n; ++k) {
      auto [col, row] = snake(k);
      int rc = k > 0 ? k - 1 : 0;     // recv colour c_{k-1} (PE 0 receives none)
      int sc = k < n - 1 ? k : 0;     // send colour c_k (PE n-1 sends none)
      os << "  @set_tile_code(" << col << ", " << row << ", \"pe.csl\", .{\n"
         << "    .memcpy_params = memcpy.get_params(" << col << "),\n"
         << "    .pe_id = " << k << ", .recv_ext = " << recvExt(k)
         << ", .send_ext = " << sendExt(k) << ",\n"
         << "    .recv_color = c" << rc << ", .send_color = c" << sc
         << ",\n  });\n";
    }
    // hop j carries snake-j's stream forward to snake-(j+1).
    for (int j = 0; j < n - 1; ++j) {
      auto [c0, r0] = snake(j);
      auto [c1, r1] = snake(j + 1);
      const char *txJ, *rxJ1;
      if (r0 == r1) {
        bool eastOfJ = c1 > c0; // snake-(j+1) east of snake-j
        txJ = eastOfJ ? "EAST" : "WEST";
        rxJ1 = eastOfJ ? "WEST" : "EAST";
      } else {
        txJ = "SOUTH"; // snake-(j+1) is the row below
        rxJ1 = "NORTH";
      }
      os << "  @set_color_config(" << c0 << ", " << r0 << ", c" << j
         << ", .{ .routes = .{ .rx = .{ RAMP }, .tx = .{ " << txJ
         << " } } });\n"
         << "  @set_color_config(" << c1 << ", " << r1 << ", c" << j
         << ", .{ .routes = .{ .rx = .{ " << rxJ1 << " }, .tx = .{ RAMP } } });"
            "\n";
    }
    os << "  @export_name(\"" << name << "\", [*]f32, true);\n"
       << "  @export_name(\"main\", fn()void);\n}\n";
  }
  result.peCsl = relayoutScatterPeCsl(name, M * N, S);
  // ---- manifest.json: X resident on PE 0; result block-distributed ----
  {
    llvm::raw_string_ostream os(result.manifestJson);
    os << "{\n  \"arch\": \"wse3\",\n  \"kernel\": \"block_scatter\",\n"
       << "  \"launch\": \"main\",\n  \"cslc_params\": \"\",\n"
       << "  \"fabric_dims\": [" << (P + 9) << ", " << (P + 9) << "],\n"
       << "  \"fabric_offsets\": [4, 1],\n"
       << "  \"device_dtype\": \"f32\",\n  \"grid\": " << P << ",\n"
       << "  \"inputs\": [\n    { \"name\": \"" << name << "\", \"shape\": ["
       << M << ", " << N << "], \"dtype\": \"f32\", \"pe\": [0, 0] }\n"
       << "  ],\n  \"outputs\": [\n    { \"name\": \"" << name
       << "\", \"shape\": [" << M << ", " << N
       << "], \"dtype\": \"f32\", \"tiling\": \"blocks\" }\n  ]\n}\n";
  }
  result.sourcemapJson =
      std::string("{\n  \"entries\": [\n    { \"file\": \"pe.csl\", "
                  "\"line\": 1, \"fabric_op\": \"fabric.relayout\", "
                  "\"fabric_loc\": \"") +
      jsonEscape(locStr(relayout)) + "\", \"detail\": \"on-fabric block "
                                     "scatter [] -> [" +
      std::to_string(P) + "," + std::to_string(P) + "]\" }\n  ]\n}\n";
  return result;
}

/// Lower a `fabric.relayout` that re-shards a dtensor on the fabric — the
/// last §17.5-step-5 increment. A standalone `dist -> relayout -> collect`
/// program whose relayout takes a `[T,1]` row-sharded tensor to an unsharded
/// `[]` one is emitted as an on-fabric **gather**: X's M rows live one slab
/// per PE on a 1xT strip; the slabs chain westward — PE r appends what it
/// receives from the east after its own slab and forwards the lot to PE r-1 —
/// so PE 0 ends with the whole tensor. A `[P,P]` source is the 2-D block
/// gather above. No host gather; the re-shard is genuine fabric routing
/// (DESIGN.md §17.3, §17.5).
FailureOr<EmitResult> emitRelayoutKernel(ProgramOp program,
                                         RelayoutOp relayout) {
  auto src = dyn_cast<DTensorType>(relayout.getSource().getType());
  auto res = dyn_cast<DTensorType>(relayout.getResult().getType());
  // The 2-D paths: a `[P,P]` block-distributed source gathered to `[]`, or
  // an unsharded source scattered to `[P,P]`.
  if (src && res && src.getElementType().isF32() &&
      blockShardFactor(src) && rowShardFactor(res) == 0 &&
      blockShardFactor(res) == 0)
    return emitBlockGather(program, relayout, src, blockShardFactor(src));
  if (src && res && src.getElementType().isF32() &&
      blockShardFactor(res) && rowShardFactor(src) == 0 &&
      blockShardFactor(src) == 0)
    return emitBlockScatter(program, relayout, res, blockShardFactor(res));
  int T = src ? rowShardFactor(src) : 0;
  if (!src || !res || src.getShape().size() != 2 ||
      !src.getElementType().isF32() || T < 2 || rowShardFactor(res) != 0) {
    relayout.emitOpError("relayout emitter supports an f32 2-D "
                         "`[T,1]` -> `[]` or `[P,P]` -> `[]` on-fabric "
                         "gather");
    return failure();
  }
  if (T - 1 > 24) {
    relayout.emitOpError("relayout gather needs ")
        << (T - 1) << " hop colors, exceeding the 24-color WSE budget";
    return failure();
  }
  int64_t M = src.getShape()[0], N = src.getShape()[1];
  if (M % T != 0) {
    relayout.emitOpError("relayout gather: row count ")
        << M << " is not divisible by the shard factor " << T;
    return failure();
  }
  int64_t S = (M / T) * N; // one PE's slab, in elements
  auto dist = relayout.getSource().getDefiningOp<DistOp>();
  if (!dist) {
    relayout.emitOpError("relayout emitter expects the source to be a "
                         "fabric.dist (a dist -> relayout -> collect program)");
    return failure();
  }
  std::string name = dist.getName().str();

  // Per-PE r: receives (T-1-r) slabs from the east, forwards (T-r) — its own
  // slab plus what it received — to the west. PE 0 forwards nothing; PE T-1
  // receives nothing.
  auto recvExt = [&](int r) { return (T - 1 - r) * S; };
  auto sendExt = [&](int r) { return r == 0 ? int64_t(0) : (T - r) * S; };

  EmitResult result;
  // ---- layout.csl: a 1xT strip, T-1 westward hop colors ----
  {
    llvm::raw_string_ostream os(result.layoutCsl);
    os << "// CerebrasHLO on-fabric relayout (gather [" << T
       << ",1] -> []) layout — generated.\n"
       << "// X[" << M << "," << N << "] is row-sharded across " << T
       << " PEs; the slabs chain west, PE 0 ends with the whole tensor\n"
       << "// (DESIGN.md §17.5 step 5).\n";
    for (int j = 0; j < T - 1; ++j)
      os << "const c" << j << ": color = @get_color(" << j << ");\n";
    os << "\nconst memcpy = @import_module(\"<memcpy/get_params>\", "
          ".{ .width = "
       << T << ", .height = 1 });\n\n"
       << "layout {\n  @set_rectangle(" << T << ", 1);\n";
    for (int r = 0; r < T; ++r) {
      int rc = r < T - 1 ? r : 0;     // color received on (hop r)
      int sc = r > 0 ? r - 1 : 0;     // color sent on (hop r-1)
      os << "  @set_tile_code(" << r << ", 0, \"pe.csl\", .{\n"
         << "    .memcpy_params = memcpy.get_params(" << r << "),\n"
         << "    .pe_id = " << r << ", .recv_ext = " << recvExt(r)
         << ", .send_ext = " << sendExt(r) << ",\n"
         << "    .recv_color = c" << rc << ", .send_color = c" << sc
         << ",\n  });\n";
    }
    // hop j carries PE j+1's stream west to PE j.
    for (int j = 0; j < T - 1; ++j)
      os << "  @set_color_config(" << (j + 1) << ", 0, c" << j
         << ", .{ .routes = .{ .rx = .{ RAMP }, .tx = .{ WEST } } });\n"
         << "  @set_color_config(" << j << ", 0, c" << j
         << ", .{ .routes = .{ .rx = .{ EAST }, .tx = .{ RAMP } } });\n";
    os << "  @export_name(\"" << name << "\", [*]f32, true);\n"
       << "  @export_name(\"main\", fn()void);\n}\n";
  }
  // ---- pe.csl: the topology-agnostic gather chain ----
  result.peCsl = relayoutChainPeCsl(name, M * N, S);
  // ---- manifest.json: X arrives row-tiled, the result is read from PE 0 ----
  {
    llvm::raw_string_ostream os(result.manifestJson);
    os << "{\n  \"arch\": \"wse3\",\n  \"kernel\": \"relayout_gather\",\n"
       << "  \"launch\": \"main\",\n  \"cslc_params\": \"\",\n"
       << "  \"fabric_dims\": [" << (T + 9) << ", 3],\n"
       << "  \"fabric_offsets\": [4, 1],\n"
       << "  \"device_dtype\": \"f32\",\n  \"tiles\": " << T << ",\n"
       << "  \"inputs\": [\n    { \"name\": \"" << name << "\", \"shape\": ["
       << M << ", " << N << "], \"dtype\": \"f32\", \"tiling\": \"rows\" }\n"
       << "  ],\n  \"outputs\": [\n    { \"name\": \"" << name
       << "\", \"shape\": [" << M << ", " << N
       << "], \"dtype\": \"f32\", \"pe\": [0, 0] }\n  ]\n}\n";
  }
  result.sourcemapJson =
      std::string("{\n  \"entries\": [\n    { \"file\": \"pe.csl\", "
                  "\"line\": 1, \"fabric_op\": \"fabric.relayout\", "
                  "\"fabric_loc\": \"") +
      jsonEscape(locStr(relayout)) + "\", \"detail\": \"on-fabric gather [" +
      std::to_string(T) + ",1] -> []\" }\n  ]\n}\n";
  return result;
}

FailureOr<EmitResult> emitGemm(ProgramOp program) {
  FailureOr<GemmSpec> spec = matchGemm(program);
  if (failed(spec))
    return failure();

  EmitResult result;
  if (spec->grid == 1) {
    // Single PE: the correctness-first scalar triple loop (P1).
    std::vector<SrcEntry> smap;
    result.peCsl = buildPeCsl(*spec, smap);
    result.layoutCsl = buildLayoutCsl(*spec);
    result.manifestJson = buildManifest(*spec);
    result.sourcemapJson = buildSourcemap(smap);
  } else {
    // Spatial SUMMA on a PxP rectangle: select the hand-tuned kernel
    // template (DESIGN.md §6, D5). The template is fully parameterised by
    // cslc --params, so its CSL is emitted verbatim.
    result.layoutCsl = kSpatialGemmLayoutCsl;
    result.peCsl = kSpatialGemmPeCsl;
    result.manifestJson = buildSpatialManifest(*spec);
    result.sourcemapJson = buildSpatialSourcemap(*spec);
  }
  return result;
}

/// Composed spatial GEMM (DESIGN.md §17.5 slice 2b): emit the relocatable
/// SUMMA template that sits inside a wider composer grid. The MVP scope is
/// a 1-rect program (so the wider grid degenerates to the [P,P] sub-block
/// at origin (0,0)); slice 2b.2 will generalise to mixed [P,P] + [1,1]
/// layouts as composed-program support grows.
///
/// Differs from `emitGemm`'s spatial path in two ways:
///   1. Emits the 6-file sub-rect kernel (pe.csl + layout.csl + filler.csl
///      + the vendor fork of <collectives_2d>), not the SDK's 2-file kernel.
///   2. Carries W/H/Cb/Rb cslc params so the same template can later sit at
///      a non-zero origin inside a composer's wider grid.
FailureOr<EmitResult> emitComposedSpatial(ProgramOp program) {
  FailureOr<GemmSpec> spec = matchGemm(program);
  if (failed(spec))
    return failure();
  if (spec->grid <= 1) {
    program.emitOpError("emitComposedSpatial expects a spatial gemm (P>1)");
    return failure();
  }
  int64_t P = spec->grid, Mt = spec->m / P, Kt = spec->k / P,
          Nt = spec->n / P;
  // For the MVP, the sub-block fills the whole composer grid: W=H=P, origin
  // (0,0). Slice 2b.2 will set W/H to the composer's wider grid and choose
  // an origin that leaves room for [1,1] cells around the block.
  int64_t W = P, H = P, Cb = 0, Rb = 0;

  EmitResult result;
  result.layoutCsl = kSpatialGemmSubrectLayoutCsl;
  result.peCsl = kSpatialGemmSubrectPeCsl;
  result.extraFiles = {
      {"filler.csl", kSpatialGemmSubrectFillerCsl},
      {"collectives_2d_subrect/params.csl",
       kSpatialGemmSubrectC2dParamsCsl},
      {"collectives_2d_subrect/pe.csl", kSpatialGemmSubrectC2dPeCsl},
      {"collectives_2d_subrect/ctrl_wavelet.csl",
       kSpatialGemmSubrectC2dCtrlCsl},
  };

  // Manifest mirrors `buildSpatialManifest` but carries the extra W/H/Cb/Rb
  // cslc params and labels the kernel `spatial_gemm_subrect` (so the runner
  // can branch on origin if needed).
  {
    llvm::raw_string_ostream os(result.manifestJson);
    os << "{\n"
       << "  \"arch\": \"wse3\",\n"
       << "  \"kernel\": \"spatial_gemm_subrect\",\n"
       << "  \"launch\": \"main\",\n"
       << "  \"grid\": [" << P << ", " << P << "],\n"
       << "  \"tile\": { \"Mt\": " << Mt << ", \"Kt\": " << Kt
       << ", \"Nt\": " << Nt << " },\n"
       << "  \"origin\": [" << Cb << ", " << Rb << "],\n"
       << "  \"cslc_params\": \"W:" << W << ",H:" << H << ",Cb:" << Cb
       << ",Rb:" << Rb << ",P:" << P << ",Mt:" << Mt << ",Kt:" << Kt
       << ",Nt:" << Nt << "\",\n"
       << "  \"fabric_dims\": [" << (W + 7) << ", " << (H + 2) << "],\n"
       << "  \"fabric_offsets\": [4, 1],\n"
       << "  \"device_dtype\": \"f32\",\n"
       << "  \"inputs\": [\n"
       << "    { \"name\": \"A\", \"shape\": [" << spec->m << ", " << spec->k
       << "], \"dtype\": \"f32\" },\n"
       << "    { \"name\": \"B\", \"shape\": [" << spec->k << ", " << spec->n
       << "], \"dtype\": \"f32\" }\n"
       << "  ],\n"
       << "  \"outputs\": [\n"
       << "    { \"name\": \"C\", \"shape\": [" << spec->m << ", " << spec->n
       << "], \"dtype\": \"f32\" }\n"
       << "  ]\n}\n";
  }
  {
    llvm::raw_string_ostream os(result.sourcemapJson);
    os << "{\n  \"entries\": [\n"
       << "    { \"file\": \"pe.csl\", \"line\": 1, \"fabric_op\": "
       << "\"fabric.kernel\", \"fabric_loc\": \"" << jsonEscape(spec->kernelLoc)
       << "\", \"detail\": \"spatial_gemm_subrect SUMMA " << P << "x" << P
       << " at origin (" << Cb << "," << Rb << ")\" }\n  ]\n}\n";
  }
  return result;
}

/// Composed spatial GEMM with a downstream [1,1] @add consumer
/// (DESIGN.md §17.5 slice 2d). Matches the slice-2a IR shape: one
/// [P,P] rect carrying shard[P,P] @gemm; one program-level fabric.relayout
/// narrowing it to unsharded; one [1,1] rect with @add consuming the
/// relayout plus a host dist. Emits the slice-2c.3 CSL — SUMMA + on-fabric
/// gather + on-fabric route + add at the consumer — by stamping the
/// embedded sub-rect templates with gather/route_out/consumer_kind=1.
FailureOr<EmitResult> emitComposedSpatial2Op(ProgramOp program) {
  // ---- pattern match ----
  SmallVector<RectOp> rects;
  program.getBody().walk([&](RectOp r) { rects.push_back(r); });
  if (rects.size() != 2) {
    program.emitOpError("composed spatial 2-op expects exactly 2 fabric.rects");
    return failure();
  }
  SmallVector<RelayoutOp> relayouts;
  program.walk([&](RelayoutOp r) { relayouts.push_back(r); });
  if (relayouts.size() != 1) {
    program.emitOpError("composed spatial+add expects exactly 1 program-level "
                        "fabric.relayout (the spatial gemm output gather)");
    return failure();
  }
  RectOp gemmRect = rects[0], addRect = rects[1];
  ArrayRef<int64_t> gShape = gemmRect.getShape();
  if (gShape.size() != 2 || gShape[0] != gShape[1] || gShape[0] < 2) {
    gemmRect.emitOpError("composed spatial+add: first rect must be a PxP "
                         "(P>1) spatial gemm");
    return failure();
  }
  int P = static_cast<int>(gShape[0]);
  ArrayRef<int64_t> aShape = addRect.getShape();
  if (aShape.size() != 2 || aShape[0] != 1 || aShape[1] != 1) {
    addRect.emitOpError("composed spatial+add: second rect must be [1,1]");
    return failure();
  }

  // Locate the two kernels and their dists/collect.
  KernelOp gemmK, addK;
  SmallVector<DistOp> gemmDists, addDists;
  gemmRect.walk([&](Operation *op) {
    if (auto k = dyn_cast<KernelOp>(op))
      gemmK = k;
    if (auto d = dyn_cast<DistOp>(op))
      gemmDists.push_back(d);
  });
  CollectOp collectY;
  addRect.walk([&](Operation *op) {
    if (auto k = dyn_cast<KernelOp>(op))
      addK = k;
    if (auto d = dyn_cast<DistOp>(op))
      addDists.push_back(d);
    if (auto c = dyn_cast<CollectOp>(op))
      collectY = c;
  });
  if (!gemmK || gemmK.getCallee() != "gemm" || gemmDists.size() != 2) {
    gemmRect.emitOpError("composed spatial 2-op: first rect must hold @gemm "
                         "with two fabric.dist operands");
    return failure();
  }
  if (!addK || !collectY) {
    addRect.emitOpError("composed spatial 2-op: second rect must hold a "
                        "consumer kernel and a fabric.collect");
    return failure();
  }
  // Downstream consumer dispatch: add / mul (2 operands: route + host D)
  // and gelu (1 operand: route only) are the currently-wired kernels.
  StringRef consumerCallee = addK.getCallee();
  int consumerKind;
  unsigned wantDists;
  if (consumerCallee == "add" && addDists.size() == 1) {
    consumerKind = 1;
    wantDists = 1;
  } else if (consumerCallee == "gelu" && addDists.size() == 0) {
    consumerKind = 2;
    wantDists = 0;
  } else if (consumerCallee == "mul" && addDists.size() == 1) {
    consumerKind = 3;
    wantDists = 1;
  } else if (consumerCallee == "sub" && addDists.size() == 1) {
    consumerKind = 4;
    wantDists = 1;
  } else if (consumerCallee == "div" && addDists.size() == 1) {
    consumerKind = 5;
    wantDists = 1;
  } else if (consumerCallee == "rmsnorm" && addDists.size() == 1) {
    // rmsnorm's host dist is `gamma`, a 1-D vector of length N (not M*N
    // like the elementwise consumers).
    consumerKind = 6;
    wantDists = 1;
  } else {
    addK.emitOpError("composed spatial 2-op: only @add/@mul/@sub/@div/"
                     "@rmsnorm (with 1 host dist) or @gelu (no host dist) "
                     "is wired today; got ")
        << consumerCallee << " with " << addDists.size() << " dist(s)";
    return failure();
  }

  // Validate dimensions: gemm I/O is f32 2-D shard[P,P]; relayout source
  // matches gemm result; add second operand and output shape match.
  auto dtOf = [](Value v) { return dyn_cast<DTensorType>(v.getType()); };
  DTensorType a = dtOf(gemmK.getInputs()[0]),
              b = dtOf(gemmK.getInputs()[1]),
              c = dtOf(gemmK.getOutputs()[0]);
  for (DTensorType t : {a, b, c}) {
    if (!t || !t.getElementType().isF32() || t.getShape().size() != 2 ||
        blockShardFactor(t) != P) {
      gemmK.emitOpError("composed spatial+add: gemm operands must be f32 2-D "
                        "dtensors with shard[P,P] layout");
      return failure();
    }
  }
  int64_t M = a.getShape()[0], K = a.getShape()[1], N = b.getShape()[1];
  if (b.getShape()[0] != K || c.getShape()[0] != M || c.getShape()[1] != N) {
    gemmK.emitOpError("composed spatial+add: gemm shapes are not A@B=C");
    return failure();
  }
  if (M % P || K % P || N % P) {
    gemmK.emitOpError("composed spatial+add: M, K, N must divide P");
    return failure();
  }
  int64_t Mt = M / P, Kt = K / P, Nt = N / P;

  // The downstream consumer: layout matches the relayout result (= unsharded).
  DTensorType y = dtOf(addK.getOutputs()[0]);
  if (!y || y.getShape().size() != 2 || y.getShape()[0] != M ||
      y.getShape()[1] != N) {
    addK.emitOpError("composed spatial 2-op: downstream output shape must "
                     "match M x N");
    return failure();
  }

  // Name mapping: the IR uses g0/g1/g2/Y; the embedded templates export
  // A/B/D/Y at known PE coordinates. Carry the IR -> device map in the
  // manifest so the host runner can h2d/d2h by IR name. `addD` is empty
  // when the consumer is gelu (no host operand).
  std::string gemmA = gemmDists[0].getName().str();
  std::string gemmB = gemmDists[1].getName().str();
  std::string addD  = wantDists > 0 ? addDists[0].getName().str() : "";
  std::string outY  = collectY.getName().str();

  // Placement: [P,P] sub-block at (Cb=1, Rb=0), consumer at PE(0, 0) —
  // one-hop WEST route. Mirrors examples/p3_gemm_subrect/run_compose.sh.
  int Cb = 1, Rb = 0;
  int W = Cb + P + 3;            // SUMMA + 3-column margin
  int Hgrid = std::max(Rb + P, 1);
  int routeColorId = 2;
  int consumerCol = 0, consumerRow = 0;

  EmitResult result;
  result.layoutCsl = kSpatialGemmSubrectLayoutCsl;
  result.peCsl     = kSpatialGemmSubrectPeCsl;
  result.extraFiles = {
      {"filler.csl",                              kSpatialGemmSubrectFillerCsl},
      {"pe_consumer.csl",                         kSpatialGemmSubrectConsumerCsl},
      {"pe_consumer_add.csl",                     kSpatialGemmSubrectConsumerAddCsl},
      {"pe_consumer_gelu.csl",                    kSpatialGemmSubrectConsumerGeluCsl},
      {"pe_consumer_mul.csl",                     kSpatialGemmSubrectConsumerMulCsl},
      {"pe_consumer_sub.csl",                     kSpatialGemmSubrectConsumerSubCsl},
      {"pe_consumer_div.csl",                     kSpatialGemmSubrectConsumerDivCsl},
      {"pe_consumer_rmsnorm.csl",                 kSpatialGemmSubrectConsumerRmsCsl},
      {"my_broadcast.csl",                        kSpatialGemmSubrectMyBroadcastCsl},
      // c2d/params.csl is still used by layout.csl for the DimParams
      // struct shape; the rest of the vendor fork is no longer imported
      // anywhere but stays embedded for the buffered run_gather.sh path.
      {"collectives_2d_subrect/params.csl",       kSpatialGemmSubrectC2dParamsCsl},
      {"collectives_2d_subrect/pe.csl",           kSpatialGemmSubrectC2dPeCsl},
      {"collectives_2d_subrect/ctrl_wavelet.csl", kSpatialGemmSubrectC2dCtrlCsl},
  };
  {
    llvm::raw_string_ostream os(result.manifestJson);
    os << "{\n"
       << "  \"arch\": \"wse3\",\n"
       << "  \"kernel\": \"spatial_gemm_subrect_"
       << consumerCallee.str() << "\",\n"
       << "  \"launch\": \"main\",\n"
       << "  \"grid\": [" << P << ", " << P << "],\n"
       << "  \"tile\": { \"Mt\": " << Mt << ", \"Kt\": " << Kt
       << ", \"Nt\": " << Nt << " },\n"
       << "  \"origin\": [" << Cb << ", " << Rb << "],\n"
       << "  \"consumer\": [" << consumerCol << ", " << consumerRow << "],\n"
       << "  \"cslc_params\": \"W:" << W << ",H:" << Hgrid << ",Cb:" << Cb
       << ",Rb:" << Rb << ",P:" << P << ",Mt:" << Mt << ",Kt:" << Kt
       << ",Nt:" << Nt << ",gather:1,route_out:1,route_color_id:"
       << routeColorId << ",consumer_col:" << consumerCol
       << ",consumer_row:" << consumerRow
       << ",consumer_kind:" << consumerKind << ",streaming:1\",\n"
       << "  \"fabric_dims\": [" << (W + 7) << ", " << (Hgrid + 2) << "],\n"
       << "  \"fabric_offsets\": [4, 1],\n"
       << "  \"device_dtype\": \"f32\",\n"
       << "  \"inputs\": [\n"
       << "    { \"name\": \"" << gemmA << "\", \"shape\": [" << M << ", "
       << K << "], \"dtype\": \"f32\", \"device_name\": \"A\", "
       << "\"pe\": [" << Cb << ", " << Rb << "], \"tiling\": \"cliff\" },\n"
       << "    { \"name\": \"" << gemmB << "\", \"shape\": [" << K << ", "
       << N << "], \"dtype\": \"f32\", \"device_name\": \"B\", "
       << "\"pe\": [" << Cb << ", " << Rb << "], \"tiling\": \"cliff\" }";
    if (wantDists > 0) {
      // rmsnorm's host dist is `gamma`, a length-N 1-D vector laid out
      // row-major (no snake reorder — gamma broadcasts across rows). Every
      // other consumer takes a host operand `D` shaped like Y and pre-
      // ordered into the snake layout the route delivers C in.
      bool isRms = consumerKind == 6;
      const char *dev = isRms ? "gamma" : "D";
      const char *tile = isRms ? "row_major" : "snake";
      os << ",\n    { \"name\": \"" << addD << "\", \"shape\": [";
      if (isRms)
        os << N;
      else
        os << M << ", " << N;
      os << "], \"dtype\": \"f32\", \"device_name\": \"" << dev << "\", "
         << "\"pe\": [" << consumerCol << ", " << consumerRow
         << "], \"tiling\": \"" << tile << "\" }";
    }
    os << "\n  ],\n"
       << "  \"outputs\": [\n"
       << "    { \"name\": \"" << outY << "\", \"shape\": [" << M << ", " << N
       << "], \"dtype\": \"f32\", \"device_name\": \"Y\", "
       << "\"pe\": [" << consumerCol << ", " << consumerRow
       << "], \"tiling\": \"snake\" }\n"
       << "  ]\n}\n";
  }
  {
    llvm::raw_string_ostream os(result.sourcemapJson);
    os << "{\n  \"entries\": [\n"
       << "    { \"file\": \"pe.csl\", \"line\": 1, "
       << "\"fabric_op\": \"fabric.kernel\", \"fabric_loc\": \""
       << jsonEscape(locStr(gemmK))
       << "\", \"detail\": \"spatial_gemm_subrect_add SUMMA " << P << "x"
       << P << " at (" << Cb << "," << Rb << ") -> add at PE("
       << consumerCol << "," << consumerRow << ")\" }\n  ]\n}\n";
  }
  return result;
}

/// Multi-block spatial composer (DESIGN.md §17.5 slice 2b.3) — detects
/// N parallel `[P,P] gemm + relayout + [1,1] consumer` chains in the
/// program and emits them as N independent SUMMA sub-blocks at disjoint
/// columns of a single wider grid. All chains run concurrently; the
/// host reads each consumer's Y by its own PE coords. Supports 2 ≤ N ≤ 4
/// (the layout_multi.csl template caps at 4 blocks; K=5+ needs another
/// pair of per-block params).
FailureOr<EmitResult> emitComposedSpatialNGemmsParallel(ProgramOp program) {
  SmallVector<RectOp> rects;
  program.getBody().walk([&](RectOp r) { rects.push_back(r); });
  SmallVector<RelayoutOp> relayouts;
  program.walk([&](RelayoutOp r) { relayouts.push_back(r); });
  if (rects.size() % 2 != 0 || rects.size() < 4 || rects.size() > 8 ||
      relayouts.size() * 2 != rects.size()) {
    program.emitOpError("composed spatial multi: expected 2K rects + K "
                        "relayouts with 2 ≤ K ≤ 4");
    return failure();
  }
  int K = static_cast<int>(rects.size() / 2);

  struct Chain {
    RectOp gemmRect, addRect;
    KernelOp gemmK, addK;
    SmallVector<DistOp> gemmDists;
    SmallVector<DistOp> addDists;
    CollectOp collectY;
    int64_t M, K, N, Mt, Kt, Nt;
    int consumerKind;
    unsigned wantDists;
    std::string gemmA, gemmB, addD, outY;
    StringRef consumerCallee;
  };

  auto dtOf = [](Value v) { return dyn_cast<DTensorType>(v.getType()); };
  SmallVector<Chain, 4> chains(K);
  int P_global = 0;
  for (int i = 0; i < K; ++i) {
    Chain &ch = chains[i];
    ch.gemmRect = rects[2 * i];
    ch.addRect = rects[2 * i + 1];
    ArrayRef<int64_t> gs = ch.gemmRect.getShape();
    ArrayRef<int64_t> as = ch.addRect.getShape();
    if (gs.size() != 2 || gs[0] != gs[1] || gs[0] < 2 || as.size() != 2 ||
        as[0] != 1 || as[1] != 1) {
      ch.gemmRect.emitOpError("composed spatial multi: pair " +
                              std::to_string(i) +
                              " must be PxP gemm + [1,1] consumer");
      return failure();
    }
    int P = static_cast<int>(gs[0]);
    if (P_global == 0)
      P_global = P;
    else if (P_global != P) {
      ch.gemmRect.emitOpError(
          "composed spatial multi: all gemm sub-blocks must share the same "
          "P (got ")
          << P << " vs " << P_global << ")";
      return failure();
    }
    ch.gemmRect.walk([&](Operation *op) {
      if (auto k = dyn_cast<KernelOp>(op))
        ch.gemmK = k;
      if (auto d = dyn_cast<DistOp>(op))
        ch.gemmDists.push_back(d);
    });
    ch.addRect.walk([&](Operation *op) {
      if (auto k = dyn_cast<KernelOp>(op))
        ch.addK = k;
      if (auto d = dyn_cast<DistOp>(op))
        ch.addDists.push_back(d);
      if (auto c = dyn_cast<CollectOp>(op))
        ch.collectY = c;
    });
    if (!ch.gemmK || ch.gemmK.getCallee() != "gemm" ||
        ch.gemmDists.size() != 2 || !ch.addK) {
      ch.gemmRect.emitOpError("composed spatial multi: pair " +
                              std::to_string(i) +
                              " malformed (gemm with 2 dists + consumer "
                              "kernel)");
      return failure();
    }
    DTensorType a = dtOf(ch.gemmK.getInputs()[0]),
                b = dtOf(ch.gemmK.getInputs()[1]),
                c = dtOf(ch.gemmK.getOutputs()[0]);
    for (DTensorType t : {a, b, c}) {
      if (!t || !t.getElementType().isF32() || t.getShape().size() != 2 ||
          blockShardFactor(t) != P) {
        ch.gemmK.emitOpError("composed spatial multi: gemm operands must be "
                             "f32 2-D dtensors with shard[P,P] layout");
        return failure();
      }
    }
    ch.M = a.getShape()[0];
    ch.K = a.getShape()[1];
    ch.N = b.getShape()[1];
    if (b.getShape()[0] != ch.K || c.getShape()[0] != ch.M ||
        c.getShape()[1] != ch.N) {
      ch.gemmK.emitOpError("composed spatial multi: gemm shapes are not A@B=C");
      return failure();
    }
    if (ch.M % P || ch.K % P || ch.N % P) {
      ch.gemmK.emitOpError("composed spatial multi: M/K/N must divide P");
      return failure();
    }
    ch.Mt = ch.M / P;
    ch.Kt = ch.K / P;
    ch.Nt = ch.N / P;
    ch.consumerCallee = ch.addK.getCallee();
    if (ch.consumerCallee == "add" && ch.addDists.size() == 1) {
      ch.consumerKind = 1;
      ch.wantDists = 1;
    } else if (ch.consumerCallee == "gelu" && ch.addDists.size() == 0) {
      ch.consumerKind = 2;
      ch.wantDists = 0;
    } else if (ch.consumerCallee == "mul" && ch.addDists.size() == 1) {
      ch.consumerKind = 3;
      ch.wantDists = 1;
    } else if (ch.consumerCallee == "sub" && ch.addDists.size() == 1) {
      ch.consumerKind = 4;
      ch.wantDists = 1;
    } else if (ch.consumerCallee == "div" && ch.addDists.size() == 1) {
      ch.consumerKind = 5;
      ch.wantDists = 1;
    } else if (ch.consumerCallee == "rmsnorm" && ch.addDists.size() == 1) {
      ch.consumerKind = 6;
      ch.wantDists = 1;
    } else {
      ch.addK.emitOpError("composed spatial multi: unsupported consumer "
                          "callee on pair ")
          << i << ": " << ch.consumerCallee;
      return failure();
    }
    ch.gemmA = ch.gemmDists[0].getName().str();
    ch.gemmB = ch.gemmDists[1].getName().str();
    ch.addD = ch.wantDists > 0 ? ch.addDists[0].getName().str() : "";
    if (ch.collectY)
      ch.outY = ch.collectY.getName().str();
    else
      ch.outY = "Y" + std::to_string(i); // synthetic name for the
                                          // unread chain
  }
  for (int i = 1; i < K; ++i) {
    if (chains[i].M != chains[0].M || chains[i].N != chains[0].N ||
        chains[i].K != chains[0].K) {
      program.emitOpError("composed spatial multi: all pairs must share the "
                          "same M/K/N (MVP restriction)");
      return failure();
    }
  }
  int P = P_global;
  int64_t Mt = chains[0].Mt, Kt = chains[0].Kt, Nt = chains[0].Nt;
  int64_t M = chains[0].M, K_dim = chains[0].K, N = chains[0].N;

  // Placement: K PxP sub-blocks tiled in a row. Each block has a consumer
  // cell immediately WEST of it; blocks are separated by a one-column
  // margin so the route hops don't share fabric lines.
  //   For P=4, K=2:  0       1..4    5       6       7..10
  //                  cons0   block0  margin  cons1   block1
  //   For P=4, K=3:  add another (margin + cons + block) on the right.
  SmallVector<int> Cb(K), Rb(K), consumerCol(K), consumerRow(K);
  int cursor = 0;
  for (int i = 0; i < K; ++i) {
    consumerCol[i] = cursor;
    consumerRow[i] = 0;
    Cb[i] = cursor + 1;
    Rb[i] = 0;
    cursor = Cb[i] + P + 1;  // block width + 1-column margin to next
  }
  int W = cursor + 2;  // trailing margin
  int Hgrid = std::max(P, 1);
  int routeColorId = 2;

  EmitResult result;
  result.layoutCsl = kSpatialGemmSubrectLayoutMultiCsl;
  result.peCsl = kSpatialGemmSubrectPeCsl;
  result.extraFiles = {
      {"filler.csl", kSpatialGemmSubrectFillerCsl},
      {"pe_consumer.csl", kSpatialGemmSubrectConsumerCsl},
      {"pe_consumer_add.csl", kSpatialGemmSubrectConsumerAddCsl},
      {"pe_consumer_gelu.csl", kSpatialGemmSubrectConsumerGeluCsl},
      {"pe_consumer_mul.csl", kSpatialGemmSubrectConsumerMulCsl},
      {"pe_consumer_sub.csl", kSpatialGemmSubrectConsumerSubCsl},
      {"pe_consumer_div.csl", kSpatialGemmSubrectConsumerDivCsl},
      {"pe_consumer_rmsnorm.csl", kSpatialGemmSubrectConsumerRmsCsl},
      {"my_broadcast.csl", kSpatialGemmSubrectMyBroadcastCsl},
      {"collectives_2d_subrect/params.csl",
       kSpatialGemmSubrectC2dParamsCsl},
      {"collectives_2d_subrect/pe.csl", kSpatialGemmSubrectC2dPeCsl},
      {"collectives_2d_subrect/ctrl_wavelet.csl",
       kSpatialGemmSubrectC2dCtrlCsl},
  };

  llvm::raw_string_ostream os(result.manifestJson);
  os << "{\n"
     << "  \"arch\": \"wse3\",\n"
     << "  \"kernel\": \"spatial_gemm_subrect_multi\",\n"
     << "  \"launch\": \"main\",\n"
     << "  \"grid\": [" << P << ", " << P << "],\n"
     << "  \"tile\": { \"Mt\": " << Mt << ", \"Kt\": " << Kt << ", \"Nt\": "
     << Nt << " },\n"
     << "  \"origins\": [";
  for (int i = 0; i < K; ++i)
    os << (i ? ", " : "") << "[" << Cb[i] << ", " << Rb[i] << "]";
  os << "],\n"
     << "  \"consumers\": [";
  for (int i = 0; i < K; ++i)
    os << (i ? ", " : "") << "[" << consumerCol[i] << ", " << consumerRow[i]
       << "]";
  os << "],\n";

  // cslc params: shared + per-block. Defaults of 0 in the layout cover
  // blocks 2 and 3 when K < 4.
  os << "  \"cslc_params\": \"W:" << W << ",H:" << Hgrid << ",P:" << P
     << ",Mt:" << Mt << ",Kt:" << Kt << ",Nt:" << Nt
     << ",gather:1,route_out:1,route_color_id:" << routeColorId
     << ",streaming:1,num_blocks:" << K;
  for (int i = 0; i < K; ++i) {
    os << ",Cb" << i << ":" << Cb[i] << ",Rb" << i << ":" << Rb[i]
       << ",consumer_col" << i << ":" << consumerCol[i]
       << ",consumer_row" << i << ":" << consumerRow[i]
       << ",consumer_kind" << i << ":" << chains[i].consumerKind;
  }
  os << "\",\n"
     << "  \"fabric_dims\": [" << (W + 7) << ", " << (Hgrid + 2) << "],\n"
     << "  \"fabric_offsets\": [4, 1],\n"
     << "  \"device_dtype\": \"f32\",\n";

  // Inputs: per block, A and B (both cliff-tiled across the block) and
  // optionally the consumer's host operand (D or gamma).
  os << "  \"inputs\": [";
  bool firstInput = true;
  auto emitInput = [&](StringRef name, int64_t shape0, int64_t shape1,
                        StringRef dev, int pe_x, int pe_y, StringRef tile) {
    os << (firstInput ? "\n    " : ",\n    ") << "{ \"name\": \"" << name
       << "\", \"shape\": [" << shape0;
    if (shape1 > 0)
      os << ", " << shape1;
    os << "], \"dtype\": \"f32\", \"device_name\": \"" << dev
       << "\", \"pe\": [" << pe_x << ", " << pe_y << "], \"tiling\": \""
       << tile << "\" }";
    firstInput = false;
  };
  for (int i = 0; i < K; ++i) {
    const Chain &ch = chains[i];
    emitInput(ch.gemmA, M, K_dim, "A", Cb[i], Rb[i], "cliff");
    emitInput(ch.gemmB, K_dim, N, "B", Cb[i], Rb[i], "cliff");
    if (ch.wantDists > 0) {
      bool isRms = ch.consumerKind == 6;
      const char *dev = isRms ? "gamma" : "D";
      const char *tile = isRms ? "row_major" : "snake";
      if (isRms)
        emitInput(ch.addD, N, 0, dev, consumerCol[i], consumerRow[i], tile);
      else
        emitInput(ch.addD, M, N, dev, consumerCol[i], consumerRow[i], tile);
    }
  }
  os << "\n  ],\n"
     << "  \"outputs\": [";
  for (int i = 0; i < K; ++i) {
    os << (i ? ",\n    " : "\n    ") << "{ \"name\": \"" << chains[i].outY
       << "\", \"shape\": [" << M << ", " << N
       << "], \"dtype\": \"f32\", \"device_name\": \"Y\", \"pe\": ["
       << consumerCol[i] << ", " << consumerRow[i]
       << "], \"tiling\": \"snake\" }";
  }
  os << "\n  ]\n}\n";

  {
    llvm::raw_string_ostream so(result.sourcemapJson);
    so << "{\n  \"entries\": [\n"
       << "    { \"file\": \"pe.csl\", \"line\": 1, "
       << "\"fabric_op\": \"fabric.kernel\", \"fabric_loc\": \""
       << jsonEscape(locStr(chains[0].gemmK))
       << "\", \"detail\": \"spatial_gemm_subrect_multi K=" << K
       << " PxP=" << P << " @ ";
    for (int i = 0; i < K; ++i)
      so << (i ? " / " : "") << "(" << Cb[i] << "," << Rb[i] << ")";
    so << "\" }\n  ]\n}\n";
  }
  return result;
}

/// Chained spatial gemms — the transformer FFN pattern (DESIGN.md §17.5
/// slice 2b.3 chained). Matches the 4-rect / 3-relayout IR shape produced
/// by --xern-to-fabric on a two-gemm chain:
///
///   [P,P] gemm₁(A1, B1)  -shard→unsharded->  [1,1] consumer₁(., D1)
///                                                     |
///                                               unsharded→shard[P,P]
///                                                     v
///   [P,P] gemm₂(., B2)   -shard→unsharded->  [1,1] consumer₂(., D2) → Y
///
/// Block 2's A operand is delivered on-fabric from consumer 1's output (no
/// host h2d of A2). Stamps the embedded layout_chained.csl template; the
/// CSL side does the pre-SUMMA scatter + runtime route reset itself (see
/// kernels/spatial_gemm_subrect/pe.csl finish_scatter + the slice 2b.3
/// commit). MVP: both consumers must be @add (the inter_out streaming path
/// is only wired in pe_consumer_add.csl today; threading it through the
/// other consumer kinds is task #26).
FailureOr<EmitResult> emitComposedSpatialChain(ProgramOp program) {
  SmallVector<RectOp> rects;
  program.getBody().walk([&](RectOp r) { rects.push_back(r); });
  SmallVector<RelayoutOp> relayouts;
  program.walk([&](RelayoutOp r) { relayouts.push_back(r); });
  // N chained blocks => 2N rects + (2N-1) relayouts. N >= 2.
  if (rects.size() < 4 || rects.size() % 2 != 0 ||
      relayouts.size() != rects.size() - 1) {
    program.emitOpError("composed spatial chain: expected 2N rects + 2N-1 "
                        "relayouts with N>=2 (got ")
        << rects.size() << " rects + " << relayouts.size() << " relayouts)";
    return failure();
  }
  int N = static_cast<int>(rects.size() / 2);

  auto is11 = [](RectOp r) {
    auto s = r.getShape();
    return s.size() == 2 && s[0] == 1 && s[1] == 1;
  };
  auto isPxP = [](RectOp r, int *P_out) {
    auto s = r.getShape();
    if (s.size() != 2 || s[0] < 2 || s[0] != s[1])
      return false;
    if (P_out)
      *P_out = static_cast<int>(s[0]);
    return true;
  };

  // Validate alternating [P,P] / [1,1] and extract the per-block pieces.
  struct Block {
    RectOp gemmRect;
    RectOp consRect;
    KernelOp gemmK;
    KernelOp consK;
    SmallVector<DistOp> gemmDists;
    SmallVector<DistOp> consDists;
    unsigned consKind = 0;
    std::string Aname;       // host A name (block 0 only — others get A
                             // from the inter route, name unused)
    std::string Bname;
    std::string Dname;       // empty if cons is @gelu
  };
  SmallVector<Block, 4> blocks(N);
  int P = 0;
  for (int i = 0; i < N; ++i) {
    int Pi = 0;
    if (!isPxP(rects[2 * i], &Pi) || !is11(rects[2 * i + 1])) {
      program.emitOpError("composed spatial chain: rect pair ")
          << i << " must be [P,P] gemm + [1,1] consumer";
      return failure();
    }
    if (P == 0)
      P = Pi;
    else if (Pi != P) {
      program.emitOpError("composed spatial chain: all gemm sub-blocks must "
                          "share the same P (got ")
          << Pi << " vs " << P << " at pair " << i << ")";
      return failure();
    }
    blocks[i].gemmRect = rects[2 * i];
    blocks[i].consRect = rects[2 * i + 1];
    blocks[i].gemmRect.walk([&](Operation *op) {
      if (auto k = dyn_cast<KernelOp>(op))
        blocks[i].gemmK = k;
      if (auto d = dyn_cast<DistOp>(op))
        blocks[i].gemmDists.push_back(d);
    });
    blocks[i].consRect.walk([&](Operation *op) {
      if (auto k = dyn_cast<KernelOp>(op))
        blocks[i].consK = k;
      if (auto d = dyn_cast<DistOp>(op))
        blocks[i].consDists.push_back(d);
    });
    if (!blocks[i].gemmK || !blocks[i].consK ||
        blocks[i].gemmK.getCallee() != "gemm") {
      program.emitOpError("composed spatial chain: pair ")
          << i << " malformed (need @gemm + consumer kernel)";
      return failure();
    }
  }
  // The terminal consumer carries the program output.
  CollectOp collectY;
  blocks[N - 1].consRect.walk([&](CollectOp c) { collectY = c; });
  if (!collectY) {
    program.emitOpError("composed spatial chain: terminal consumer must "
                        "fabric.collect the program output");
    return failure();
  }

  // Per-consumer kind dispatch (same six callees as emitComposedSpatial2Op).
  auto consumerKindOf = [](StringRef callee, unsigned ndists,
                           unsigned &outKind) -> bool {
    if (callee == "add" && ndists == 1) { outKind = 1; return true; }
    if (callee == "gelu" && ndists == 0) { outKind = 2; return true; }
    if (callee == "mul" && ndists == 1) { outKind = 3; return true; }
    if (callee == "sub" && ndists == 1) { outKind = 4; return true; }
    if (callee == "div" && ndists == 1) { outKind = 5; return true; }
    if (callee == "rmsnorm" && ndists == 1) { outKind = 6; return true; }
    return false;
  };
  for (int i = 0; i < N; ++i) {
    if (!consumerKindOf(blocks[i].consK.getCallee(),
                        blocks[i].consDists.size(), blocks[i].consKind)) {
      blocks[i].consK.emitOpError("composed spatial chain: consumer ")
          << i << " callee not supported (got " << blocks[i].consK.getCallee()
          << " with " << blocks[i].consDists.size() << " dist(s))";
      return failure();
    }
  }
  // MVP: all intermediate consumers (0..N-2) must share the same kind so a
  // single `consumer1_kind` layout slot represents them. Terminal consumer
  // is independent.
  for (int i = 1; i < N - 1; ++i) {
    if (blocks[i].consKind != blocks[0].consKind) {
      blocks[i].consK.emitOpError(
          "composed spatial chain MVP: intermediate consumers must all "
          "share the same kind (per-position distinct kinds queued as a "
          "follow-up)");
      return failure();
    }
  }

  // Dist counts: block 0 has 2 gemm dists (A0, B0); blocks 1..N-1 have 1
  // (B_k only — A_k arrives on the inter route).
  if (blocks[0].gemmDists.size() != 2) {
    blocks[0].gemmK.emitOpError("composed spatial chain: gemm₀ must have 2 "
                                "host dists (A, B)");
    return failure();
  }
  for (int i = 1; i < N; ++i) {
    if (blocks[i].gemmDists.size() != 1) {
      blocks[i].gemmK.emitOpError("composed spatial chain: gemm")
          << i << " must have exactly 1 host dist (B; A from inter route)";
      return failure();
    }
  }

  // Validate shapes — square chain (M=K=N across all blocks).
  auto dtOf = [](Value v) { return dyn_cast<DTensorType>(v.getType()); };
  DTensorType a0 = dtOf(blocks[0].gemmK.getInputs()[0]);
  if (!a0 || a0.getShape().size() != 2) {
    program.emitOpError("composed spatial chain: gemm₀ A must be 2-D");
    return failure();
  }
  int64_t M = a0.getShape()[0], K_dim = a0.getShape()[1];
  for (int i = 0; i < N; ++i) {
    DTensorType ai = dtOf(blocks[i].gemmK.getInputs()[0]);
    DTensorType bi = dtOf(blocks[i].gemmK.getInputs()[1]);
    DTensorType ci = dtOf(blocks[i].gemmK.getOutputs()[0]);
    for (DTensorType t : {ai, bi, ci}) {
      if (!t || !t.getElementType().isF32() || t.getShape().size() != 2 ||
          blockShardFactor(t) != P) {
        blocks[i].gemmK.emitOpError("composed spatial chain: gemm operands "
                                    "must be f32 2-D dtensors with "
                                    "shard[P,P] layout");
        return failure();
      }
    }
    if (ai.getShape()[0] != M || ai.getShape()[1] != K_dim ||
        bi.getShape()[0] != K_dim || bi.getShape()[1] != K_dim ||
        ci.getShape()[0] != M || ci.getShape()[1] != K_dim) {
      blocks[i].gemmK.emitOpError("composed spatial chain MVP: all blocks "
                                  "must be M=K=N=") << K_dim;
      return failure();
    }
  }
  if (M % P || K_dim % P) {
    program.emitOpError("composed spatial chain: M / K must divide P");
    return failure();
  }
  int64_t N_dim = K_dim;  // square chain
  int64_t Mt = M / P, Kt = K_dim / P, Nt = N_dim / P;

  // Name mapping per block.
  blocks[0].Aname = blocks[0].gemmDists[0].getName().str();
  blocks[0].Bname = blocks[0].gemmDists[1].getName().str();
  for (int i = 1; i < N; ++i)
    blocks[i].Bname = blocks[i].gemmDists[0].getName().str();
  for (int i = 0; i < N; ++i)
    blocks[i].Dname = blocks[i].consDists.empty()
                          ? std::string{}
                          : blocks[i].consDists[0].getName().str();
  std::string Yname = collectY.getName().str();

  // Placement: block i at (Cb1, Rb1 + i*(P+1)); cons[0] at (Cb1-1, Rb1)
  // (west); cons[i>=1] at (Cb1, Rb_i - 1) (north).
  int Cb1 = 1, Rb1 = 0;
  auto blockRow = [&](int i) { return Rb1 + i * (P + 1); };
  auto consCol = [&](int i) { return i == 0 ? Cb1 - 1 : Cb1; };
  auto consRow = [&](int i) { return i == 0 ? Rb1 : blockRow(i) - 1; };
  int W = Cb1 + P + 1;
  int Hgrid = Rb1 + N * (P + 1) + 1;  // N blocks + N-1 gaps + 1 margin

  EmitResult result;
  result.layoutCsl = kSpatialGemmSubrectLayoutChainedCsl;
  result.peCsl = kSpatialGemmSubrectPeCsl;
  result.extraFiles = {
      {"filler.csl", kSpatialGemmSubrectFillerCsl},
      {"pe_consumer.csl", kSpatialGemmSubrectConsumerCsl},
      {"pe_consumer_add.csl", kSpatialGemmSubrectConsumerAddCsl},
      {"pe_consumer_gelu.csl", kSpatialGemmSubrectConsumerGeluCsl},
      {"pe_consumer_mul.csl", kSpatialGemmSubrectConsumerMulCsl},
      {"pe_consumer_sub.csl", kSpatialGemmSubrectConsumerSubCsl},
      {"pe_consumer_div.csl", kSpatialGemmSubrectConsumerDivCsl},
      {"pe_consumer_rmsnorm.csl", kSpatialGemmSubrectConsumerRmsCsl},
      {"my_broadcast.csl", kSpatialGemmSubrectMyBroadcastCsl},
      {"collectives_2d_subrect/params.csl",
       kSpatialGemmSubrectC2dParamsCsl},
      {"collectives_2d_subrect/pe.csl", kSpatialGemmSubrectC2dPeCsl},
      {"collectives_2d_subrect/ctrl_wavelet.csl",
       kSpatialGemmSubrectC2dCtrlCsl},
  };
  auto emitDistInput = [&](llvm::raw_string_ostream &os, StringRef name,
                           unsigned kind, int peCol, int peRow) {
    bool isRms = kind == 6;
    const char *dev = isRms ? "gamma" : "D";
    const char *tile = isRms ? "row_major" : "snake";
    os << "    { \"name\": \"" << name << "\", \"shape\": [";
    if (isRms)
      os << N_dim;
    else
      os << M << ", " << N_dim;
    os << "], \"dtype\": \"f32\", \"device_name\": \"" << dev
       << "\", \"pe\": [" << peCol << ", " << peRow << "], \"tiling\": \""
       << tile << "\" }";
  };
  unsigned innerKind = blocks[0].consKind;
  unsigned termKind  = blocks[N - 1].consKind;
  {
    llvm::raw_string_ostream os(result.manifestJson);
    os << "{\n"
       << "  \"arch\": \"wse3\",\n"
       << "  \"kernel\": \"spatial_gemm_subrect_chained\",\n"
       << "  \"launch\": \"main\",\n"
       << "  \"P\": " << P << ",\n"
       << "  \"Mt\": " << Mt << ", \"Kt\": " << Kt << ", \"Nt\": " << Nt
       << ",\n"
       << "  \"num_chained_blocks\": " << N << ",\n"
       << "  \"block_origins\": [";
    for (int i = 0; i < N; ++i)
      os << (i ? ", " : "") << "[" << Cb1 << ", " << blockRow(i) << "]";
    os << "],\n"
       << "  \"consumers\": [";
    for (int i = 0; i < N; ++i)
      os << (i ? ", " : "") << "[" << consCol(i) << ", " << consRow(i) << "]";
    os << "],\n"
       // Back-compat aliases for the existing run_chained.py runner: it
       // reads block1_origin / block2_origin / consumer1 / consumer2 in
       // the N=2 case (these match block_origins[0..1] / consumers[0..1]).
       << "  \"block1_origin\": [" << Cb1 << ", " << blockRow(0) << "],\n"
       << "  \"block2_origin\": [" << Cb1 << ", " << blockRow(N >= 2 ? 1 : 0)
       << "],\n"
       << "  \"consumer1\": [" << consCol(0) << ", " << consRow(0) << "],\n"
       << "  \"consumer2\": [" << consCol(N >= 2 ? 1 : 0) << ", "
       << consRow(N >= 2 ? 1 : 0) << "],\n"
       << "  \"cslc_params\": \"W:" << W << ",H:" << Hgrid << ",Cb1:" << Cb1
       << ",Rb1:" << Rb1 << ",P:" << P << ",Mt:" << Mt << ",Kt:" << Kt
       << ",Nt:" << Nt << ",num_chained_blocks:" << N
       << ",consumer1_kind:" << innerKind
       << ",consumer2_kind:" << termKind << "\",\n"
       << "  \"fabric_dims\": [" << (W + 7) << ", " << (Hgrid + 2) << "],\n"
       << "  \"fabric_offsets\": [4, 1],\n"
       << "  \"device_dtype\": \"f32\",\n"
       << "  \"inputs\": [\n"
       << "    { \"name\": \"" << blocks[0].Aname << "\", \"shape\": [" << M
       << ", " << K_dim << "], \"dtype\": \"f32\", \"device_name\": \"A\", "
       << "\"pe\": [" << Cb1 << ", " << blockRow(0)
       << "], \"tiling\": \"cliff\" }";
    // B for every block; D for every consumer that has one.
    for (int i = 0; i < N; ++i) {
      os << ",\n"
         << "    { \"name\": \"" << blocks[i].Bname << "\", \"shape\": ["
         << K_dim << ", " << N_dim
         << "], \"dtype\": \"f32\", \"device_name\": \"B\", \"pe\": [" << Cb1
         << ", " << blockRow(i) << "], \"tiling\": \"cliff\" }";
      if (blocks[i].consKind != 2) {
        os << ",\n";
        emitDistInput(os, blocks[i].Dname, blocks[i].consKind, consCol(i),
                      consRow(i));
      }
    }
    os << "\n  ],\n"
       << "  \"outputs\": [\n"
       << "    { \"name\": \"" << Yname << "\", \"shape\": [" << M << ", "
       << N_dim << "], \"dtype\": \"f32\", \"device_name\": \"Y\", \"pe\": ["
       << consCol(N - 1) << ", " << consRow(N - 1)
       << "], \"tiling\": \"snake\" }\n"
       << "  ]\n}\n";
  }
  {
    llvm::raw_string_ostream os(result.sourcemapJson);
    os << "{\n  \"entries\": [\n"
       << "    { \"file\": \"pe.csl\", \"line\": 1, "
       << "\"fabric_op\": \"fabric.kernel\", \"fabric_loc\": \""
       << jsonEscape(locStr(blocks[0].gemmK)) << "\", \"detail\": \""
       << "spatial_gemm_subrect_chained N=" << N << " " << P << "x" << P;
    for (int i = 0; i < N; ++i)
      os << (i == 0 ? " @ " : " → ") << "block" << i << "(" << Cb1 << ","
         << blockRow(i) << ")→cons" << i << "(" << consCol(i) << ","
         << consRow(i) << ")";
    os << "\" }\n  ]\n}\n";
  }
  return result;
}

/// Slice 3 stays-distributed emitter — same input pattern as
/// emitComposedSpatial2Op (1 [P,P] gemm + 1 program-level relayout +
/// 1 [1,1] elementwise consumer), but emits pe_distributed.csl +
/// layout_distributed.csl instead. The post-op runs in place on each
/// PE's local C_tile slab and the output stays cliff-sharded across
/// the block — no gather, no route, no consumer cell. Square chain
/// only (M == K == N).
///
/// Numbers at M=K=N=64 P=4, gemm + add:
///   slice 2d (gather + route + add@cons):  359,873 cycles, 56 tiles
///   slice 3 (this path):                   130,013 cycles, 48 tiles
///   2.77x speedup, 8 fewer tiles.
///
/// Only @add (kind 1) and @mul (kind 3) are wired today; gelu/sub/div/
/// rmsnorm are queued as task #32.
FailureOr<EmitResult> emitComposedSpatialDistributed(ProgramOp program) {
  SmallVector<RectOp> rects;
  program.getBody().walk([&](RectOp r) { rects.push_back(r); });
  SmallVector<RelayoutOp> relayouts;
  program.walk([&](RelayoutOp r) { relayouts.push_back(r); });
  if (rects.size() != 2 || relayouts.size() != 1) {
    program.emitOpError("composed spatial distributed: expected 2 rects + "
                        "1 relayout (slice-2d-shaped IR)");
    return failure();
  }
  RectOp gemmRect = rects[0], opRect = rects[1];
  ArrayRef<int64_t> gShape = gemmRect.getShape();
  if (gShape.size() != 2 || gShape[0] != gShape[1] || gShape[0] < 2) {
    gemmRect.emitOpError("composed spatial distributed: first rect must be "
                         "PxP (P>1) spatial gemm");
    return failure();
  }
  int P = static_cast<int>(gShape[0]);
  ArrayRef<int64_t> aShape = opRect.getShape();
  if (aShape.size() != 2 || aShape[0] != 1 || aShape[1] != 1) {
    opRect.emitOpError("composed spatial distributed: second rect must be "
                       "[1,1]");
    return failure();
  }

  KernelOp gemmK, opK;
  SmallVector<DistOp> gemmDists, opDists;
  CollectOp collectY;
  gemmRect.walk([&](Operation *op) {
    if (auto k = dyn_cast<KernelOp>(op)) gemmK = k;
    if (auto d = dyn_cast<DistOp>(op)) gemmDists.push_back(d);
  });
  opRect.walk([&](Operation *op) {
    if (auto k = dyn_cast<KernelOp>(op)) opK = k;
    if (auto d = dyn_cast<DistOp>(op)) opDists.push_back(d);
    if (auto c = dyn_cast<CollectOp>(op)) collectY = c;
  });
  if (!gemmK || gemmK.getCallee() != "gemm" || gemmDists.size() != 2 ||
      !opK || !collectY) {
    gemmRect.emitOpError("composed spatial distributed: malformed pattern");
    return failure();
  }
  // All six slice-2d consumer kinds wired in pe_distributed.csl:
  // add (1), gelu (2), mul (3), sub (4), div (5), rmsnorm (6).
  // rmsnorm uses a P-step mpi_x.broadcast loop for the per-row sum_sq
  // reduction, plus a host-loaded length-N gamma sliced by column.
  StringRef opCallee = opK.getCallee();
  unsigned postOp;
  if (opCallee == "add" && opDists.size() == 1) postOp = 1;
  else if (opCallee == "gelu" && opDists.size() == 0) postOp = 2;
  else if (opCallee == "mul" && opDists.size() == 1) postOp = 3;
  else if (opCallee == "sub" && opDists.size() == 1) postOp = 4;
  else if (opCallee == "div" && opDists.size() == 1) postOp = 5;
  else if (opCallee == "rmsnorm" && opDists.size() == 1) postOp = 6;
  else if (opCallee == "softmax" && opDists.size() == 0) postOp = 7;
  else {
    opK.emitOpError("composed spatial distributed: unsupported consumer "
                    "(got ") << opCallee << " with " << opDists.size()
        << " dist(s))";
    return failure();
  }

  auto dtOf = [](Value v) { return dyn_cast<DTensorType>(v.getType()); };
  DTensorType a = dtOf(gemmK.getInputs()[0]),
              b = dtOf(gemmK.getInputs()[1]),
              c = dtOf(gemmK.getOutputs()[0]);
  for (DTensorType t : {a, b, c}) {
    bool dtOk = t && t.getShape().size() == 2 &&
                (t.getElementType().isF32() || t.getElementType().isBF16());
    if (!dtOk || blockShardFactor(t) != P) {
      gemmK.emitOpError("composed spatial distributed: gemm operands must "
                        "be f32 or bf16 2-D dtensors with shard[P,P] layout");
      return failure();
    }
  }
  // Sniff host dtype for storage-bf16 (DESIGN.md §5.4) — any bf16 in
  // the gemm/consumer operands flips the kernel into bf16_storage mode.
  std::string hostDt = "f32";
  auto sniffBf16 = [&](Type t) {
    if (hostDtypeOf(t) == "bf16") hostDt = "bf16";
  };
  for (DTensorType t : {a, b, c}) sniffBf16(t.getElementType());
  for (DistOp d : opDists) {
    if (auto dt = dyn_cast<DTensorType>(d.getResult().getType()))
      sniffBf16(dt.getElementType());
  }
  int64_t M = a.getShape()[0], K_dim = a.getShape()[1], N = b.getShape()[1];
  // Non-square allowed: M, K, N independently must be divisible by P
  // (cliff sharding requires per-PE Mt/Kt/Nt to be integers). The kernel
  // already uses Kt and Nt as separate params throughout the SUMMA /
  // compute / post-op paths — see pe_distributed.csl § compute(): the
  // inner b read `Bp[j*Kt + k]` doesn't assume Kt == Nt.
  if (M % P || K_dim % P || N % P) {
    gemmK.emitOpError("composed spatial distributed: M, K, N must all "
                      "divide P — got ")
        << M << "x" << K_dim << "x" << N << " / P=" << P;
    return failure();
  }
  int64_t Mt = M / P, Kt = K_dim / P, Nt = N / P;

  std::string gemmA = gemmDists[0].getName().str();
  std::string gemmB = gemmDists[1].getName().str();
  std::string opD = opDists.empty() ? std::string{} : opDists[0].getName().str();
  std::string outY = collectY.getName().str();

  int Cb = 1, Rb = 0;
  int W = Cb + P + 1;
  int Hgrid = std::max(Rb + P, 1);

  EmitResult result;
  result.layoutCsl = kSpatialGemmSubrectLayoutDistributedCsl;
  result.peCsl = kSpatialGemmSubrectPeDistributedCsl;
  result.extraFiles = {
      {"filler.csl", kSpatialGemmSubrectFillerCsl},
      {"my_broadcast.csl", kSpatialGemmSubrectMyBroadcastCsl},
      {"collectives_2d_subrect/params.csl",
       kSpatialGemmSubrectC2dParamsCsl},
      {"collectives_2d_subrect/pe.csl", kSpatialGemmSubrectC2dPeCsl},
      {"collectives_2d_subrect/ctrl_wavelet.csl",
       kSpatialGemmSubrectC2dCtrlCsl},
  };
  {
    llvm::raw_string_ostream os(result.manifestJson);
    os << "{\n"
       << "  \"arch\": \"wse3\",\n"
       << "  \"kernel\": \"spatial_distributed_" << opCallee.str() << "\",\n"
       << "  \"launch\": \"main\",\n"
       << "  \"P\": " << P << ",\n"
       << "  \"Mt\": " << Mt << ", \"Kt\": " << Kt << ", \"Nt\": " << Nt << ",\n"
       << "  \"origin\": [" << Cb << ", " << Rb << "],\n"
       << "  \"num_stages\": 1,\n"
       << "  \"post_ops\": [" << postOp << "],\n"
       << "  \"cslc_params\": \"W:" << W << ",H:" << Hgrid << ",Cb:" << Cb
       << ",Rb:" << Rb << ",P:" << P << ",Mt:" << Mt << ",Kt:" << Kt
       << ",Nt:" << Nt << ",post_op_0:" << postOp << ",num_stages:1";
    // softmax_scale_q10: encode the consumer's `scale` attr (xern.reduce
    // {kind=4, scale=...}) as round(scale*1024). Default 1024 = 1.0
    // (plain softmax).
    if (postOp == 7) {
      if (auto sc = opK->getAttrOfType<FloatAttr>("scale")) {
        double v = sc.getValueAsDouble();
        int q = static_cast<int>(std::lround(v * 1024.0));
        if (q != 1024) os << ",softmax_scale_q10:" << q;
      }
    }
    // Storage-bf16: when host dtype is bf16, opt the kernel into u32-
    // packed B + D (and B_buffer, A, C — see pe_distributed.csl).
    if (hostDt == "bf16") os << ",bf16_storage:1";
    os << "\",\n"
       << "  \"fabric_dims\": [" << (W + 7) << ", " << (Hgrid + 2) << "],\n"
       << "  \"fabric_offsets\": [4, 1],\n"
       << "  \"device_dtype\": \"f32\",\n"
       << "  \"host_dtype\": \"" << hostDt << "\",\n"
       << "  \"inputs\": [\n"
       << "    { \"name\": \"" << gemmA << "\", \"shape\": [" << M << ", "
       << K_dim << "], \"dtype\": \"" << hostDt << "\", \"device_name\": \"A\", "
       << "\"pe\": [" << Cb << ", " << Rb << "], \"tiling\": \"cliff\" },\n"
       << "    { \"name\": \"" << gemmB << "\", \"shape\": [" << K_dim << ", "
       << N << "], \"dtype\": \"" << hostDt << "\", \"device_name\": \"B\", "
       << "\"pe\": [" << Cb << ", " << Rb << "], \"tiling\": \"cliff\" }";
    if (postOp == 6) {
      // rmsnorm: host operand is a length-N gamma, sliced by column
      // (each PE owns Nt slots). The runtime cliff-distribute lays out
      // a 1xN matrix into a P-column grid; "tiling": "cliff_gamma"
      // tells the host runner to send a length-N vector instead of M*N.
      os << ",\n    { \"name\": \"" << opD << "\", \"shape\": [" << N
         << "], \"dtype\": \"" << hostDt << "\", \"device_name\": \"gamma\", \"pe\": ["
         << Cb << ", " << Rb << "], \"tiling\": \"cliff_gamma\" }";
    } else if (postOp != 2 && postOp != 7) {  // add/mul/sub/div: M*N host D operand (gelu/softmax have none)
      os << ",\n    { \"name\": \"" << opD << "\", \"shape\": [" << M << ", "
         << N << "], \"dtype\": \"" << hostDt << "\", \"device_name\": \"D\", \"pe\": ["
         << Cb << ", " << Rb << "], \"tiling\": \"cliff\" }";
    }
    os << "\n  ],\n"
       << "  \"outputs\": [\n"
       << "    { \"name\": \"" << outY << "\", \"shape\": [" << M << ", " << N
       << "], \"dtype\": \"" << hostDt << "\", \"device_name\": \"C\", \"pe\": [" << Cb
       << ", " << Rb << "], \"tiling\": \"cliff\" }\n"
       << "  ]\n}\n";
  }
  {
    llvm::raw_string_ostream os(result.sourcemapJson);
    os << "{\n  \"entries\": [\n"
       << "    { \"file\": \"pe.csl\", \"line\": 1, "
       << "\"fabric_op\": \"fabric.kernel\", \"fabric_loc\": \""
       << jsonEscape(locStr(gemmK)) << "\", \"detail\": \""
       << "spatial_distributed_" << opCallee.str() << " " << P << "x" << P
       << " @ (" << Cb << "," << Rb << ") (cliff in/out, no gather)\" }\n  ]\n}\n";
  }
  return result;
}

/// Slice-3 multi-stage emitter — chained 2N-rect / (2N-1)-relayout shape
/// where every stage's consumer is the same supported kind (add/gelu/
/// mul/sub/div). Runs N SUMMAs + per-PE post-ops on the same PxP block;
/// the intermediate stays cliff-sharded between stages. No gather, no
/// scatter, no inter-block route — that's the whole point: 2.16x faster
/// than slice 2b.3 chained at M=64 N=2 because every gather + route +
/// scatter boundary is eliminated.
///
/// MVP: all stages share one post-op kind (because pe_distributed.csl
/// has one post_op param). Mixed-kind chains (e.g., gemm→gelu→gemm→add)
/// fall back to slice 2b.3 chained via the dispatch.
FailureOr<EmitResult> emitComposedSpatialDistributedChain(ProgramOp program) {
  SmallVector<RectOp> rects;
  program.getBody().walk([&](RectOp r) { rects.push_back(r); });
  SmallVector<RelayoutOp> relayouts;
  program.walk([&](RelayoutOp r) { relayouts.push_back(r); });

  auto is11 = [](RectOp r) {
    auto s = r.getShape();
    return s.size() == 2 && s[0] == 1 && s[1] == 1;
  };
  auto isPxP = [](RectOp r, int *P_out) {
    auto s = r.getShape();
    if (s.size() != 2 || s[0] < 2 || s[0] != s[1])
      return false;
    if (P_out) *P_out = static_cast<int>(s[0]);
    return true;
  };

  // Optional pre-norm prefix: a leading [1,1] @rmsnorm with one host
  // dist (gamma) acting on the input. The IR shape becomes 2N+1 rects
  // + 2N relayouts. We strip the prefix here and feed the remaining
  // 2N rects through the regular chain logic, plumbing pre_op_kind=6
  // and pre_gamma into the kernel.
  unsigned preOpKind = 0;
  std::string preGammaName;
  std::string prefixAName;  // input X to the leading rmsnorm — the
                            // "A" tensor the device loads for stage 0.
  bool hasPrefix = false;
  // The prefix is recognised by shape + kernel + dist count alone —
  // no relayout-count or parity constraint, so mid-chain unary stages
  // inside the chain (which skip a relayout between two [1,1] rects)
  // don't disqualify it.
  if (rects.size() >= 4 && is11(rects[0])) {
    KernelOp k0;
    SmallVector<DistOp> dists0;
    rects[0].walk([&](Operation *op) {
      if (auto kk = dyn_cast<KernelOp>(op)) k0 = kk;
      if (auto dd = dyn_cast<DistOp>(op)) dists0.push_back(dd);
    });
    // The front door emits xern.rmsnorm(X, gamma) as a [1,1] rect with
    // both X and gamma as host dists; X is dist[0], gamma is dist[1].
    if (k0 && k0.getCallee() == "rmsnorm" && dists0.size() == 2) {
      preOpKind = 6;
      prefixAName  = dists0[0].getName().str();
      preGammaName = dists0[1].getName().str();
      hasPrefix = true;
      // Drop the prefix rect. Relayouts aren't consulted past this
      // point — the walker classifies stages from rects alone and
      // handles the fact that adjacent [1,1] rects share a layout
      // (so the front door emits no relayout between them).
      rects.erase(rects.begin());
    }
  }

  // Each stage is either:
  //   - gemm: 2 rects ([P,P] gemm + [1,1] consumer), kind = 0
  //   - unary: 1 rect ([1,1] op acting in place on prior C_tile), kind = 1
  // The walk classifies by rect shape: a [P,P] starts a gemm-stage,
  // a stray [1,1] (not immediately following a [P,P]) is a mid-chain
  // unary.
  struct Stage {
    bool isUnary;          // 1 = unary mid-chain stage; 0 = gemm + post_op
    RectOp gemmRect, consRect;
    KernelOp gemmK, consK; // gemmK is null for unary stages
    SmallVector<DistOp> gemmDists, consDists;
    StringRef consCallee;
  };
  SmallVector<Stage, 8> stages;
  int P = 0;
  size_t i = 0;
  while (i < rects.size()) {
    Stage s;
    s.isUnary = false;
    int Pi = 0;
    if (isPxP(rects[i], &Pi)) {
      bool hasConsRect = (i + 1 < rects.size()) && is11(rects[i + 1]);
      if (!hasConsRect && i + 1 < rects.size()) {
        rects[i].emitOpError("composed spatial distributed-chain: [P,P] gemm "
                             "must be followed by a [1,1] consumer rect "
                             "(or be the final rect with an in-rect "
                             "fabric.collect)");
        return failure();
      }
      if (P == 0) P = Pi;
      else if (Pi != P) {
        rects[i].emitOpError("composed spatial distributed-chain: all gemm "
                             "sub-blocks must share P (got ")
            << Pi << " vs " << P << ")";
        return failure();
      }
      s.gemmRect = rects[i];
      s.gemmRect.walk([&](Operation *op) {
        if (auto k = dyn_cast<KernelOp>(op)) s.gemmK = k;
        if (auto d = dyn_cast<DistOp>(op)) s.gemmDists.push_back(d);
      });
      if (!s.gemmK || s.gemmK.getCallee() != "gemm") {
        rects[i].emitOpError("composed spatial distributed-chain: stage "
                             "malformed (need @gemm kernel in [P,P] rect)");
        return failure();
      }
      if (hasConsRect) {
        s.consRect = rects[i + 1];
        s.consRect.walk([&](Operation *op) {
          if (auto k = dyn_cast<KernelOp>(op)) s.consK = k;
          if (auto d = dyn_cast<DistOp>(op)) s.consDists.push_back(d);
        });
        if (!s.consK) {
          rects[i].emitOpError("composed spatial distributed-chain: stage "
                               "malformed (need consumer kernel in [1,1] rect)");
          return failure();
        }
        s.consCallee = s.consK.getCallee();
        i += 2;
      } else {
        // Trailing gemm-only stage — the gemm rect must carry the
        // program collect itself. post_op kind defaults to 0
        // (passthrough); apply_post_op is a no-op for kind 0.
        bool gemmHasCollect = false;
        s.gemmRect.walk([&](CollectOp) { gemmHasCollect = true; });
        if (!gemmHasCollect) {
          rects[i].emitOpError("composed spatial distributed-chain: trailing "
                               "[P,P] gemm without consumer must carry the "
                               "program's fabric.collect");
          return failure();
        }
        s.consCallee = "passthrough";
        i += 1;
      }
    } else if (is11(rects[i])) {
      // Mid-chain unary stage: [1,1] op in place on the prior C_tile.
      s.isUnary  = true;
      s.consRect = rects[i];
      s.consRect.walk([&](Operation *op) {
        if (auto k = dyn_cast<KernelOp>(op)) s.consK = k;
        if (auto d = dyn_cast<DistOp>(op)) s.consDists.push_back(d);
      });
      if (!s.consK) {
        rects[i].emitOpError("composed spatial distributed-chain: unary "
                             "mid-chain stage missing kernel op");
        return failure();
      }
      s.consCallee = s.consK.getCallee();
      i += 1;
    } else {
      rects[i].emitOpError("composed spatial distributed-chain: rect must "
                           "be [P,P] gemm or [1,1] consumer/unary");
      return failure();
    }
    stages.push_back(std::move(s));
  }
  int N = static_cast<int>(stages.size());
  if (N < 2 || P == 0) {
    program.emitOpError("composed spatial distributed-chain: need at least "
                        "two stages and one [P,P] gemm");
    return failure();
  }

  // Per-stage post-op kind. Supports the full 6-kind set (rmsnorm
  // included) and mixed-kind chains. The chain length is capped at 8
  // today by the post_op_<i> params (24 scalar slots) in
  // pe_distributed.csl + layout; bump those + the N <= cap check below
  // to grow further. 24 covers up to ~4 transformer layers (each layer
  // is ~5-6 chain stages — see examples/p2_three_layer_block).
  static constexpr int kMaxChainStages = 24;
  auto postOpKindOf = [](StringRef c, unsigned ndists, unsigned &outKind) {
    if (c == "add" && ndists == 1) { outKind = 1; return true; }
    if (c == "gelu" && ndists == 0) { outKind = 2; return true; }
    if (c == "mul" && ndists == 1) { outKind = 3; return true; }
    if (c == "sub" && ndists == 1) { outKind = 4; return true; }
    if (c == "div" && ndists == 1) { outKind = 5; return true; }
    if (c == "rmsnorm" && ndists == 1) { outKind = 6; return true; }
    if (c == "softmax" && ndists == 0) { outKind = 7; return true; }
    return false;
  };
  if (N > kMaxChainStages) {
    program.emitOpError("composed spatial distributed-chain: chain length ")
        << N << " exceeds the " << kMaxChainStages
        << "-stage cap (extend post_op_<i> params in pe_distributed.csl + "
        << "layout to grow it)";
    return failure();
  }
  SmallVector<unsigned, 4> postOps(N);
  for (int i = 0; i < N; ++i) {
    if (!stages[i].consK) {
      // Trailing gemm-only stage — no consumer kernel; post_op = 0
      // (passthrough). The kernel's apply_post_op is a no-op for kind 0.
      postOps[i] = 0;
      continue;
    }
    if (!postOpKindOf(stages[i].consCallee, stages[i].consDists.size(),
                      postOps[i])) {
      stages[i].consK.emitOpError("composed spatial distributed-chain: "
                                  "consumer kind not wired (got ")
          << stages[i].consCallee
          << ") — falls back to slice 2b.3 chained";
      return failure();
    }
  }
  bool anyRms = false;
  for (unsigned k : postOps) if (k == 6) anyRms = true;

  // Validate dist counts. Gemm stages have 2 (A,B) at stage 0 unless a
  // pre-norm prefix consumed A, and 1 (B only) at later stages. Unary
  // stages have 0 or 1 dists depending on the op kind (rmsnorm has
  // gamma, gelu/softmax have none, add/mul/sub/div have D).
  // Stage 0 must be a gemm — unary mid-chain implies a prior C_tile;
  // a leading unary is handled by the pre-norm prefix instead.
  if (stages[0].isUnary) {
    stages[0].consK.emitOpError("composed spatial distributed-chain: stage 0 "
                                "must be a gemm (leading unary belongs in "
                                "the pre-norm prefix)");
    return failure();
  }
  unsigned stage0Dists = hasPrefix ? 1u : 2u;
  if (stages[0].gemmDists.size() != stage0Dists) {
    stages[0].gemmK.emitOpError("composed spatial distributed-chain: "
                                "gemm0 must have ") << stage0Dists
        << " host dist(s)" << (hasPrefix ? " (B only; A from pre-norm)"
                                         : " (A, B)");
    return failure();
  }
  for (int i = 1; i < N; ++i) {
    if (stages[i].isUnary) continue;
    if (stages[i].gemmDists.size() != 1) {
      stages[i].gemmK.emitOpError("composed spatial distributed-chain: "
                                  "gemm") << i
          << " must have exactly 1 host dist (B; A is the prior stage's C)";
      return failure();
    }
  }

  auto dtOf = [](Value v) { return dyn_cast<DTensorType>(v.getType()); };
  DTensorType a0 = dtOf(stages[0].gemmK.getInputs()[0]);
  if (!a0 || a0.getShape().size() != 2) {
    program.emitOpError("composed spatial distributed-chain: stage 0 A must "
                        "be 2-D");
    return failure();
  }
  // M is constant across the chain (the row dim never changes between
  // stages). K_<i> and N_<i> can vary; the chain rule K_<i> == N_<i-1>
  // is enforced below.
  int64_t M = a0.getShape()[0];
  // Per-stage K and N (in elements, not per-PE Kt/Nt). Unary stages
  // inherit the prior stage's shape (no SUMMA — just runs on C_tile).
  SmallVector<int64_t, 16> stageK(N, 0), stageN(N, 0);
  for (int i = 0; i < N; ++i) {
    if (stages[i].isUnary) {
      // Unary: shape comes from the previous stage's output.
      int64_t prevN = (i == 0) ? a0.getShape()[1] : stageN[i - 1];
      stageK[i] = prevN;
      stageN[i] = prevN;
      continue;
    }
    DTensorType ai = dtOf(stages[i].gemmK.getInputs()[0]);
    DTensorType bi = dtOf(stages[i].gemmK.getInputs()[1]);
    DTensorType ci = dtOf(stages[i].gemmK.getOutputs()[0]);
    for (DTensorType t : {ai, bi, ci}) {
      // f32 or bf16 — bf16 widens to f32 on the device per §5.4.
      bool dtOk = t && t.getShape().size() == 2 &&
                  (t.getElementType().isF32() || t.getElementType().isBF16());
      if (!dtOk || blockShardFactor(t) != P) {
        stages[i].gemmK.emitOpError("composed spatial distributed-chain: "
                                    "gemm operands must be f32 or bf16 2-D "
                                    "shard[P,P]");
        return failure();
      }
    }
    if (ai.getShape()[0] != M || ci.getShape()[0] != M) {
      stages[i].gemmK.emitOpError("composed spatial distributed-chain: "
                                  "M dim must equal ") << M
                                  << " at every stage (got "
                                  << ai.getShape()[0] << ")";
      return failure();
    }
    int64_t K_i = ai.getShape()[1];
    int64_t N_i = ci.getShape()[1];
    if (bi.getShape()[0] != K_i || bi.getShape()[1] != N_i) {
      stages[i].gemmK.emitOpError("composed spatial distributed-chain: "
                                  "B shape must match (K_i, N_i)");
      return failure();
    }
    // Chain rule: stage i's K equals prior stage's N (output of stage
    // i-1 feeds stage i's A). For i == 0, K_0 = A0's K dim.
    int64_t expectedK = (i == 0) ? a0.getShape()[1] : stageN[i - 1];
    if (K_i != expectedK) {
      stages[i].gemmK.emitOpError("composed spatial distributed-chain: "
                                  "stage chain rule broken — K_") << i
          << " (=" << K_i << ") must equal N_" << (i - 1) << " (="
          << expectedK << ")";
      return failure();
    }
    stageK[i] = K_i;
    stageN[i] = N_i;
  }
  if (M % P) {
    program.emitOpError("composed spatial distributed-chain: M must "
                        "divide P");
    return failure();
  }
  for (int i = 0; i < N; ++i) {
    if (stageK[i] % P || stageN[i] % P) {
      stages[i].gemmK.emitOpError("composed spatial distributed-chain: "
                                  "K and N at stage ") << i
          << " must divide P (got K=" << stageK[i] << ", N=" << stageN[i]
          << ")";
      return failure();
    }
  }
  // Per-stage per-PE tile dims.
  SmallVector<int64_t, 16> stageKt(N, 0), stageNt(N, 0);
  int64_t Kt_max = 0, Nt_max = 0, B_CURR_LEN = 0;
  int64_t B_ALL_LEN = 0, D_ALL_LEN = 0;
  for (int i = 0; i < N; ++i) {
    stageKt[i] = stageK[i] / P;
    stageNt[i] = stageN[i] / P;
    if (stageKt[i] > Kt_max) Kt_max = stageKt[i];
    if (stageNt[i] > Nt_max) Nt_max = stageNt[i];
    int64_t prod = stageKt[i] * stageNt[i];
    if (prod > B_CURR_LEN) B_CURR_LEN = prod;
    // The kernel's B_off / D_off advance every stage by cur_B_LEN_packed
    // (= Kt_<i> * Nt_<i>) / cur_D_LEN_packed (= Mt * Nt_<i>), so the
    // host must pack a same-sized slab at every stage even when the
    // stage doesn't actually use B (unary) or D (gelu/rmsnorm/softmax).
    // The unused slabs are zero-filled by the runner — the kernel just
    // doesn't read them. This matches the pre-extension single-Kt/Nt
    // layout (slab_size = num_stages * Kt * Nt) bit-identical for
    // square chains.
    B_ALL_LEN += stageKt[i] * stageNt[i];
    D_ALL_LEN += static_cast<int64_t>(M / P) * stageNt[i];
  }
  // For the manifest's legacy Kt/Nt fields (which the host runner used
  // to size square chains), use stage 0's values — that's what
  // pre-existing single-(Kt,Nt) examples assume. Per-stage shapes go
  // in the new stage_Kts / stage_Nts arrays.
  int64_t Mt = M / P;
  int64_t Kt = stageKt[0], Nt = stageNt[0];
  // Square-chain detection: if every per-stage (Kt_i, Nt_i) equals
  // (Kt, Nt), we can suppress the per-stage emission to keep the
  // existing bit-identical regression intact.
  bool squareChain = true;
  for (int i = 0; i < N; ++i) {
    if (stageKt[i] != Kt || stageNt[i] != Nt) { squareChain = false; break; }
  }

  CollectOp collectY;
  // Terminal collect lives in the consRect for normal stages or in the
  // gemmRect for a trailing gemm-only stage (no consumer rect).
  if (stages[N - 1].consK) {
    stages[N - 1].consRect.walk([&](CollectOp c) { collectY = c; });
  } else {
    stages[N - 1].gemmRect.walk([&](CollectOp c) { collectY = c; });
  }
  if (!collectY) {
    program.emitOpError("composed spatial distributed-chain: terminal "
                        "stage must fabric.collect the output");
    return failure();
  }
  // With a pre-norm prefix, the A name (the device load) is the X
  // tensor that fed the rmsnorm, and stage 0's only dist is B.
  // Without prefix, stage 0's dists are (A, B) in that order.
  std::string A0name = hasPrefix ? prefixAName
                                 : stages[0].gemmDists[0].getName().str();
  // Per-stage B (gemm operand) and D (consumer operand) names. Unary
  // stages have no B; their B slot in B_all is zero-filled by the host.
  SmallVector<std::string, 8> Bnames(N), Dnames(N);
  Bnames[0] = hasPrefix ? stages[0].gemmDists[0].getName().str()
                        : stages[0].gemmDists[1].getName().str();
  for (int i = 1; i < N; ++i)
    Bnames[i] = stages[i].isUnary
                    ? std::string{}
                    : stages[i].gemmDists[0].getName().str();
  for (int i = 0; i < N; ++i)
    Dnames[i] = stages[i].consDists.empty()
                    ? std::string{}
                    : stages[i].consDists[0].getName().str();
  // Build a chain-name suffix entry for a trailing gemm-only stage —
  // emitted as "..._passthrough" so the manifest's kernel name and
  // the sourcemap label stay descriptive ("gelu_passthrough" =
  // gemm+gelu -> gemm only).
  std::string Yname = collectY.getName().str();

  int Cb = 1, Rb = 0;
  int W = Cb + P + 1;
  int Hgrid = std::max(Rb + P, 1);

  EmitResult result;
  result.layoutCsl = kSpatialGemmSubrectLayoutDistributedCsl;
  result.peCsl = kSpatialGemmSubrectPeDistributedCsl;
  result.extraFiles = {
      {"filler.csl", kSpatialGemmSubrectFillerCsl},
      {"my_broadcast.csl", kSpatialGemmSubrectMyBroadcastCsl},
      {"collectives_2d_subrect/params.csl",
       kSpatialGemmSubrectC2dParamsCsl},
      {"collectives_2d_subrect/pe.csl", kSpatialGemmSubrectC2dPeCsl},
      {"collectives_2d_subrect/ctrl_wavelet.csl",
       kSpatialGemmSubrectC2dCtrlCsl},
  };
  // Build the chain-name suffix from each stage's kind. Unary stages
  // are flagged with a "u" prefix (e.g. "softmax_add_urmsnorm_gelu_add"
  // is gemm+softmax → gemm+add → unary rmsnorm → gemm+gelu → gemm+add).
  std::string chainName;
  for (int i = 0; i < N; ++i) {
    if (i) chainName += "_";
    if (stages[i].isUnary) chainName += "u";
    chainName += stages[i].consCallee.str();
  }
  // Detect bf16 anywhere in the chain (gemm operands, consumer dists,
  // collect output). bf16 is a host-boundary precision policy per
  // DESIGN.md §5.4 — inputs are rounded to bf16, outputs narrowed
  // back, device computes in f32 throughout. We just thread the host
  // dtype through the manifest so the runner uses the bf16 band.
  std::string hostDt = "f32";
  auto sniffBf16 = [&](Type t) {
    if (hostDtypeOf(t) == "bf16") hostDt = "bf16";
  };
  for (auto &s : stages) {
    if (s.gemmK)
      for (Value v : s.gemmK.getInputs())
        if (auto dt = dyn_cast<DTensorType>(v.getType()))
          sniffBf16(dt.getElementType());
    if (s.consK)
      for (Value v : s.consK.getInputs())
        if (auto dt = dyn_cast<DTensorType>(v.getType()))
          sniffBf16(dt.getElementType());
  }
  // Compute the softmax pre-scale once so it can both go in the
  // manifest (for the host's numpy reference) and the cslc params.
  int softmaxScaleQ10Pre = 1024;
  double softmaxScalePre = 1.0;
  for (auto &s : stages) {
    if (s.consCallee != "softmax") continue;
    if (auto sc = s.consK->getAttrOfType<FloatAttr>("scale")) {
      double v = sc.getValueAsDouble();
      int q = static_cast<int>(std::lround(v * 1024.0));
      if (q != 1024) {
        softmaxScaleQ10Pre = q;
        softmaxScalePre = v;
        break;
      }
    }
  }
  {
    llvm::raw_string_ostream os(result.manifestJson);
    // Kernel name carries the pre-op prefix when present so the host
    // runner can dispatch on it. E.g. "spatial_distributed_chain_
    // prermsnorm_gelu_add" for pre-norm-FFN.
    std::string chainKernel = "spatial_distributed_chain_";
    if (preOpKind == 6) chainKernel += "prermsnorm_";
    chainKernel += chainName;
    os << "{\n"
       << "  \"arch\": \"wse3\",\n"
       << "  \"kernel\": \"" << chainKernel << "\",\n"
       << "  \"launch\": \"main\",\n"
       << "  \"P\": " << P << ",\n"
       << "  \"Mt\": " << Mt << ", \"Kt\": " << Kt << ", \"Nt\": " << Nt << ",\n"
       << "  \"origin\": [" << Cb << ", " << Rb << "],\n"
       << "  \"num_stages\": " << N << ",\n"
       << "  \"pre_op\": " << preOpKind << ",\n"
       << "  \"softmax_scale\": " << softmaxScalePre << ",\n"
       << "  \"post_ops\": [";
    for (int i = 0; i < N; ++i)
      os << (i ? ", " : "") << postOps[i];
    os << "],\n"
       << "  \"stage_kinds\": [";
    for (int i = 0; i < N; ++i)
      os << (i ? ", " : "") << (stages[i].isUnary ? 1 : 0);
    os << "],\n"
       << "  \"stage_Kts\": [";
    for (int i = 0; i < N; ++i) os << (i ? ", " : "") << stageKt[i];
    os << "],\n"
       << "  \"stage_Nts\": [";
    for (int i = 0; i < N; ++i) os << (i ? ", " : "") << stageNt[i];
    os << "],\n"
       << "  \"cslc_params\": \"W:" << W << ",H:" << Hgrid << ",Cb:" << Cb
       << ",Rb:" << Rb << ",P:" << P << ",Mt:" << Mt << ",Kt:" << Kt
       << ",Nt:" << Nt;
    for (int i = 0; i < kMaxChainStages; ++i)
      os << ",post_op_" << i << ":" << (i < N ? postOps[i] : 1u);
    // Per-stage kind selector for the kernel (default 0 = gemm).
    bool anyUnary = false;
    for (auto &s : stages) if (s.isUnary) { anyUnary = true; break; }
    if (anyUnary) {
      for (int i = 0; i < kMaxChainStages; ++i)
        os << ",stage_kind_" << i << ":"
           << (i < N && stages[i].isUnary ? 1 : 0);
    }
    // Non-square chain: emit per-stage Kt_<i> / Nt_<i> plus Kt_max,
    // Nt_max, B_ALL_LEN, D_ALL_LEN for buffer sizing. Square chains
    // skip these (defaults make them Kt / Nt / num_stages*Kt*Nt /
    // num_stages*Mt*Nt — bit-identical to pre-extension behavior).
    if (!squareChain) {
      for (int i = 0; i < N; ++i) {
        os << ",Kt_" << i << ":" << stageKt[i]
           << ",Nt_" << i << ":" << stageNt[i];
      }
      os << ",Kt_max:" << Kt_max << ",Nt_max:" << Nt_max
         << ",B_CURR_LEN:" << B_CURR_LEN
         << ",B_ALL_LEN:" << B_ALL_LEN << ",D_ALL_LEN:" << D_ALL_LEN;
    }
    // softmax_scale_q10: round-trip the precomputed scale into the
    // cslc params (the kernel multiplies the exp arg by this q10).
    if (softmaxScaleQ10Pre != 1024)
      os << ",softmax_scale_q10:" << softmaxScaleQ10Pre;
    if (preOpKind != 0) os << ",pre_op_kind:" << preOpKind;
    // Storage-bf16: when the chain's host dtype is bf16, opt the
    // kernel into u32-packed B_all + D_all (halved SRAM and h2d
    // bandwidth — see DESIGN.md §5.4 and kernels/probe_bf16).
    if (hostDt == "bf16") os << ",bf16_storage:1";
    os << ",num_stages:" << N << "\",\n"
       << "  \"fabric_dims\": [" << (W + 7) << ", " << (Hgrid + 2) << "],\n"
       << "  \"fabric_offsets\": [4, 1],\n"
       // device_dtype is always f32 — bf16 is a host-boundary policy
       // (DESIGN.md §5.4); the device widens bf16 to f32 losslessly.
       << "  \"device_dtype\": \"f32\",\n"
       << "  \"host_dtype\": \"" << hostDt << "\",\n"
       << "  \"inputs\": [\n"
       << "    { \"name\": \"" << A0name << "\", \"shape\": [" << M << ", "
       << stageK[0]
       << "], \"dtype\": \"" << hostDt << "\", \"device_name\": \"A\", \"pe\": [" << Cb
       << ", " << Rb << "], \"tiling\": \"cliff\" },\n"
       // B_all shape is per-stage — we emit a flat element count for
       // backward compat plus stage_slab_sizes for the host runner to
       // walk per-stage offsets. Slab counts are in elements (not
       // packed; the runner halves for bf16 host_dtype).
       << "    { \"name\": \"B_all\", \"shape\": [" << B_ALL_LEN
       << "], \"dtype\": \"" << hostDt << "\", \"device_name\": \"B\", \"pe\": ["
       << Cb << ", " << Rb << "], \"tiling\": \"cliff_stacked\", "
       << "\"slab_size\": " << B_ALL_LEN << ", \"stage_count\": " << N
       << ", \"stage_slab_sizes\": [";
    // Slab sizes always include the stage's full Kt_<i> * Nt_<i> —
    // the host fills unary slabs with zeros so the device's per-stage
    // B_off advance lands on the same offsets the prior single-Kt/Nt
    // path used. The kernel never reads unary slabs.
    for (int i = 0; i < N; ++i)
      os << (i ? ", " : "") << (stageKt[i] * stageNt[i]);
    os << "], \"stage_Kts\": [";
    for (int i = 0; i < N; ++i) os << (i ? ", " : "") << stageKt[i];
    os << "], \"stage_Nts\": [";
    for (int i = 0; i < N; ++i) os << (i ? ", " : "") << stageNt[i];
    os << "], \"stage_names\": [";
    for (int i = 0; i < N; ++i) os << (i ? ", " : "") << "\"" << Bnames[i] << "\"";
    os << "] }";
    // D_all: emit if ANY stage takes a D operand (add/mul/sub/div).
    // Stages that don't take D (gelu, rmsnorm) get a zero-filled slot
    // — the device-side apply_post_op ignores it for those kinds.
    bool anyD = false;
    for (unsigned k : postOps)
      if (k == 1 || k == 3 || k == 4 || k == 5) { anyD = true; break; }
    if (anyD) {
      // D slab is Mt * Nt_<i> per stage that takes a D operand;
      // stages without D contribute zero.
      os << ",\n    { \"name\": \"D_all\", \"shape\": [" << D_ALL_LEN
         << "], \"dtype\": \"" << hostDt << "\", \"device_name\": \"D\", "
         << "\"pe\": [" << Cb << ", " << Rb << "], \"tiling\": "
         << "\"cliff_stacked\", \"slab_size\": " << D_ALL_LEN
         << ", \"stage_count\": " << N << ", \"stage_slab_sizes\": [";
      // D_all always includes Mt * Nt_<i> per stage — zero-filled by
      // the runner for stages without a host D (gelu / softmax /
      // rmsnorm / unary). The device's D_off advance is uniform per
      // stage so the offsets land correctly.
      for (int i = 0; i < N; ++i)
        os << (i ? ", " : "") << (Mt * stageNt[i]);
      os << "], \"stage_Nts\": [";
      for (int i = 0; i < N; ++i) os << (i ? ", " : "") << stageNt[i];
      os << "], \"stage_names\": [";
      for (int i = 0; i < N; ++i)
        os << (i ? ", " : "") << "\"" << Dnames[i] << "\"";
      os << "] }";
    }
    if (anyRms) {
      // gamma_all: one length-N gamma slab per stage (each PE owns Nt
      // slots per stage). Replicated across rows by the host runner so
      // every PE in column px gets gamma[px*Nt:(px+1)*Nt] for stages
      // whose post_op is rmsnorm. Non-rmsnorm stages get zero-filled.
      os << ",\n    { \"name\": \"gamma_all\", \"shape\": [" << N << ", "
         << M << "], \"dtype\": \"" << hostDt << "\", \"device_name\": \"gamma\", "
         << "\"pe\": [" << Cb << ", " << Rb << "], \"tiling\": "
         << "\"cliff_gamma_stacked\", \"slab_size\": " << (N * Nt)
         << ", \"stage_count\": " << N << " }";
    }
    if (preOpKind == 6) {
      // Pre-norm gamma — single length-K_0 vector sliced by column
      // across the block (cliff_gamma tiling) and h2d'd into the
      // pre_gamma device symbol. Used only when the chain has a
      // leading rmsnorm.
      os << ",\n    { \"name\": \"" << preGammaName << "\", \"shape\": ["
         << stageK[0] << "], \"dtype\": \"" << hostDt
         << "\", \"device_name\": \"pre_gamma\", "
         << "\"pe\": [" << Cb << ", " << Rb << "], \"tiling\": "
         << "\"cliff_gamma\" }";
    }
    os << "\n  ],\n"
       << "  \"outputs\": [\n"
       << "    { \"name\": \"" << Yname << "\", \"shape\": [" << M << ", "
       << stageN[N - 1]
       << "], \"dtype\": \"" << hostDt << "\", \"device_name\": \"C\", \"pe\": [" << Cb
       << ", " << Rb << "], \"tiling\": \"cliff\" }\n"
       << "  ]\n}\n";
  }
  {
    llvm::raw_string_ostream os(result.sourcemapJson);
    os << "{\n  \"entries\": [\n"
       << "    { \"file\": \"pe.csl\", \"line\": 1, "
       << "\"fabric_op\": \"fabric.kernel\", \"fabric_loc\": \""
       << jsonEscape(locStr(stages[0].gemmK)) << "\", \"detail\": \""
       << "spatial_distributed_chain_" << chainName
       << " N=" << N << " " << P << "x" << P
       << " @ (" << Cb << "," << Rb
       << ") (cliff in/out, stays distributed across all stages)\" }\n  ]\n}\n";
  }
  return result;
}

/// Slice-3 shared-input multi-gemm — matches the IR shape produced by
/// a Xern program of the form `Y = (A @ B_0) + (A @ B_1) + ... + (A @ B_{N-1})`
/// where N gemms share a single host input A. After --xern-to-fabric
/// with --gemm-grid=P, that becomes (N+1) rects + N relayouts:
///   rects[0..N-1] : [P,P] gemms each with dists ["g0", "g_k"]
///                   (g0 is the shared A; g_k is gemm k's weights).
///   rects[N]      : [1,1] @add of all N routed gemm outputs (no host dist).
///
/// Slice-3 lowers this to ONE PxP block running N stages of SUMMA where
/// A_tile stays loaded across stages (chain_mode=1) so SUMMA's fmacs
/// naturally accumulates into C_tile = Σ_k A @ B_k. The final IR @add
/// is absorbed — no separate consumer cell.
///
/// Wins vs slice-2b.3-parallel (which places K independent PxP blocks +
/// K consumers): one block instead of K (P*P*K → P*P tiles), and A is
/// host-loaded once instead of K times. At P=4 K=2, that's 32 → 16
/// tiles and 2 → 1 cliff h2ds of A.
FailureOr<EmitResult> emitComposedSpatialDistributedSharedInput(ProgramOp program) {
  SmallVector<RectOp> rects;
  program.getBody().walk([&](RectOp r) { rects.push_back(r); });
  SmallVector<RelayoutOp> relayouts;
  program.walk([&](RelayoutOp r) { relayouts.push_back(r); });
  // (N+1) rects + N relayouts; N gemms + 1 add.
  if (rects.size() < 3 || relayouts.size() + 1 != rects.size()) {
    program.emitOpError("composed spatial shared-input: expected N+1 rects "
                        "+ N relayouts (N>=2 shared-input gemms + 1 add)");
    return failure();
  }
  int N = static_cast<int>(rects.size() - 1);

  static constexpr int kMaxChainStages = 16;
  if (N > kMaxChainStages) {
    program.emitOpError("composed spatial shared-input: chain length ")
        << N << " exceeds the " << kMaxChainStages << "-stage cap";
    return failure();
  }

  auto isSquarePxP = [](RectOp r, int *Pout) {
    auto s = r.getShape();
    if (s.size() != 2 || s[0] < 2 || s[0] != s[1]) return false;
    if (Pout) *Pout = static_cast<int>(s[0]);
    return true;
  };
  auto is11 = [](RectOp r) {
    auto s = r.getShape();
    return s.size() == 2 && s[0] == 1 && s[1] == 1;
  };

  // Validate shapes: all gemms PxP, terminal rect is 1x1.
  int P = 0;
  for (int i = 0; i < N; ++i) {
    int Pi = 0;
    if (!isSquarePxP(rects[i], &Pi)) {
      rects[i].emitOpError("composed spatial shared-input: gemm rect ")
          << i << " must be PxP";
      return failure();
    }
    if (P == 0) P = Pi;
    else if (Pi != P) {
      rects[i].emitOpError("composed spatial shared-input: all gemm "
                           "sub-blocks must share P (got ") << Pi
          << " vs " << P << ")";
      return failure();
    }
  }
  if (!is11(rects[N])) {
    rects[N].emitOpError("composed spatial shared-input: terminal rect "
                         "must be [1,1]");
    return failure();
  }

  // Extract gemm kernels + dists; require all to be @gemm with two dists,
  // and the FIRST dist of every gemm must share the same name (= the
  // shared input A).
  struct GemmStage { KernelOp k; SmallVector<DistOp> dists; };
  SmallVector<GemmStage, 4> gemms(N);
  for (int i = 0; i < N; ++i) {
    rects[i].walk([&](Operation *op) {
      if (auto k = dyn_cast<KernelOp>(op)) gemms[i].k = k;
      if (auto d = dyn_cast<DistOp>(op)) gemms[i].dists.push_back(d);
    });
    if (!gemms[i].k || gemms[i].k.getCallee() != "gemm" ||
        gemms[i].dists.size() != 2) {
      rects[i].emitOpError("composed spatial shared-input: gemm rect ")
          << i << " must hold @gemm with 2 host dists";
      return failure();
    }
  }
  StringRef sharedName = gemms[0].dists[0].getName();
  for (int i = 1; i < N; ++i) {
    if (gemms[i].dists[0].getName() != sharedName) {
      gemms[i].dists[0].emitOpError("composed spatial shared-input: gemm ")
          << i << "'s first dist (" << gemms[i].dists[0].getName()
          << ") does not match shared input (" << sharedName << ")";
      return failure();
    }
  }

  // Terminal @add: must have N routed inputs (one per gemm) and no host
  // dists. Carries the program output via fabric.collect.
  KernelOp addK;
  CollectOp collectY;
  unsigned addDists = 0;
  rects[N].walk([&](Operation *op) {
    if (auto k = dyn_cast<KernelOp>(op)) addK = k;
    if (isa<DistOp>(op)) ++addDists;
    if (auto c = dyn_cast<CollectOp>(op)) collectY = c;
  });
  if (!addK || addK.getCallee() != "add" || addDists != 0 || !collectY) {
    rects[N].emitOpError("composed spatial shared-input MVP: terminal rect "
                         "must be @add with N routed inputs + no host "
                         "dists + a fabric.collect");
    return failure();
  }

  // Validate shapes — square chain. All gemms are M x M; B_k is M x M;
  // all outputs are M x M.
  auto dtOf = [](Value v) { return dyn_cast<DTensorType>(v.getType()); };
  DTensorType a0 = dtOf(gemms[0].k.getInputs()[0]);
  if (!a0 || a0.getShape().size() != 2 || a0.getShape()[0] != a0.getShape()[1]) {
    program.emitOpError("composed spatial shared-input: square shape "
                        "required (M == K == N) for the shared chain");
    return failure();
  }
  int64_t M = a0.getShape()[0];
  for (int i = 0; i < N; ++i) {
    DTensorType ai = dtOf(gemms[i].k.getInputs()[0]);
    DTensorType bi = dtOf(gemms[i].k.getInputs()[1]);
    DTensorType ci = dtOf(gemms[i].k.getOutputs()[0]);
    for (DTensorType t : {ai, bi, ci}) {
      if (!t || !t.getElementType().isF32() || t.getShape().size() != 2 ||
          blockShardFactor(t) != P) {
        gemms[i].k.emitOpError("composed spatial shared-input: f32 2-D "
                               "shard[P,P] required");
        return failure();
      }
    }
    if (ai.getShape()[0] != M || ai.getShape()[1] != M ||
        bi.getShape()[0] != M || bi.getShape()[1] != M ||
        ci.getShape()[0] != M || ci.getShape()[1] != M) {
      gemms[i].k.emitOpError("composed spatial shared-input MVP: every gemm "
                             "must be MxMxM (got differing shape)");
      return failure();
    }
  }
  if (M % P) {
    program.emitOpError("composed spatial shared-input: M must divide P");
    return failure();
  }
  int64_t Mt = M / P, Kt = M / P, Nt = M / P;

  std::string Aname = sharedName.str();
  SmallVector<std::string, 4> Bnames(N);
  for (int i = 0; i < N; ++i)
    Bnames[i] = gemms[i].dists[1].getName().str();
  std::string Yname = collectY.getName().str();

  int Cb = 1, Rb = 0;
  int W = Cb + P + 1;
  int Hgrid = std::max(Rb + P, 1);

  EmitResult result;
  result.layoutCsl = kSpatialGemmSubrectLayoutDistributedCsl;
  result.peCsl = kSpatialGemmSubrectPeDistributedCsl;
  result.extraFiles = {
      {"filler.csl", kSpatialGemmSubrectFillerCsl},
      {"my_broadcast.csl", kSpatialGemmSubrectMyBroadcastCsl},
      {"collectives_2d_subrect/params.csl",
       kSpatialGemmSubrectC2dParamsCsl},
      {"collectives_2d_subrect/pe.csl", kSpatialGemmSubrectC2dPeCsl},
      {"collectives_2d_subrect/ctrl_wavelet.csl",
       kSpatialGemmSubrectC2dCtrlCsl},
  };
  {
    llvm::raw_string_ostream os(result.manifestJson);
    os << "{\n"
       << "  \"arch\": \"wse3\",\n"
       << "  \"kernel\": \"spatial_distributed_shared_add_n" << N << "\",\n"
       << "  \"launch\": \"main\",\n"
       << "  \"P\": " << P << ",\n"
       << "  \"Mt\": " << Mt << ", \"Kt\": " << Kt << ", \"Nt\": " << Nt << ",\n"
       << "  \"origin\": [" << Cb << ", " << Rb << "],\n"
       << "  \"num_stages\": " << N << ",\n"
       << "  \"chain_mode\": 1,\n"
       << "  \"post_ops\": [";
    for (int i = 0; i < N; ++i) os << (i ? ", " : "") << "0";  // accumulate-only
    os << "],\n"
       << "  \"cslc_params\": \"W:" << W << ",H:" << Hgrid << ",Cb:" << Cb
       << ",Rb:" << Rb << ",P:" << P << ",Mt:" << Mt << ",Kt:" << Kt
       << ",Nt:" << Nt << ",num_stages:" << N << ",chain_mode:1";
    for (int i = 0; i < kMaxChainStages; ++i)
      os << ",post_op_" << i << ":0";
    os << "\",\n"
       << "  \"fabric_dims\": [" << (W + 7) << ", " << (Hgrid + 2) << "],\n"
       << "  \"fabric_offsets\": [4, 1],\n"
       << "  \"device_dtype\": \"f32\",\n"
       << "  \"inputs\": [\n"
       << "    { \"name\": \"" << Aname << "\", \"shape\": [" << M << ", " << M
       << "], \"dtype\": \"f32\", \"device_name\": \"A\", \"pe\": [" << Cb
       << ", " << Rb << "], \"tiling\": \"cliff\" },\n"
       << "    { \"name\": \"B_all\", \"shape\": [" << N << ", " << M << ", "
       << M << "], \"dtype\": \"f32\", \"device_name\": \"B\", \"pe\": ["
       << Cb << ", " << Rb << "], \"tiling\": \"cliff_stacked\", "
       << "\"slab_size\": " << (N * Kt * Nt) << ", \"stage_count\": " << N
       << ", \"stage_names\": [";
    for (int i = 0; i < N; ++i)
      os << (i ? ", " : "") << "\"" << Bnames[i] << "\"";
    os << "] }\n  ],\n"
       << "  \"outputs\": [\n"
       << "    { \"name\": \"" << Yname << "\", \"shape\": [" << M << ", " << M
       << "], \"dtype\": \"f32\", \"device_name\": \"C\", \"pe\": [" << Cb
       << ", " << Rb << "], \"tiling\": \"cliff\" }\n"
       << "  ]\n}\n";
  }
  {
    llvm::raw_string_ostream os(result.sourcemapJson);
    os << "{\n  \"entries\": [\n"
       << "    { \"file\": \"pe.csl\", \"line\": 1, "
       << "\"fabric_op\": \"fabric.kernel\", \"fabric_loc\": \""
       << jsonEscape(locStr(gemms[0].k)) << "\", \"detail\": \""
       << "spatial_distributed_shared_add_n" << N << " " << P << "x" << P
       << " @ (" << Cb << "," << Rb
       << ") (cliff in/out, A loaded once, SUMMA accumulates)\" }\n  ]\n}\n";
  }
  return result;
}

//===----------------------------------------------------------------------===//
// @attention — single-PE fused attention (DESIGN.md §6, P3).
//===----------------------------------------------------------------------===//

struct AttentionSpec {
  int64_t tq = 0, tk = 0, d = 0;
  int64_t grid = 1; // PE-rectangle edge: 1 = single-PE, P>1 = row-parallel
  std::string qName, kName, vName, oName;
  std::string kernelLoc;
  // The QK^T scale. If `hasScale` is false the kernel uses the standard
  // 1/sqrt(D); a `scale` attribute on the fabric.kernel overrides it (set by
  // the front door from a xat.qk_contract's `scale`).
  bool hasScale = false;
  double scale = 0.0;
  bool causal = false; // mask scores where key index > query index

  double effScale() const { return hasScale ? scale : 1.0 / std::sqrt((double)d); }

  // Query rows handled by each PE (row-parallel: Tq split across P*P PEs).
  int64_t rowsPerPe() const {
    return grid == 1 ? tq : tq / (grid * grid);
  }
};

/// Match a single 1x1-rectangle @attention(Q, K, V) -> O with f32 2-D
/// operands: Q[Tq,D], K[Tk,D], V[Tk,D] -> O[Tq,D].
FailureOr<AttentionSpec> matchAttention(ProgramOp program) {
  SmallVector<RectOp> rects;
  program.getBody().walk([&](RectOp r) { rects.push_back(r); });
  if (rects.size() != 1) {
    program.emitOpError("attention emitter supports exactly one fabric.rect");
    return failure();
  }
  RectOp rect = rects.front();
  if (!rect.getOrigin()) {
    rect.emitOpError("rectangle is unplaced — run --fabric-placement first");
    return failure();
  }
  ArrayRef<int64_t> rshape = rect.getShape();
  if (rshape.size() != 2 || rshape[0] != rshape[1] || rshape[0] < 1) {
    rect.emitOpError("attention emitter supports a square PxP rectangle");
    return failure();
  }
  int64_t grid = rshape[0];
  KernelOp kernel;
  for (Operation &op : rect.getBody().front())
    if (auto k = dyn_cast<KernelOp>(op))
      kernel = k;
  if (!kernel || kernel.getInputs().size() != 3 ||
      kernel.getOutputs().size() != 1) {
    rect.emitOpError("@attention expects 3 inputs (Q, K, V) and 1 output");
    return failure();
  }
  auto dt = [](Value v) { return dyn_cast<DTensorType>(v.getType()); };
  DTensorType q = dt(kernel.getInputs()[0]), k = dt(kernel.getInputs()[1]),
              v = dt(kernel.getInputs()[2]), o = dt(kernel.getOutputs()[0]);
  for (DTensorType t : {q, k, v, o}) {
    if (!t || !t.getElementType().isF32() || t.getShape().size() != 2) {
      kernel.emitOpError("@attention operands must be f32 2-D dtensors");
      return failure();
    }
  }
  int64_t tq = q.getShape()[0], d = q.getShape()[1], tk = k.getShape()[0];
  if (k.getShape()[1] != d || v.getShape()[0] != tk || v.getShape()[1] != d ||
      o.getShape()[0] != tq || o.getShape()[1] != d) {
    kernel.emitOpError("@attention shapes must be Q[Tq,D] K[Tk,D] V[Tk,D] "
                       "-> O[Tq,D]");
    return failure();
  }
  auto distQ = kernel.getInputs()[0].getDefiningOp<DistOp>();
  auto distK = kernel.getInputs()[1].getDefiningOp<DistOp>();
  auto distV = kernel.getInputs()[2].getDefiningOp<DistOp>();
  if (!distQ || !distK || !distV) {
    kernel.emitOpError("@attention inputs must come from fabric.dist");
    return failure();
  }
  CollectOp collectO;
  for (Operation *u : kernel.getOutputs()[0].getUsers())
    if (auto c = dyn_cast<CollectOp>(u))
      collectO = c;
  if (!collectO) {
    kernel.emitOpError("@attention output must be consumed by fabric.collect");
    return failure();
  }
  if (grid > 1 && tq % (grid * grid) != 0) {
    kernel.emitOpError("spatial @attention requires Tq divisible by P*P "
                       "(row-parallel split across the PE grid)");
    return failure();
  }
  AttentionSpec s;
  s.tq = tq;
  s.tk = tk;
  s.d = d;
  s.grid = grid;
  s.qName = distQ.getName().str();
  s.kName = distK.getName().str();
  s.vName = distV.getName().str();
  s.oName = collectO.getName().str();
  s.kernelLoc = locStr(kernel);
  if (auto sc = kernel->getAttrOfType<FloatAttr>("scale")) {
    s.hasScale = true;
    s.scale = sc.getValueAsDouble();
  }
  s.causal = kernel->hasAttr("causal");
  return s;
}

std::string buildAttentionPeCsl(const AttentionSpec &s) {
  const std::string &Q = s.qName, &K = s.kName, &V = s.vName, &O = s.oName;
  std::string out;
  llvm::raw_string_ostream os(out);
  os << "// CerebrasHLO P3 emitted kernel — generated, do not edit.\n"
     << "// Source: fabric.kernel @attention. Each PE computes full attention\n"
     << "// for its query-row slab (Tq below); K/V are replicated to every PE\n"
     << "// (row-parallel — no inter-PE communication).\n"
     << "// softmax exp uses exp(y) = 1/sig(-y) - 1 for y <= 0 — CSL <math>\n"
     << "// has sigmoid but no exp (DESIGN.md §6).\n\n"
     << "param memcpy_params;\n\n"
     << "const sys_mod = @import_module(\"<memcpy/memcpy>\", memcpy_params);\n"
     << "const math = @import_module(\"<math>\");\n\n"
     << "const Tq: i16 = " << s.rowsPerPe() << ";\n"
     << "const Tk: i16 = " << s.tk << ";\n"
     << "const D:  i16 = " << s.d << ";\n\n"
     << "var " << Q << ": [Tq*D]f32;\n"
     << "var " << K << ": [Tk*D]f32;\n"
     << "var " << V << ": [Tk*D]f32;\n"
     << "var " << O << ": [Tq*D]f32;\n"
     << "var Srow: [Tk]f32;\n\n"
     << "var " << Q << "_ptr: [*]f32 = &" << Q << ";\n"
     << "var " << K << "_ptr: [*]f32 = &" << K << ";\n"
     << "var " << V << "_ptr: [*]f32 = &" << V << ";\n"
     << "var " << O << "_ptr: [*]f32 = &" << O << ";\n\n"
     << "fn main() void {\n";
  if (s.hasScale)
    os << "  // QK^T scale — set by the front door (a xat.qk_contract scale).\n"
       << "  var scale: f32 = " << llvm::format("%.8e", s.scale) << ";\n";
  else
    os << "  // scale = 1/sqrt(D); invsqrt_f32 is not comptime-safe, so "
          "runtime\n"
       << "  var scale: f32 = math.invsqrt_f32(@as(f32, D));\n";
  os
     << "  for (@range(i16, Tq)) |q| {\n"
     << "    // scores: Srow[k] = scale * dot(Q[q], K[k]); track the row max\n"
     << "    var maxv: f32 = -3.0e38;\n"
     << "    for (@range(i16, Tk)) |kk| {\n"
     << "      var acc: f32 = 0.0;\n"
     << "      for (@range(i16, D)) |dd| {\n"
     << "        acc += " << Q << "[q*D + dd] * " << K << "[kk*D + dd];\n"
     << "      }\n"
     << "      acc *= scale;\n";
  if (s.causal)
    os << "      if (kk > q) { acc = -3.0e38; }  // causal mask\n";
  os << "      Srow[kk] = acc;\n"
     << "      if (acc > maxv) { maxv = acc; }\n"
     << "    }\n"
     << "    // softmax: e = exp(Srow - maxv) via 1/sig(-y) - 1\n"
     << "    var denom: f32 = 0.0;\n"
     << "    for (@range(i16, Tk)) |kk| {\n"
     << "      const y: f32 = Srow[kk] - maxv;\n"
     << "      const e: f32 = 1.0 / math.sig(-y) - 1.0;\n"
     << "      Srow[kk] = e;\n"
     << "      denom += e;\n"
     << "    }\n"
     << "    // output: O[q] = (Srow / denom) @ V\n"
     << "    for (@range(i16, D)) |dd| {\n"
     << "      var acc: f32 = 0.0;\n"
     << "      for (@range(i16, Tk)) |kk| {\n"
     << "        acc += Srow[kk] * " << V << "[kk*D + dd];\n"
     << "      }\n"
     << "      " << O << "[q*D + dd] = acc / denom;\n"
     << "    }\n"
     << "  }\n"
     << "  sys_mod.unblock_cmd_stream();\n"
     << "}\n\n"
     << "comptime {\n"
     << "  @export_symbol(" << Q << "_ptr, \"" << Q << "\");\n"
     << "  @export_symbol(" << K << "_ptr, \"" << K << "\");\n"
     << "  @export_symbol(" << V << "_ptr, \"" << V << "\");\n"
     << "  @export_symbol(" << O << "_ptr, \"" << O << "\");\n"
     << "  @export_symbol(main);\n"
     << "}\n";
  return out;
}

std::string buildAttentionLayoutCsl(const AttentionSpec &s) {
  int64_t P = s.grid;
  std::string out;
  llvm::raw_string_ostream os(out);
  // One PxP layout serves both cases — the loops run once for P == 1.
  os << "// CerebrasHLO P3 emitted layout — generated, do not edit.\n"
     << "// Source: fabric.program / fabric.rect (" << P << "x" << P << ", "
     << "row-parallel attention).\n\n"
     << "const memcpy = @import_module(\"<memcpy/get_params>\", .{\n"
     << "  .width = " << P << ",\n  .height = " << P << ",\n});\n\n"
     << "layout {\n"
     << "  @set_rectangle(" << P << ", " << P << ");\n"
     << "  var px: u16 = 0;\n"
     << "  while (px < " << P << ") : (px += 1) {\n"
     << "    const mp = memcpy.get_params(px);\n"
     << "    var py: u16 = 0;\n"
     << "    while (py < " << P << ") : (py += 1) {\n"
     << "      @set_tile_code(px, py, \"pe.csl\", .{ .memcpy_params = mp });\n"
     << "    }\n"
     << "  }\n\n"
     << "  @export_name(\"" << s.qName << "\", [*]f32, true);\n"
     << "  @export_name(\"" << s.kName << "\", [*]f32, true);\n"
     << "  @export_name(\"" << s.vName << "\", [*]f32, true);\n"
     << "  @export_name(\"" << s.oName << "\", [*]f32, true);\n"
     << "  @export_name(\"main\", fn()void);\n"
     << "}\n";
  return out;
}

std::string buildAttentionManifest(const AttentionSpec &s) {
  int64_t P = s.grid;
  int64_t fdimX = P == 1 ? 8 : P + 7;
  int64_t fdimY = P == 1 ? 3 : P + 2;
  std::string out;
  llvm::raw_string_ostream os(out);
  os << "{\n"
     << "  \"arch\": \"wse3\",\n"
     << "  \"kernel\": \"attention\",\n"
     << "  \"launch\": \"main\",\n"
     << "  \"grid\": [" << P << ", " << P << "],\n"
     << "  \"rows_per_pe\": " << s.rowsPerPe() << ",\n"
     << "  \"fabric_dims\": [" << fdimX << ", " << fdimY << "],\n"
     << "  \"fabric_offsets\": [4, 1],\n"
     << "  \"device_dtype\": \"f32\",\n"
     << "  \"scale\": " << llvm::format("%.8e", s.effScale()) << ",\n"
     << "  \"inputs\": [\n"
     << "    { \"name\": \"" << s.qName << "\", \"shape\": [" << s.tq << ", "
     << s.d << "], \"dtype\": \"f32\" },\n"
     << "    { \"name\": \"" << s.kName << "\", \"shape\": [" << s.tk << ", "
     << s.d << "], \"dtype\": \"f32\" },\n"
     << "    { \"name\": \"" << s.vName << "\", \"shape\": [" << s.tk << ", "
     << s.d << "], \"dtype\": \"f32\" }\n"
     << "  ],\n"
     << "  \"outputs\": [\n"
     << "    { \"name\": \"" << s.oName << "\", \"shape\": [" << s.tq << ", "
     << s.d << "], \"dtype\": \"f32\" }\n"
     << "  ]\n}\n";
  return out;
}

FailureOr<EmitResult> emitAttention(ProgramOp program) {
  FailureOr<AttentionSpec> s = matchAttention(program);
  if (failed(s))
    return failure();
  EmitResult result;
  result.peCsl = buildAttentionPeCsl(*s);
  result.layoutCsl = buildAttentionLayoutCsl(*s);
  result.manifestJson = buildAttentionManifest(*s);
  result.sourcemapJson =
      std::string("{\n  \"entries\": [\n    { \"file\": \"pe.csl\", "
                  "\"line\": 1, \"fabric_op\": \"fabric.kernel\", "
                  "\"fabric_loc\": \"") +
      jsonEscape(s->kernelLoc) + "\", \"detail\": \"attention\" }\n  ]\n}\n";
  return result;
}

//===----------------------------------------------------------------------===//
// @flash_attention — on-fabric two-pass key-tiled flash attention (DESIGN §6).
//===----------------------------------------------------------------------===//

/// Match @flash_attention(Q,K,V) -> O on a square PxP rectangle, f32 2-D
/// operands, with Tq and Tk divisible by P.
FailureOr<AttentionSpec> matchFlashAttention(ProgramOp program) {
  SmallVector<RectOp> rects;
  program.getBody().walk([&](RectOp r) { rects.push_back(r); });
  if (rects.size() != 1) {
    program.emitOpError("flash attention emitter supports one fabric.rect");
    return failure();
  }
  RectOp rect = rects.front();
  if (!rect.getOrigin()) {
    rect.emitOpError("rectangle is unplaced — run --fabric-placement first");
    return failure();
  }
  ArrayRef<int64_t> rshape = rect.getShape();
  if (rshape.size() != 2 || rshape[0] != rshape[1] || rshape[0] < 1) {
    rect.emitOpError("flash attention emitter supports a square PxP rectangle");
    return failure();
  }
  int64_t grid = rshape[0];
  KernelOp kernel;
  for (Operation &op : rect.getBody().front())
    if (auto k = dyn_cast<KernelOp>(op))
      kernel = k;
  if (!kernel || kernel.getInputs().size() != 3 ||
      kernel.getOutputs().size() != 1) {
    rect.emitOpError("@flash_attention expects 3 inputs (Q,K,V) and 1 output");
    return failure();
  }
  auto dt = [](Value v) { return dyn_cast<DTensorType>(v.getType()); };
  DTensorType q = dt(kernel.getInputs()[0]), k = dt(kernel.getInputs()[1]),
              v = dt(kernel.getInputs()[2]), o = dt(kernel.getOutputs()[0]);
  for (DTensorType t : {q, k, v, o}) {
    if (!t || !t.getElementType().isF32() || t.getShape().size() != 2) {
      kernel.emitOpError("@flash_attention operands must be f32 2-D dtensors");
      return failure();
    }
  }
  int64_t tq = q.getShape()[0], d = q.getShape()[1], tk = k.getShape()[0];
  if (k.getShape()[1] != d || v.getShape()[0] != tk || v.getShape()[1] != d ||
      o.getShape()[0] != tq || o.getShape()[1] != d) {
    kernel.emitOpError("@flash_attention shapes must be Q[Tq,D] K[Tk,D] "
                       "V[Tk,D] -> O[Tq,D]");
    return failure();
  }
  if (tq % grid != 0 || tk % grid != 0) {
    kernel.emitOpError("@flash_attention requires Tq and Tk divisible by the "
                       "grid P (queries tiled across rows, keys across cols)");
    return failure();
  }
  auto distQ = kernel.getInputs()[0].getDefiningOp<DistOp>();
  auto distK = kernel.getInputs()[1].getDefiningOp<DistOp>();
  auto distV = kernel.getInputs()[2].getDefiningOp<DistOp>();
  if (!distQ || !distK || !distV) {
    kernel.emitOpError("@flash_attention inputs must come from fabric.dist");
    return failure();
  }
  CollectOp collectO;
  for (Operation *u : kernel.getOutputs()[0].getUsers())
    if (auto c = dyn_cast<CollectOp>(u))
      collectO = c;
  if (!collectO) {
    kernel.emitOpError("@flash_attention output must feed a fabric.collect");
    return failure();
  }
  AttentionSpec s;
  s.tq = tq;
  s.tk = tk;
  s.d = d;
  s.grid = grid;
  s.qName = distQ.getName().str();
  s.kName = distK.getName().str();
  s.vName = distV.getName().str();
  s.oName = collectO.getName().str();
  s.kernelLoc = locStr(kernel);
  return s;
}

std::string buildFlashManifest(const AttentionSpec &s) {
  int64_t P = s.grid, Tqp = s.tq / P, Tkp = s.tk / P;
  std::string out;
  llvm::raw_string_ostream os(out);
  os << "{\n"
     << "  \"arch\": \"wse3\",\n"
     << "  \"kernel\": \"flash_attention\",\n"
     << "  \"launch\": \"main\",\n"
     << "  \"grid\": [" << P << ", " << P << "],\n"
     << "  \"tile\": { \"Tqp\": " << Tqp << ", \"Tkp\": " << Tkp
     << ", \"D\": " << s.d << " },\n"
     << "  \"cslc_params\": \"P:" << P << ",Tqp:" << Tqp << ",Tkp:" << Tkp
     << ",D:" << s.d << "\",\n"
     << "  \"fabric_dims\": [" << (P + 7) << ", " << (P + 2) << "],\n"
     << "  \"fabric_offsets\": [4, 1],\n"
     << "  \"device_dtype\": \"f32\",\n"
     << "  \"inputs\": [\n"
     << "    { \"name\": \"" << s.qName << "\", \"shape\": [" << s.tq << ", "
     << s.d << "], \"dtype\": \"f32\" },\n"
     << "    { \"name\": \"" << s.kName << "\", \"shape\": [" << s.tk << ", "
     << s.d << "], \"dtype\": \"f32\" },\n"
     << "    { \"name\": \"" << s.vName << "\", \"shape\": [" << s.tk << ", "
     << s.d << "], \"dtype\": \"f32\" }\n"
     << "  ],\n"
     << "  \"outputs\": [\n"
     << "    { \"name\": \"" << s.oName << "\", \"shape\": [" << s.tq << ", "
     << s.d << "], \"dtype\": \"f32\" }\n"
     << "  ]\n}\n";
  return out;
}

FailureOr<EmitResult> emitFlashAttention(ProgramOp program) {
  FailureOr<AttentionSpec> s = matchFlashAttention(program);
  if (failed(s))
    return failure();
  EmitResult result;
  // The flash attention template is fully parameterised by cslc --params;
  // its CSL is emitted verbatim (DESIGN.md §6, D5).
  result.layoutCsl = kFlashAttentionLayoutCsl;
  result.peCsl = kFlashAttentionPeCsl;
  result.manifestJson = buildFlashManifest(*s);
  result.sourcemapJson =
      std::string("{\n  \"entries\": [\n    { \"file\": \"pe.csl\", "
                  "\"line\": 1, \"fabric_op\": \"fabric.kernel\", "
                  "\"fabric_loc\": \"") +
      jsonEscape(s->kernelLoc) +
      "\", \"detail\": \"flash_attention\" }\n  ]\n}\n";
  return result;
}

//===----------------------------------------------------------------------===//
// @rmsnorm — single-PE RMS normalisation (DESIGN.md §6).
//===----------------------------------------------------------------------===//

struct RmsNormSpec {
  int64_t rows = 0, d = 0;
  SmallVector<int64_t> shape;   // rank ≥ 2; manifest reports this verbatim.
  double eps = 1.0e-5;          // read from the kernel's `eps` attr if present
  std::string xName, gName, yName;
  std::string kernelLoc;
};

/// Match @rmsnorm(X, gamma) -> Y on a 1x1 rectangle: X[Rows,D] f32, a 1-D
/// gamma[D] f32, output Y[Rows,D] f32.
FailureOr<RmsNormSpec> matchRmsNorm(ProgramOp program) {
  SmallVector<RectOp> rects;
  program.getBody().walk([&](RectOp r) { rects.push_back(r); });
  if (rects.size() != 1) {
    program.emitOpError("rmsnorm emitter supports exactly one fabric.rect");
    return failure();
  }
  RectOp rect = rects.front();
  if (!rect.getOrigin()) {
    rect.emitOpError("rectangle is unplaced — run --fabric-placement first");
    return failure();
  }
  if (rect.getShape() != ArrayRef<int64_t>{1, 1}) {
    rect.emitOpError("P3 rmsnorm emitter supports only a 1x1 rectangle");
    return failure();
  }
  KernelOp kernel;
  for (Operation &op : rect.getBody().front())
    if (auto k = dyn_cast<KernelOp>(op))
      kernel = k;
  if (!kernel || kernel.getInputs().size() != 2 ||
      kernel.getOutputs().size() != 1) {
    rect.emitOpError("@rmsnorm expects 2 inputs (X, gamma) and 1 output");
    return failure();
  }
  auto x = dyn_cast<DTensorType>(kernel.getInputs()[0].getType());
  auto g = dyn_cast<DTensorType>(kernel.getInputs()[1].getType());
  auto y = dyn_cast<DTensorType>(kernel.getOutputs()[0].getType());
  if (!x || !g || !y || !x.getElementType().isF32() ||
      !g.getElementType().isF32() || !y.getElementType().isF32()) {
    kernel.emitOpError("@rmsnorm operands must be f32 dtensors");
    return failure();
  }
  // Accept rank ≥ 2 for X and Y. All leading dims are treated as
  // "rows"; only the last dim is D. gamma stays rank-1 [D].
  if (x.getShape().size() < 2 || y.getShape().size() < 2 ||
      g.getShape().size() != 1) {
    kernel.emitOpError("@rmsnorm expects X[...,D], gamma[D] -> Y[...,D]");
    return failure();
  }
  int64_t d = x.getShape().back();
  int64_t rows = 1;
  for (size_t i = 0; i < x.getShape().size() - 1; ++i)
    rows *= x.getShape()[i];
  if (g.getShape()[0] != d || x.getShape() != y.getShape()) {
    kernel.emitOpError("@rmsnorm operand shapes are inconsistent");
    return failure();
  }
  auto distX = kernel.getInputs()[0].getDefiningOp<DistOp>();
  auto distG = kernel.getInputs()[1].getDefiningOp<DistOp>();
  if (!distX || !distG) {
    kernel.emitOpError("@rmsnorm inputs must come from fabric.dist");
    return failure();
  }
  CollectOp collectY;
  for (Operation *u : kernel.getOutputs()[0].getUsers())
    if (auto c = dyn_cast<CollectOp>(u))
      collectY = c;
  if (!collectY) {
    kernel.emitOpError("@rmsnorm output must be consumed by fabric.collect");
    return failure();
  }
  RmsNormSpec s;
  s.rows = rows;
  s.d = d;
  s.shape.assign(x.getShape().begin(), x.getShape().end());
  s.xName = distX.getName().str();
  s.gName = distG.getName().str();
  s.yName = collectY.getName().str();
  s.kernelLoc = locStr(kernel);
  if (auto e = kernel->getAttrOfType<FloatAttr>("eps"))
    s.eps = e.getValueAsDouble();
  return s;
}

std::string buildRmsNormPeCsl(const RmsNormSpec &s) {
  const std::string &X = s.xName, &G = s.gName, &Y = s.yName;
  std::string out;
  llvm::raw_string_ostream os(out);
  os << "// CerebrasHLO P3 emitted kernel — generated, do not edit.\n"
     << "// Source: fabric.kernel @rmsnorm on a 1x1 PE rectangle.\n"
     << "// Y[r,:] = X[r,:] / sqrt(mean(X[r,:]^2) + eps) * gamma.\n\n"
     << "param memcpy_params;\n\n"
     << "const sys_mod = @import_module(\"<memcpy/memcpy>\", memcpy_params);\n"
     << "const math = @import_module(\"<math>\");\n\n"
     << "const Rows: i16 = " << s.rows << ";\n"
     << "const D:    i16 = " << s.d << ";\n"
     << "const eps:  f32 = " << llvm::format("%.8e", s.eps) << ";\n\n"
     << "var " << X << ": [Rows*D]f32;\n"
     << "var " << G << ": [D]f32;\n"
     << "var " << Y << ": [Rows*D]f32;\n\n"
     << "var " << X << "_ptr: [*]f32 = &" << X << ";\n"
     << "var " << G << "_ptr: [*]f32 = &" << G << ";\n"
     << "var " << Y << "_ptr: [*]f32 = &" << Y << ";\n\n"
     << "fn main() void {\n"
     << "  for (@range(i16, Rows)) |r| {\n"
     << "    // mean of squares over the row\n"
     << "    var ss: f32 = 0.0;\n"
     << "    for (@range(i16, D)) |d| {\n"
     << "      const x: f32 = " << X << "[r*D + d];\n"
     << "      ss += x * x;\n"
     << "    }\n"
     << "    const inv: f32 = math.invsqrt_f32(ss / @as(f32, D) + eps);\n"
     << "    for (@range(i16, D)) |d| {\n"
     << "      " << Y << "[r*D + d] = " << X << "[r*D + d] * inv * " << G
     << "[d];\n"
     << "    }\n"
     << "  }\n"
     << "  sys_mod.unblock_cmd_stream();\n"
     << "}\n\n"
     << "comptime {\n"
     << "  @export_symbol(" << X << "_ptr, \"" << X << "\");\n"
     << "  @export_symbol(" << G << "_ptr, \"" << G << "\");\n"
     << "  @export_symbol(" << Y << "_ptr, \"" << Y << "\");\n"
     << "  @export_symbol(main);\n"
     << "}\n";
  return out;
}

std::string buildRmsNormLayoutCsl(const RmsNormSpec &s) {
  std::string out;
  llvm::raw_string_ostream os(out);
  os << "// CerebrasHLO P3 emitted layout — generated, do not edit.\n"
     << "// Source: fabric.program / fabric.rect (1x1).\n\n"
     << "const memcpy = @import_module(\"<memcpy/get_params>\", .{\n"
     << "  .width = 1,\n  .height = 1,\n});\n\n"
     << "layout {\n"
     << "  @set_rectangle(1, 1);\n"
     << "  @set_tile_code(0, 0, \"pe.csl\", .{\n"
     << "    .memcpy_params = memcpy.get_params(0),\n  });\n\n"
     << "  @export_name(\"" << s.xName << "\", [*]f32, true);\n"
     << "  @export_name(\"" << s.gName << "\", [*]f32, true);\n"
     << "  @export_name(\"" << s.yName << "\", [*]f32, true);\n"
     << "  @export_name(\"main\", fn()void);\n"
     << "}\n";
  return out;
}

std::string buildRmsNormManifest(const RmsNormSpec &s) {
  std::string out;
  llvm::raw_string_ostream os(out);
  auto shapeJson = [&](ArrayRef<int64_t> sh) {
    os << "[";
    for (size_t i = 0; i < sh.size(); ++i) {
      if (i) os << ", ";
      os << sh[i];
    }
    os << "]";
  };
  os << "{\n"
     << "  \"arch\": \"wse3\",\n"
     << "  \"kernel\": \"rmsnorm\",\n"
     << "  \"launch\": \"main\",\n"
     << "  \"grid\": [1, 1],\n"
     << "  \"fabric_dims\": [8, 3],\n"
     << "  \"fabric_offsets\": [4, 1],\n"
     << "  \"device_dtype\": \"f32\",\n"
     << "  \"inputs\": [\n"
     << "    { \"name\": \"" << s.xName << "\", \"shape\": ";
  shapeJson(s.shape);
  os << ", \"dtype\": \"f32\" },\n"
     << "    { \"name\": \"" << s.gName << "\", \"shape\": [" << s.d
     << "], \"dtype\": \"f32\" }\n"
     << "  ],\n"
     << "  \"outputs\": [\n"
     << "    { \"name\": \"" << s.yName << "\", \"shape\": ";
  shapeJson(s.shape);
  os << ", \"dtype\": \"f32\" }\n"
     << "  ]\n}\n";
  return out;
}

FailureOr<EmitResult> emitRmsNorm(ProgramOp program) {
  FailureOr<RmsNormSpec> s = matchRmsNorm(program);
  if (failed(s))
    return failure();
  EmitResult result;
  result.peCsl = buildRmsNormPeCsl(*s);
  result.layoutCsl = buildRmsNormLayoutCsl(*s);
  result.manifestJson = buildRmsNormManifest(*s);
  result.sourcemapJson =
      std::string("{\n  \"entries\": [\n    { \"file\": \"pe.csl\", "
                  "\"line\": 1, \"fabric_op\": \"fabric.kernel\", "
                  "\"fabric_loc\": \"") +
      jsonEscape(s->kernelLoc) + "\", \"detail\": \"rmsnorm\" }\n  ]\n}\n";
  return result;
}

//===----------------------------------------------------------------------===//
// @layernorm — single-PE layer normalisation (DESIGN.md §10 — xat stage 2).
// Y[r,:] = (X[r,:] - mean) / sqrt(var + eps) * gamma + beta.  Unlike RMS norm
// it mean-centres and adds a beta bias; a 3-D [BatchHeads,Seq,FeatureDim]
// input collapses to [rows, FeatureDim] since the norm is per-row.
//===----------------------------------------------------------------------===//

struct LayerNormSpec {
  int64_t rows = 0, d = 0;
  // Full input/output shape (rank ≥ 2). The PE compute body sees
  // `rows × d` elements regardless of rank; the manifest reports the
  // original rank so the host shapes match JAX's expectation.
  SmallVector<int64_t> shape;
  double eps = 1.0e-5;
  std::string xName, gName, bName, yName;
  std::string kernelLoc;
};

FailureOr<LayerNormSpec> matchLayerNorm(ProgramOp program) {
  SmallVector<RectOp> rects;
  program.getBody().walk([&](RectOp r) { rects.push_back(r); });
  if (rects.size() != 1) {
    program.emitOpError("layernorm emitter supports exactly one fabric.rect");
    return failure();
  }
  RectOp rect = rects.front();
  if (!rect.getOrigin()) {
    rect.emitOpError("rectangle is unplaced — run --fabric-placement first");
    return failure();
  }
  if (rect.getShape() != ArrayRef<int64_t>{1, 1}) {
    rect.emitOpError("layernorm emitter supports only a 1x1 rectangle");
    return failure();
  }
  KernelOp kernel;
  for (Operation &op : rect.getBody().front())
    if (auto k = dyn_cast<KernelOp>(op))
      kernel = k;
  if (!kernel || kernel.getInputs().size() != 3 ||
      kernel.getOutputs().size() != 1) {
    rect.emitOpError("@layernorm expects 3 inputs (X, gamma, beta), 1 output");
    return failure();
  }
  auto x = dyn_cast<DTensorType>(kernel.getInputs()[0].getType());
  auto g = dyn_cast<DTensorType>(kernel.getInputs()[1].getType());
  auto b = dyn_cast<DTensorType>(kernel.getInputs()[2].getType());
  auto y = dyn_cast<DTensorType>(kernel.getOutputs()[0].getType());
  for (DTensorType t : {x, g, b, y})
    if (!t || !t.getElementType().isF32()) {
      kernel.emitOpError("@layernorm operands must be f32 dtensors");
      return failure();
    }
  // Accept rank ≥ 2 for X and Y. All leading dims are treated as
  // "rows" (the per-row normalization independent dim); only the last
  // dim is D. gamma and beta stay rank-1 [D].
  if (x.getShape().size() < 2 || y.getShape().size() < 2 ||
      g.getShape().size() != 1 || b.getShape().size() != 1) {
    kernel.emitOpError("@layernorm expects X[...,D], gamma[D], beta[D]");
    return failure();
  }
  int64_t d = x.getShape().back();
  int64_t rows = 1;
  for (size_t i = 0; i < x.getShape().size() - 1; ++i)
    rows *= x.getShape()[i];
  int64_t yRows = 1;
  for (size_t i = 0; i < y.getShape().size() - 1; ++i)
    yRows *= y.getShape()[i];
  if (g.getShape()[0] != d || b.getShape()[0] != d ||
      yRows != rows || y.getShape().back() != d ||
      x.getShape() != y.getShape()) {
    kernel.emitOpError("@layernorm operand shapes are inconsistent");
    return failure();
  }
  auto distX = kernel.getInputs()[0].getDefiningOp<DistOp>();
  auto distG = kernel.getInputs()[1].getDefiningOp<DistOp>();
  auto distB = kernel.getInputs()[2].getDefiningOp<DistOp>();
  if (!distX || !distG || !distB) {
    kernel.emitOpError("@layernorm inputs must come from fabric.dist");
    return failure();
  }
  CollectOp collectY;
  for (Operation *u : kernel.getOutputs()[0].getUsers())
    if (auto c = dyn_cast<CollectOp>(u))
      collectY = c;
  if (!collectY) {
    kernel.emitOpError("@layernorm output must be consumed by fabric.collect");
    return failure();
  }
  LayerNormSpec s;
  s.rows = rows;
  s.d = d;
  s.shape.assign(x.getShape().begin(), x.getShape().end());
  s.xName = distX.getName().str();
  s.gName = distG.getName().str();
  s.bName = distB.getName().str();
  s.yName = collectY.getName().str();
  s.kernelLoc = locStr(kernel);
  if (auto e = kernel->getAttrOfType<FloatAttr>("eps"))
    s.eps = e.getValueAsDouble();
  return s;
}

std::string buildLayerNormPeCsl(const LayerNormSpec &s) {
  const std::string &X = s.xName, &G = s.gName, &B = s.bName, &Y = s.yName;
  std::string out;
  llvm::raw_string_ostream os(out);
  os << "// CerebrasHLO emitted kernel — generated, do not edit.\n"
     << "// Source: fabric.kernel @layernorm on a 1x1 PE rectangle.\n"
     << "// Y[r,:] = (X[r,:] - mean) / sqrt(var + eps) * gamma + beta.\n\n"
     << "param memcpy_params;\n\n"
     << "const sys_mod = @import_module(\"<memcpy/memcpy>\", memcpy_params);\n"
     << "const math = @import_module(\"<math>\");\n\n"
     << "const Rows: i16 = " << s.rows << ";\n"
     << "const D:    i16 = " << s.d << ";\n"
     << "const eps:  f32 = " << llvm::format("%.8e", s.eps) << ";\n\n"
     << "var " << X << ": [Rows*D]f32;\n"
     << "var " << G << ": [D]f32;\n"
     << "var " << B << ": [D]f32;\n"
     << "var " << Y << ": [Rows*D]f32;\n\n"
     << "var " << X << "_ptr: [*]f32 = &" << X << ";\n"
     << "var " << G << "_ptr: [*]f32 = &" << G << ";\n"
     << "var " << B << "_ptr: [*]f32 = &" << B << ";\n"
     << "var " << Y << "_ptr: [*]f32 = &" << Y << ";\n\n"
     << "fn main() void {\n"
     << "  const invD: f32 = 1.0 / @as(f32, D);\n"
     << "  for (@range(i16, Rows)) |r| {\n"
     << "    var mean: f32 = 0.0;\n"
     << "    for (@range(i16, D)) |d| { mean += " << X << "[r*D + d]; }\n"
     << "    mean *= invD;\n"
     << "    var varr: f32 = 0.0;\n"
     << "    for (@range(i16, D)) |d| {\n"
     << "      const c: f32 = " << X << "[r*D + d] - mean;\n"
     << "      varr += c * c;\n"
     << "    }\n"
     << "    const inv: f32 = math.invsqrt_f32(varr * invD + eps);\n"
     << "    for (@range(i16, D)) |d| {\n"
     << "      " << Y << "[r*D + d] = (" << X << "[r*D + d] - mean) * inv * "
     << G << "[d] + " << B << "[d];\n"
     << "    }\n"
     << "  }\n"
     << "  sys_mod.unblock_cmd_stream();\n"
     << "}\n\n"
     << "comptime {\n"
     << "  @export_symbol(" << X << "_ptr, \"" << X << "\");\n"
     << "  @export_symbol(" << G << "_ptr, \"" << G << "\");\n"
     << "  @export_symbol(" << B << "_ptr, \"" << B << "\");\n"
     << "  @export_symbol(" << Y << "_ptr, \"" << Y << "\");\n"
     << "  @export_symbol(main);\n}\n";
  return out;
}

std::string buildLayerNormLayoutCsl(const LayerNormSpec &s) {
  std::string out;
  llvm::raw_string_ostream os(out);
  os << "// CerebrasHLO emitted layout — generated, do not edit.\n"
     << "// Source: fabric.program / fabric.rect (1x1).\n\n"
     << "const memcpy = @import_module(\"<memcpy/get_params>\", .{\n"
     << "  .width = 1,\n  .height = 1,\n});\n\n"
     << "layout {\n"
     << "  @set_rectangle(1, 1);\n"
     << "  @set_tile_code(0, 0, \"pe.csl\", .{\n"
     << "    .memcpy_params = memcpy.get_params(0),\n  });\n\n"
     << "  @export_name(\"" << s.xName << "\", [*]f32, true);\n"
     << "  @export_name(\"" << s.gName << "\", [*]f32, true);\n"
     << "  @export_name(\"" << s.bName << "\", [*]f32, true);\n"
     << "  @export_name(\"" << s.yName << "\", [*]f32, true);\n"
     << "  @export_name(\"main\", fn()void);\n"
     << "}\n";
  return out;
}

std::string buildLayerNormManifest(const LayerNormSpec &s) {
  std::string out;
  llvm::raw_string_ostream os(out);
  auto shapeJson = [&](ArrayRef<int64_t> sh) {
    os << "[";
    for (size_t i = 0; i < sh.size(); ++i) {
      if (i) os << ", ";
      os << sh[i];
    }
    os << "]";
  };
  os << "{\n  \"arch\": \"wse3\",\n  \"kernel\": \"layernorm\",\n"
     << "  \"launch\": \"main\",\n  \"grid\": [1, 1],\n"
     << "  \"fabric_dims\": [8, 3],\n  \"fabric_offsets\": [4, 1],\n"
     << "  \"device_dtype\": \"f32\",\n  \"inputs\": [\n"
     << "    { \"name\": \"" << s.xName << "\", \"shape\": ";
  shapeJson(s.shape);
  os << ", \"dtype\": \"f32\" },\n"
     << "    { \"name\": \"" << s.gName << "\", \"shape\": [" << s.d
     << "], \"dtype\": \"f32\" },\n"
     << "    { \"name\": \"" << s.bName << "\", \"shape\": [" << s.d
     << "], \"dtype\": \"f32\" }\n  ],\n  \"outputs\": [\n"
     << "    { \"name\": \"" << s.yName << "\", \"shape\": ";
  shapeJson(s.shape);
  os << ", \"dtype\": \"f32\" }\n  ]\n}\n";
  return out;
}

FailureOr<EmitResult> emitLayerNorm(ProgramOp program) {
  FailureOr<LayerNormSpec> s = matchLayerNorm(program);
  if (failed(s))
    return failure();
  EmitResult result;
  result.peCsl = buildLayerNormPeCsl(*s);
  result.layoutCsl = buildLayerNormLayoutCsl(*s);
  result.manifestJson = buildLayerNormManifest(*s);
  result.sourcemapJson =
      std::string("{\n  \"entries\": [\n    { \"file\": \"pe.csl\", "
                  "\"line\": 1, \"fabric_op\": \"fabric.kernel\", "
                  "\"fabric_loc\": \"") +
      jsonEscape(s->kernelLoc) + "\", \"detail\": \"layernorm\" }\n  ]\n}\n";
  return result;
}

//===----------------------------------------------------------------------===//
// @linear — single-PE fused matmul (DESIGN.md §10 — xat stage 2).
// Y = activation(A @ W + bias).  XERN's `xat.fused_matmul` carries a 1-D bias
// (broadcast over the rows) and an `activation_kind`; the fused kernel adds
// the bias and the activation in the gemm epilogue.
//===----------------------------------------------------------------------===//

struct LinearSpec {
  int64_t m = 0, k = 0, n = 0;
  std::string activation = "none"; // "none" or "gelu"
  std::string aName, wName, bName, yName;
  std::string kernelLoc;
};

FailureOr<LinearSpec> matchLinear(ProgramOp program) {
  SmallVector<RectOp> rects;
  program.getBody().walk([&](RectOp r) { rects.push_back(r); });
  if (rects.size() != 1) {
    program.emitOpError("linear emitter supports exactly one fabric.rect");
    return failure();
  }
  RectOp rect = rects.front();
  if (!rect.getOrigin()) {
    rect.emitOpError("rectangle is unplaced — run --fabric-placement first");
    return failure();
  }
  if (rect.getShape() != ArrayRef<int64_t>{1, 1}) {
    rect.emitOpError("linear emitter supports only a 1x1 rectangle");
    return failure();
  }
  KernelOp kernel;
  for (Operation &op : rect.getBody().front())
    if (auto k = dyn_cast<KernelOp>(op))
      kernel = k;
  if (!kernel || kernel.getInputs().size() != 3 ||
      kernel.getOutputs().size() != 1) {
    rect.emitOpError("@linear expects 3 inputs (A, W, bias) and 1 output");
    return failure();
  }
  auto a = dyn_cast<DTensorType>(kernel.getInputs()[0].getType());
  auto w = dyn_cast<DTensorType>(kernel.getInputs()[1].getType());
  auto b = dyn_cast<DTensorType>(kernel.getInputs()[2].getType());
  auto y = dyn_cast<DTensorType>(kernel.getOutputs()[0].getType());
  for (DTensorType t : {a, w, b, y})
    if (!t || !t.getElementType().isF32()) {
      kernel.emitOpError("@linear operands must be f32 dtensors");
      return failure();
    }
  if (a.getShape().size() != 2 || w.getShape().size() != 2 ||
      b.getShape().size() != 1 || y.getShape().size() != 2) {
    kernel.emitOpError("@linear expects A[M,K], W[K,N], bias[N] -> Y[M,N]");
    return failure();
  }
  int64_t m = a.getShape()[0], k = a.getShape()[1], n = w.getShape()[1];
  if (w.getShape()[0] != k || b.getShape()[0] != n || y.getShape()[0] != m ||
      y.getShape()[1] != n) {
    kernel.emitOpError("@linear operand shapes are inconsistent");
    return failure();
  }
  auto distA = kernel.getInputs()[0].getDefiningOp<DistOp>();
  auto distW = kernel.getInputs()[1].getDefiningOp<DistOp>();
  auto distB = kernel.getInputs()[2].getDefiningOp<DistOp>();
  if (!distA || !distW || !distB) {
    kernel.emitOpError("@linear inputs must come from fabric.dist");
    return failure();
  }
  CollectOp collectY;
  for (Operation *u : kernel.getOutputs()[0].getUsers())
    if (auto c = dyn_cast<CollectOp>(u))
      collectY = c;
  if (!collectY) {
    kernel.emitOpError("@linear output must be consumed by fabric.collect");
    return failure();
  }
  LinearSpec s;
  s.m = m;
  s.k = k;
  s.n = n;
  s.aName = distA.getName().str();
  s.wName = distW.getName().str();
  s.bName = distB.getName().str();
  s.yName = collectY.getName().str();
  s.kernelLoc = locStr(kernel);
  if (auto act = kernel->getAttrOfType<StringAttr>("activation"))
    s.activation = act.getValue().str();
  if (s.activation != "none" && s.activation != "gelu") {
    kernel.emitOpError("@linear activation '")
        << s.activation << "' is unsupported (only none/gelu)";
    return failure();
  }
  return s;
}

std::string buildLinearPeCsl(const LinearSpec &s) {
  const std::string &A = s.aName, &W = s.wName, &B = s.bName, &Y = s.yName;
  std::string out;
  llvm::raw_string_ostream os(out);
  os << "// CerebrasHLO emitted kernel — generated, do not edit.\n"
     << "// Source: fabric.kernel @linear on a 1x1 PE rectangle.\n"
     << "// Y = " << (s.activation == "gelu" ? "gelu(" : "(") << A << " @ "
     << W << " + " << B << ")  (fused matmul + bias)\n\n"
     << "param memcpy_params;\n\n"
     << "const sys_mod = @import_module(\"<memcpy/memcpy>\", memcpy_params);\n"
     << "const math = @import_module(\"<math>\");\n\n"
     << "const M: i16 = " << s.m << ";\n"
     << "const K: i16 = " << s.k << ";\n"
     << "const N: i16 = " << s.n << ";\n\n"
     << "var " << A << ": [M*K]f32;\n"
     << "var " << W << ": [K*N]f32;\n"
     << "var " << B << ": [N]f32;\n"
     << "var " << Y << ": [M*N]f32;\n\n"
     << "var " << A << "_ptr: [*]f32 = &" << A << ";\n"
     << "var " << W << "_ptr: [*]f32 = &" << W << ";\n"
     << "var " << B << "_ptr: [*]f32 = &" << B << ";\n"
     << "var " << Y << "_ptr: [*]f32 = &" << Y << ";\n\n"
     << "fn main() void {\n"
     << "  for (@range(i16, M)) |m| {\n"
     << "    for (@range(i16, N)) |n| {\n"
     << "      var acc: f32 = " << B << "[n];\n"
     << "      for (@range(i16, K)) |kk| {\n"
     << "        acc += " << A << "[m*K + kk] * " << W << "[kk*N + n];\n"
     << "      }\n";
  if (s.activation == "gelu")
    os << "      " << Y << "[m*N + n] = acc * math.sig(1.702 * acc);\n";
  else
    os << "      " << Y << "[m*N + n] = acc;\n";
  os << "    }\n  }\n"
     << "  sys_mod.unblock_cmd_stream();\n}\n\n"
     << "comptime {\n"
     << "  @export_symbol(" << A << "_ptr, \"" << A << "\");\n"
     << "  @export_symbol(" << W << "_ptr, \"" << W << "\");\n"
     << "  @export_symbol(" << B << "_ptr, \"" << B << "\");\n"
     << "  @export_symbol(" << Y << "_ptr, \"" << Y << "\");\n"
     << "  @export_symbol(main);\n}\n";
  return out;
}

std::string buildLinearLayoutCsl(const LinearSpec &s) {
  std::string out;
  llvm::raw_string_ostream os(out);
  os << "// CerebrasHLO emitted layout — generated, do not edit.\n"
     << "// Source: fabric.program / fabric.rect (1x1).\n\n"
     << "const memcpy = @import_module(\"<memcpy/get_params>\", .{\n"
     << "  .width = 1,\n  .height = 1,\n});\n\n"
     << "layout {\n  @set_rectangle(1, 1);\n"
     << "  @set_tile_code(0, 0, \"pe.csl\", .{\n"
     << "    .memcpy_params = memcpy.get_params(0),\n  });\n\n"
     << "  @export_name(\"" << s.aName << "\", [*]f32, true);\n"
     << "  @export_name(\"" << s.wName << "\", [*]f32, true);\n"
     << "  @export_name(\"" << s.bName << "\", [*]f32, true);\n"
     << "  @export_name(\"" << s.yName << "\", [*]f32, true);\n"
     << "  @export_name(\"main\", fn()void);\n}\n";
  return out;
}

std::string buildLinearManifest(const LinearSpec &s) {
  std::string out;
  llvm::raw_string_ostream os(out);
  os << "{\n  \"arch\": \"wse3\",\n  \"kernel\": \"linear\",\n"
     << "  \"launch\": \"main\",\n  \"grid\": [1, 1],\n"
     << "  \"fabric_dims\": [8, 3],\n  \"fabric_offsets\": [4, 1],\n"
     << "  \"device_dtype\": \"f32\",\n"
     << "  \"activation\": \"" << s.activation << "\",\n  \"inputs\": [\n"
     << "    { \"name\": \"" << s.aName << "\", \"shape\": [" << s.m << ", "
     << s.k << "], \"dtype\": \"f32\" },\n"
     << "    { \"name\": \"" << s.wName << "\", \"shape\": [" << s.k << ", "
     << s.n << "], \"dtype\": \"f32\" },\n"
     << "    { \"name\": \"" << s.bName << "\", \"shape\": [" << s.n
     << "], \"dtype\": \"f32\" }\n  ],\n  \"outputs\": [\n"
     << "    { \"name\": \"" << s.yName << "\", \"shape\": [" << s.m << ", "
     << s.n << "], \"dtype\": \"f32\" }\n  ]\n}\n";
  return out;
}

FailureOr<EmitResult> emitLinear(ProgramOp program) {
  FailureOr<LinearSpec> s = matchLinear(program);
  if (failed(s))
    return failure();
  EmitResult result;
  result.peCsl = buildLinearPeCsl(*s);
  result.layoutCsl = buildLinearLayoutCsl(*s);
  result.manifestJson = buildLinearManifest(*s);
  result.sourcemapJson =
      std::string("{\n  \"entries\": [\n    { \"file\": \"pe.csl\", "
                  "\"line\": 1, \"fabric_op\": \"fabric.kernel\", "
                  "\"fabric_loc\": \"") +
      jsonEscape(s->kernelLoc) + "\", \"detail\": \"linear\" }\n  ]\n}\n";
  return result;
}

//===----------------------------------------------------------------------===//
// @swiglu — single-PE fused SwiGLU feed-forward (DESIGN.md §10 — xat stage 2).
// Y = (silu(X @ W_gate) * (X @ W_up)) @ W_down,  silu(z) = z * sigmoid(z).
// A 4-operand kernel: the gate/up projections and the down projection are
// fused into one PE body via a [B*I] intermediate.
//===----------------------------------------------------------------------===//

struct SwigluSpec {
  int64_t b = 0, h = 0, i = 0, hout = 0;
  std::string xName, wgName, wuName, wdName, yName;
  std::string kernelLoc;
};

FailureOr<SwigluSpec> matchSwiglu(ProgramOp program) {
  SmallVector<RectOp> rects;
  program.getBody().walk([&](RectOp r) { rects.push_back(r); });
  if (rects.size() != 1) {
    program.emitOpError("swiglu emitter supports exactly one fabric.rect");
    return failure();
  }
  RectOp rect = rects.front();
  if (!rect.getOrigin()) {
    rect.emitOpError("rectangle is unplaced — run --fabric-placement first");
    return failure();
  }
  if (rect.getShape() != ArrayRef<int64_t>{1, 1}) {
    rect.emitOpError("swiglu emitter supports only a 1x1 rectangle");
    return failure();
  }
  KernelOp kernel;
  for (Operation &op : rect.getBody().front())
    if (auto k = dyn_cast<KernelOp>(op))
      kernel = k;
  if (!kernel || kernel.getInputs().size() != 4 ||
      kernel.getOutputs().size() != 1) {
    rect.emitOpError("@swiglu expects 4 inputs (X, W_gate, W_up, W_down) "
                     "and 1 output");
    return failure();
  }
  auto x = dyn_cast<DTensorType>(kernel.getInputs()[0].getType());
  auto wg = dyn_cast<DTensorType>(kernel.getInputs()[1].getType());
  auto wu = dyn_cast<DTensorType>(kernel.getInputs()[2].getType());
  auto wd = dyn_cast<DTensorType>(kernel.getInputs()[3].getType());
  auto y = dyn_cast<DTensorType>(kernel.getOutputs()[0].getType());
  for (DTensorType t : {x, wg, wu, wd, y})
    if (!t || !t.getElementType().isF32() || t.getShape().size() != 2) {
      kernel.emitOpError("@swiglu operands must be f32 2-D dtensors");
      return failure();
    }
  int64_t b = x.getShape()[0], h = x.getShape()[1], i = wg.getShape()[1],
          hout = wd.getShape()[1];
  if (wg.getShape()[0] != h || wu.getShape()[0] != h ||
      wu.getShape()[1] != i || wd.getShape()[0] != i ||
      y.getShape()[0] != b || y.getShape()[1] != hout) {
    kernel.emitOpError("@swiglu shapes must be X[B,H], W_gate[H,I], "
                       "W_up[H,I], W_down[I,H_out] -> Y[B,H_out]");
    return failure();
  }
  auto dX = kernel.getInputs()[0].getDefiningOp<DistOp>();
  auto dWg = kernel.getInputs()[1].getDefiningOp<DistOp>();
  auto dWu = kernel.getInputs()[2].getDefiningOp<DistOp>();
  auto dWd = kernel.getInputs()[3].getDefiningOp<DistOp>();
  if (!dX || !dWg || !dWu || !dWd) {
    kernel.emitOpError("@swiglu inputs must come from fabric.dist");
    return failure();
  }
  CollectOp collectY;
  for (Operation *u : kernel.getOutputs()[0].getUsers())
    if (auto c = dyn_cast<CollectOp>(u))
      collectY = c;
  if (!collectY) {
    kernel.emitOpError("@swiglu output must be consumed by fabric.collect");
    return failure();
  }
  SwigluSpec s;
  s.b = b;
  s.h = h;
  s.i = i;
  s.hout = hout;
  s.xName = dX.getName().str();
  s.wgName = dWg.getName().str();
  s.wuName = dWu.getName().str();
  s.wdName = dWd.getName().str();
  s.yName = collectY.getName().str();
  s.kernelLoc = locStr(kernel);
  return s;
}

std::string buildSwigluPeCsl(const SwigluSpec &s) {
  const std::string &X = s.xName, &Wg = s.wgName, &Wu = s.wuName,
                     &Wd = s.wdName, &Y = s.yName;
  std::string out;
  llvm::raw_string_ostream os(out);
  os << "// CerebrasHLO emitted kernel — generated, do not edit.\n"
     << "// Source: fabric.kernel @swiglu on a 1x1 PE rectangle.\n"
     << "// Y = (silu(" << X << " @ " << Wg << ") * (" << X << " @ " << Wu
     << ")) @ " << Wd << ",  silu(z) = z * sigmoid(z).\n\n"
     << "param memcpy_params;\n\n"
     << "const sys_mod = @import_module(\"<memcpy/memcpy>\", memcpy_params);\n"
     << "const math = @import_module(\"<math>\");\n\n"
     << "const B:    i16 = " << s.b << ";\n"
     << "const H:    i16 = " << s.h << ";\n"
     << "const I:    i16 = " << s.i << ";\n"
     << "const Hout: i16 = " << s.hout << ";\n\n"
     << "var " << X << ": [B*H]f32;\n"
     << "var " << Wg << ": [H*I]f32;\n"
     << "var " << Wu << ": [H*I]f32;\n"
     << "var " << Wd << ": [I*Hout]f32;\n"
     << "var " << Y << ": [B*Hout]f32;\n"
     << "var gu: [B*I]f32;  // silu(X@W_gate) * (X@W_up)\n\n"
     << "var " << X << "_ptr: [*]f32 = &" << X << ";\n"
     << "var " << Wg << "_ptr: [*]f32 = &" << Wg << ";\n"
     << "var " << Wu << "_ptr: [*]f32 = &" << Wu << ";\n"
     << "var " << Wd << "_ptr: [*]f32 = &" << Wd << ";\n"
     << "var " << Y << "_ptr: [*]f32 = &" << Y << ";\n\n"
     << "fn main() void {\n"
     << "  // gate/up projections fused into the SwiGLU activation\n"
     << "  for (@range(i16, B)) |bb| {\n"
     << "    for (@range(i16, I)) |ii| {\n"
     << "      var gate: f32 = 0.0;\n"
     << "      var up:   f32 = 0.0;\n"
     << "      for (@range(i16, H)) |hh| {\n"
     << "        const xv: f32 = " << X << "[bb*H + hh];\n"
     << "        gate += xv * " << Wg << "[hh*I + ii];\n"
     << "        up   += xv * " << Wu << "[hh*I + ii];\n"
     << "      }\n"
     << "      gu[bb*I + ii] = (gate * math.sig(gate)) * up;\n"
     << "    }\n"
     << "  }\n"
     << "  // down projection\n"
     << "  for (@range(i16, B)) |bb| {\n"
     << "    for (@range(i16, Hout)) |o| {\n"
     << "      var acc: f32 = 0.0;\n"
     << "      for (@range(i16, I)) |ii| {\n"
     << "        acc += gu[bb*I + ii] * " << Wd << "[ii*Hout + o];\n"
     << "      }\n"
     << "      " << Y << "[bb*Hout + o] = acc;\n"
     << "    }\n"
     << "  }\n"
     << "  sys_mod.unblock_cmd_stream();\n}\n\n"
     << "comptime {\n"
     << "  @export_symbol(" << X << "_ptr, \"" << X << "\");\n"
     << "  @export_symbol(" << Wg << "_ptr, \"" << Wg << "\");\n"
     << "  @export_symbol(" << Wu << "_ptr, \"" << Wu << "\");\n"
     << "  @export_symbol(" << Wd << "_ptr, \"" << Wd << "\");\n"
     << "  @export_symbol(" << Y << "_ptr, \"" << Y << "\");\n"
     << "  @export_symbol(main);\n}\n";
  return out;
}

std::string buildSwigluLayoutCsl(const SwigluSpec &s) {
  std::string out;
  llvm::raw_string_ostream os(out);
  os << "// CerebrasHLO emitted layout — generated, do not edit.\n"
     << "// Source: fabric.program / fabric.rect (1x1).\n\n"
     << "const memcpy = @import_module(\"<memcpy/get_params>\", .{\n"
     << "  .width = 1,\n  .height = 1,\n});\n\n"
     << "layout {\n  @set_rectangle(1, 1);\n"
     << "  @set_tile_code(0, 0, \"pe.csl\", .{\n"
     << "    .memcpy_params = memcpy.get_params(0),\n  });\n\n"
     << "  @export_name(\"" << s.xName << "\", [*]f32, true);\n"
     << "  @export_name(\"" << s.wgName << "\", [*]f32, true);\n"
     << "  @export_name(\"" << s.wuName << "\", [*]f32, true);\n"
     << "  @export_name(\"" << s.wdName << "\", [*]f32, true);\n"
     << "  @export_name(\"" << s.yName << "\", [*]f32, true);\n"
     << "  @export_name(\"main\", fn()void);\n}\n";
  return out;
}

std::string buildSwigluManifest(const SwigluSpec &s) {
  std::string out;
  llvm::raw_string_ostream os(out);
  os << "{\n  \"arch\": \"wse3\",\n  \"kernel\": \"swiglu\",\n"
     << "  \"launch\": \"main\",\n  \"grid\": [1, 1],\n"
     << "  \"fabric_dims\": [8, 3],\n  \"fabric_offsets\": [4, 1],\n"
     << "  \"device_dtype\": \"f32\",\n  \"inputs\": [\n"
     << "    { \"name\": \"" << s.xName << "\", \"shape\": [" << s.b << ", "
     << s.h << "], \"dtype\": \"f32\" },\n"
     << "    { \"name\": \"" << s.wgName << "\", \"shape\": [" << s.h << ", "
     << s.i << "], \"dtype\": \"f32\" },\n"
     << "    { \"name\": \"" << s.wuName << "\", \"shape\": [" << s.h << ", "
     << s.i << "], \"dtype\": \"f32\" },\n"
     << "    { \"name\": \"" << s.wdName << "\", \"shape\": [" << s.i << ", "
     << s.hout << "], \"dtype\": \"f32\" }\n  ],\n  \"outputs\": [\n"
     << "    { \"name\": \"" << s.yName << "\", \"shape\": [" << s.b << ", "
     << s.hout << "], \"dtype\": \"f32\" }\n  ]\n}\n";
  return out;
}

FailureOr<EmitResult> emitSwiglu(ProgramOp program) {
  FailureOr<SwigluSpec> s = matchSwiglu(program);
  if (failed(s))
    return failure();
  EmitResult result;
  result.peCsl = buildSwigluPeCsl(*s);
  result.layoutCsl = buildSwigluLayoutCsl(*s);
  result.manifestJson = buildSwigluManifest(*s);
  result.sourcemapJson =
      std::string("{\n  \"entries\": [\n    { \"file\": \"pe.csl\", "
                  "\"line\": 1, \"fabric_op\": \"fabric.kernel\", "
                  "\"fabric_loc\": \"") +
      jsonEscape(s->kernelLoc) + "\", \"detail\": \"swiglu\" }\n  ]\n}\n";
  return result;
}

//===----------------------------------------------------------------------===//
// Composed pipeline — a multi-rectangle program (B-2, DESIGN.md §3).
//===----------------------------------------------------------------------===//

//===----------------------------------------------------------------------===//
// Composable kernel-body emitters (DESIGN.md §12.6 — the composed-CSL
// generator). Each emits a `fn` computing one kernel over named buffers,
// reusable by the composer to splice a kernel onto any PE rectangle.
//===----------------------------------------------------------------------===//

/// gemm: C = A @ B, over the program's `const M, K, N`.
/// gemm: C[M,N] = A[M,K] @ B[K,N], with the three dim bounds passed by name so
/// the same body serves stage 0 (M,K,N) and a non-first stage (rows, prevCols,
/// thisCols).
void emitGemmComputeFn(llvm::raw_ostream &os, StringRef fn, StringRef A,
                       StringRef B, StringRef C, StringRef M, StringRef K,
                       StringRef N, StringRef Bcount) {
  // C[m,:] = sum_k A[m,k] * B[k,:] — the contraction is a chain of fmac
  // ops, each a whole row of B scaled by a scalar of A (the N dimension is
  // done by the tensor engine, not a scalar loop). If `Bcount` > 1, the
  // contracted call computes B independent matmuls back-to-back, each
  // advancing the A/B/C base pointers by M*K / K*N / M*N elements. This is
  // how CerebrasStableHLO's dot_general with batching dims (e.g. Flax MHA
  // multi-head QK^T and softmax @ V) lowers — the importer canonicalizes
  // operand layouts so the batches sit in the leading flat dim.
  const bool batched = Bcount != "1";
  os << "// stage body: gemm — " << C << " = " << A << " @ " << B
     << "  (DSD fmac over the row" << (batched ? "; batched" : "") << ")\n"
     << "fn " << fn << "() void {\n";
  if (batched) {
    os << "  for (@range(i16, " << Bcount << ")) |bi| {\n"
       << "    var a_base: i16 = bi * " << M << " * " << K << ";\n"
       << "    var b_base: i16 = bi * " << K << " * " << N << ";\n"
       << "    var c_dsd = @get_dsd(mem1d_dsd, .{ .base_address = &" << C
       << ", .extent = " << N << " });\n"
       << "    c_dsd = @increment_dsd_offset(c_dsd, bi * " << M << " * "
       << N << ", f32);\n"
       << "    for (@range(i16, " << M << ")) |m| {\n"
       << "      var b_dsd = @get_dsd(mem1d_dsd, .{ .base_address = &"
       << B << ", .extent = " << N << " });\n"
       << "      b_dsd = @increment_dsd_offset(b_dsd, b_base, f32);\n"
       << "      @fmuls(c_dsd, " << A << "[a_base + m*" << K << "], b_dsd);\n"
       << "      var k: i16 = 1;\n"
       << "      while (k < " << K << ") : (k += 1) {\n"
       << "        b_dsd = @increment_dsd_offset(b_dsd, " << N << ", f32);\n"
       << "        @fmacs(c_dsd, c_dsd, b_dsd, " << A << "[a_base + m*"
       << K << " + k]);\n"
       << "      }\n"
       << "      c_dsd = @increment_dsd_offset(c_dsd, " << N << ", f32);\n"
       << "    }\n"
       << "  }\n"
       << "}\n";
    return;
  }
  os << "  var c_dsd = @get_dsd(mem1d_dsd, .{ .base_address = &" << C
     << ", .extent = " << N << " });\n"
     << "  for (@range(i16, " << M << ")) |m| {\n"
     << "    var b_dsd = @get_dsd(mem1d_dsd, .{ .base_address = &" << B
     << ", .extent = " << N << " });\n"
     << "    @fmuls(c_dsd, " << A << "[m*" << K << "], b_dsd);\n"
     << "    var k: i16 = 1;\n"
     << "    while (k < " << K << ") : (k += 1) {\n"
     << "      b_dsd = @increment_dsd_offset(b_dsd, " << N << ", f32);\n"
     << "      @fmacs(c_dsd, c_dsd, b_dsd, " << A << "[m*" << K << " + k]);\n"
     << "    }\n"
     << "    c_dsd = @increment_dsd_offset(c_dsd, " << N << ", f32);\n"
     << "  }\n"
     << "}\n";
}

/// rmsnorm: Y = rmsnorm(X, gamma), with `rows` rows of `dim` elements. The
/// per-row output rescale (Y = X * inv * gamma) is two whole-row DSD ops; the
/// sum-of-squares stays a scalar reduction.
void emitRmsNormComputeFn(llvm::raw_ostream &os, StringRef fn, StringRef X,
                          StringRef G, StringRef Y, StringRef rows,
                          StringRef dim) {
  os << "// stage body: rmsnorm — " << Y << " = rmsnorm(" << X << ", " << G
     << ")  (DSD rescale)\n"
     << "fn " << fn << "() void {\n"
     << "  var x_dsd = @get_dsd(mem1d_dsd, .{ .base_address = &" << X
     << ", .extent = " << dim << " });\n"
     << "  var y_dsd = @get_dsd(mem1d_dsd, .{ .base_address = &" << Y
     << ", .extent = " << dim << " });\n"
     << "  const g_dsd = @get_dsd(mem1d_dsd, .{ .base_address = &" << G
     << ", .extent = " << dim << " });\n"
     << "  for (@range(i16, " << rows << ")) |r| {\n"
     << "    var ss: f32 = 0.0;\n"
     << "    for (@range(i16, " << dim << ")) |d| {\n"
     << "      const x: f32 = " << X << "[r*" << dim << " + d];\n"
     << "      ss += x * x;\n"
     << "    }\n"
     << "    const inv: f32 = math.invsqrt_f32(ss / @as(f32, " << dim
     << ") + eps);\n"
     << "    @fmuls(y_dsd, inv, x_dsd);   // Y[r,:] = inv * X[r,:]\n"
     << "    @fmuls(y_dsd, y_dsd, g_dsd); // Y[r,:] *= gamma\n"
     << "    x_dsd = @increment_dsd_offset(x_dsd, " << dim << ", f32);\n"
     << "    y_dsd = @increment_dsd_offset(y_dsd, " << dim << ", f32);\n"
     << "  }\n"
     << "}\n";
}

/// layernorm: Y[r,:] = (X[r,:] - mean) / sqrt(var + eps) * gamma + beta.
/// Same per-row scalar reduction structure as rmsnorm but tracks mean and
/// variance, then rescales using gamma and shifts by beta.
void emitLayerNormComputeFn(llvm::raw_ostream &os, StringRef fn, StringRef X,
                            StringRef G, StringRef B, StringRef Y,
                            StringRef rows, StringRef dim) {
  os << "// stage body: layernorm — " << Y << " = layernorm(" << X << ", "
     << G << ", " << B << ")\n"
     << "fn " << fn << "() void {\n"
     << "  const invD: f32 = 1.0 / @as(f32, " << dim << ");\n"
     << "  for (@range(i16, " << rows << ")) |r| {\n"
     << "    var mean: f32 = 0.0;\n"
     << "    for (@range(i16, " << dim << ")) |d| {\n"
     << "      mean += " << X << "[r*" << dim << " + d];\n"
     << "    }\n"
     << "    mean *= invD;\n"
     << "    var varr: f32 = 0.0;\n"
     << "    for (@range(i16, " << dim << ")) |d| {\n"
     << "      const c: f32 = " << X << "[r*" << dim << " + d] - mean;\n"
     << "      varr += c * c;\n"
     << "    }\n"
     << "    const inv: f32 = math.invsqrt_f32(varr * invD + eps);\n"
     << "    for (@range(i16, " << dim << ")) |d| {\n"
     << "      " << Y << "[r*" << dim << " + d] = (" << X << "[r*" << dim
     << " + d] - mean) * inv * " << G << "[d] + " << B << "[d];\n"
     << "    }\n"
     << "  }\n"
     << "}\n";
}

/// attention: O[Tq,D] = softmax(Q Kᵀ / √D) V, with the dim bounds and the
/// `[Tk]` softmax scratch passed by name. Per query row, the QKᵀ scores and
/// the P·V product are whole-vector DSD fmac chains; the row max and the
/// softmax (exp via 1/sig(-y)-1 — CSL <math> has no exp) stay scalar.
void emitAttentionComputeFn(llvm::raw_ostream &os, StringRef fn, StringRef Q,
                            StringRef K, StringRef V, StringRef O,
                            StringRef Tq, StringRef Tk, StringRef D,
                            StringRef Srow, StringRef scaleExpr, bool causal) {
  std::string scaleInit = scaleExpr.empty()
                              ? ("math.invsqrt_f32(@as(f32, " + D.str() + "))")
                              : scaleExpr.str();
  os << "// stage body: attention — " << O << " = softmax(scale·" << Q << " "
     << K << "ᵀ) " << V << "  (DSD scores + PV)\n"
     << "fn " << fn << "() void {\n"
     << "  var scale: f32 = " << scaleInit << ";\n"
     << "  var s_dsd = @get_dsd(mem1d_dsd, .{ .base_address = &" << Srow
     << ", .extent = " << Tk << " });\n"
     << "  var o_dsd = @get_dsd(mem1d_dsd, .{ .base_address = &" << O
     << ", .extent = " << D << " });\n"
     << "  for (@range(i16, " << Tq << ")) |q| {\n"
     << "    var kcol = @get_dsd(mem1d_dsd, .{ .base_address = &" << K
     << ", .extent = " << Tk << ", .stride = " << D << " });\n"
     << "    @fmuls(s_dsd, " << Q << "[q*" << D << "], kcol);\n"
     << "    var d: i16 = 1;\n"
     << "    while (d < " << D << ") : (d += 1) {\n"
     << "      kcol = @increment_dsd_offset(kcol, 1, f32);\n"
     << "      @fmacs(s_dsd, s_dsd, kcol, " << Q << "[q*" << D << " + d]);\n"
     << "    }\n"
     << "    @fmuls(s_dsd, scale, s_dsd);\n"
     << (causal ? "    for (@range(i16, " + Tk.str() +
                      ")) |t| { if (t > q) { " + Srow.str() +
                      "[t] = -3.0e38; } }  // causal mask\n"
                : "")
     << "    var maxv: f32 = -3.0e38;\n"
     << "    for (@range(i16, " << Tk << ")) |t| {\n"
     << "      if (" << Srow << "[t] > maxv) { maxv = " << Srow << "[t]; }\n"
     << "    }\n"
     << "    var denom: f32 = 0.0;\n"
     << "    for (@range(i16, " << Tk << ")) |t| {\n"
     << "      const e: f32 = 1.0 / math.sig(-(" << Srow
     << "[t] - maxv)) - 1.0;\n"
     << "      " << Srow << "[t] = e;\n"
     << "      denom += e;\n"
     << "    }\n"
     << "    var vrow = @get_dsd(mem1d_dsd, .{ .base_address = &" << V
     << ", .extent = " << D << " });\n"
     << "    @fmuls(o_dsd, " << Srow << "[0], vrow);\n"
     << "    var t: i16 = 1;\n"
     << "    while (t < " << Tk << ") : (t += 1) {\n"
     << "      vrow = @increment_dsd_offset(vrow, " << D << ", f32);\n"
     << "      @fmacs(o_dsd, o_dsd, vrow, " << Srow << "[t]);\n"
     << "    }\n"
     << "    const invden: f32 = 1.0 / denom;\n"
     << "    @fmuls(o_dsd, invden, o_dsd);\n"
     << "    o_dsd = @increment_dsd_offset(o_dsd, " << D << ", f32);\n"
     << "  }\n"
     << "}\n";
}

/// add: O[rows,cols] = X + Y, elementwise — the join body of a fan-in. One
/// whole-buffer DSD add.
void emitAddComputeFn(llvm::raw_ostream &os, StringRef fn, StringRef X,
                      StringRef Y, StringRef O, StringRef rows,
                      StringRef cols) {
  os << "// stage body: add — " << O << " = " << X << " + " << Y
     << "  (DSD)\n"
     << "fn " << fn << "() void {\n"
     << "  const x_dsd = @get_dsd(mem1d_dsd, .{ .base_address = &" << X
     << ", .extent = " << rows << "*" << cols << " });\n"
     << "  const y_dsd = @get_dsd(mem1d_dsd, .{ .base_address = &" << Y
     << ", .extent = " << rows << "*" << cols << " });\n"
     << "  const o_dsd = @get_dsd(mem1d_dsd, .{ .base_address = &" << O
     << ", .extent = " << rows << "*" << cols << " });\n"
     << "  @fadds(o_dsd, x_dsd, y_dsd);\n"
     << "}\n";
}

/// relu_grad: O = (Z > 0) ? G : 0 — the backward of relu through the
/// upstream cotangent G. Z is the pre-relu activation; the matcher
/// guarantees both shapes match O's element count. Per-element scalar
/// pass (no whole-vector form for the comparison).
void emitReluGradComputeFn(llvm::raw_ostream &os, StringRef fn,
                           StringRef Z, StringRef G, StringRef O,
                           StringRef rows, StringRef cols) {
  os << "// stage body: relu_grad — " << O << " = (" << Z << " > 0) ? "
     << G << " : 0\n"
     << "fn " << fn << "() void {\n"
     << "  for (@range(i16, " << rows << "*" << cols << ")) |i| {\n"
     << "    " << O << "[i] = if (" << Z << "[i] > 0.0) " << G << "[i] else 0.0;\n"
     << "  }\n"
     << "}\n";
}

/// gelu: Y[rows,cols] = gelu(X), elementwise. CSL <math> has `sig` but no
/// `exp`/`tanh`, so this uses the sigmoid approximation gelu(x) = x·σ(1.702·x)
/// — a per-element scalar pass (no whole-vector form for σ).
void emitGeluComputeFn(llvm::raw_ostream &os, StringRef fn, StringRef X,
                       StringRef Y, StringRef rows, StringRef cols) {
  os << "// stage body: gelu — " << Y << " = gelu(" << X
     << ")  [x*sig(1.702x)]\n"
     << "fn " << fn << "() void {\n"
     << "  for (@range(i16, " << rows << "*" << cols << ")) |i| {\n"
     << "    const x: f32 = " << X << "[i];\n"
     << "    " << Y << "[i] = x * math.sig(1.702 * x);\n"
     << "  }\n"
     << "}\n";
}

/// elementwise: O[rows,cols] = X <op> Y, for `op` in sub/mul/div — the binary
/// `xern.elementwise` ops that are not a plain add (add reuses @add's DSD
/// form). A per-element scalar pass; both operands share every index.
void emitElementwiseComputeFn(llvm::raw_ostream &os, StringRef fn, StringRef X,
                              StringRef Y, StringRef O, StringRef op,
                              StringRef rows, StringRef cols) {
  StringRef sym = op == "sub" ? "-" : op == "mul" ? "*" : "/";
  os << "// stage body: elementwise " << op << " — " << O << " = " << X << " "
     << sym << " " << Y << "\n"
     << "fn " << fn << "() void {\n"
     << "  for (@range(i16, " << rows << "*" << cols << ")) |i| {\n"
     << "    " << O << "[i] = " << X << "[i] " << sym << " " << Y << "[i];\n"
     << "  }\n"
     << "}\n";
}

/// softmax: O[rows,cols] = softmax(X) row-wise over the trailing dimension —
/// the shape-preserving `xern.reduce` kind. Max-shifted for stability; CSL
/// <math> has no `exp`, so exp(z) = 1/sig(-z) - 1 (the form used by the
/// attention kernel's score normalisation).
void emitSoftmaxComputeFn(llvm::raw_ostream &os, StringRef fn, StringRef X,
                          StringRef O, StringRef rows, StringRef cols) {
  os << "// stage body: softmax — " << O << " = softmax(" << X
     << ") row-wise over " << cols << "\n"
     << "fn " << fn << "() void {\n"
     << "  for (@range(i16, " << rows << ")) |r| {\n"
     << "    const base: i16 = r * " << cols << ";\n"
     << "    var maxv: f32 = " << X << "[base];\n"
     << "    for (@range(i16, " << cols << ")) |c| {\n"
     << "      const v: f32 = " << X << "[base + c];\n"
     << "      if (v > maxv) { maxv = v; }\n"
     << "    }\n"
     << "    var denom: f32 = 0.0;\n"
     << "    for (@range(i16, " << cols << ")) |c| {\n"
     << "      const e: f32 = 1.0 / math.sig(maxv - " << X
     << "[base + c]) - 1.0;\n"
     << "      " << O << "[base + c] = e;\n"
     << "      denom += e;\n"
     << "    }\n"
     << "    const invden: f32 = 1.0 / denom;\n"
     << "    for (@range(i16, " << cols << ")) |c| {\n"
     << "      " << O << "[base + c] = " << O << "[base + c] * invden;\n"
     << "    }\n"
     << "  }\n"
     << "}\n";
}

/// log_softmax: per-row log_softmax — out[r, c] = x[r, c] - max[r]
///   - log(sum_c exp(x[r, c] - max[r])). Same row-wise reductions as
/// softmax; the final divide-by-sum becomes subtract-log-sum.
void emitLogSoftmaxComputeFn(llvm::raw_ostream &os, StringRef fn,
                             StringRef X, StringRef O, StringRef rows,
                             StringRef cols) {
  os << "// stage body: log_softmax — " << O << " = log_softmax(" << X
     << ") row-wise over " << cols << "\n"
     << "fn " << fn << "() void {\n"
     << "  for (@range(i16, " << rows << ")) |r| {\n"
     << "    const base: i16 = r * " << cols << ";\n"
     << "    var maxv: f32 = " << X << "[base];\n"
     << "    for (@range(i16, " << cols << ")) |c| {\n"
     << "      const v: f32 = " << X << "[base + c];\n"
     << "      if (v > maxv) { maxv = v; }\n"
     << "    }\n"
     << "    var sumexp: f32 = 0.0;\n"
     << "    for (@range(i16, " << cols << ")) |c| {\n"
     << "      sumexp += 1.0 / math.sig(maxv - " << X
     << "[base + c]) - 1.0;\n"
     << "    }\n"
     << "    const lse: f32 = maxv + math.log_f32(sumexp);\n"
     << "    for (@range(i16, " << cols << ")) |c| {\n"
     << "      " << O << "[base + c] = " << X << "[base + c] - lse;\n"
     << "    }\n"
     << "  }\n"
     << "}\n";
}

/// reshape: O = X — a `xern.reshape` is a pure relabel; row-major element
/// order is unchanged, so the kernel is a flat buffer copy of `count`
/// elements (input and result element counts are equal).
void emitReshapeComputeFn(llvm::raw_ostream &os, StringRef fn, StringRef X,
                          StringRef O, StringRef count) {
  os << "// stage body: reshape — " << O << " = " << X << "  (flat copy)\n"
     << "fn " << fn << "() void {\n"
     << "  const x_dsd = @get_dsd(mem1d_dsd, .{ .base_address = &" << X
     << ", .extent = " << count << " });\n"
     << "  const o_dsd = @get_dsd(mem1d_dsd, .{ .base_address = &" << O
     << ", .extent = " << count << " });\n"
     << "  @fmovs(o_dsd, x_dsd);\n"
     << "}\n";
}

/// transpose: O = permute(X) — an N-D transpose. The kernel walks the
/// result's coordinates with a rank-deep loop nest and re-strides into the
/// row-major input: output axis d corresponds to input axis perm[d], so
/// out_flat = Σ oₐ·ostrideₐ and in_flat = Σ oₐ·istride[perm[d]].
void emitTransposeComputeFn(llvm::raw_ostream &os, StringRef fn, StringRef X,
                            StringRef O, ArrayRef<int64_t> inShape,
                            ArrayRef<int64_t> perm) {
  unsigned n = inShape.size();
  SmallVector<int64_t> so(n), istride(n), ostride(n);
  for (unsigned d = 0; d < n; ++d)
    so[d] = inShape[perm[d]];
  istride[n - 1] = ostride[n - 1] = 1;
  for (int d = (int)n - 2; d >= 0; --d) {
    istride[d] = istride[d + 1] * inShape[d + 1];
    ostride[d] = ostride[d + 1] * so[d + 1];
  }
  // a flat index Σ oₐ·strideₐ over the loop variables o0..o{n-1}.
  auto flat = [&](ArrayRef<int64_t> str) {
    std::string s;
    for (unsigned d = 0; d < n; ++d) {
      int64_t coeff = str[d];
      if (d)
        s += " + ";
      s += "o" + std::to_string(d);
      if (coeff != 1)
        s += "*" + std::to_string(coeff);
    }
    return s;
  };
  // the input coefficient for output loop var o_d is istride[perm[d]].
  SmallVector<int64_t> instr(n);
  for (unsigned d = 0; d < n; ++d)
    instr[d] = istride[perm[d]];
  os << "// stage body: transpose — " << O << " = permute(" << X << ")  rank "
     << n << "\n"
     << "fn " << fn << "() void {\n";
  std::string ind = "  ";
  for (unsigned d = 0; d < n; ++d) {
    os << ind << "for (@range(i16, " << so[d] << ")) |o" << d << "| {\n";
    ind += "  ";
  }
  os << ind << O << "[" << flat(ostride) << "] = " << X << "["
     << flat(instr) << "];\n";
  for (unsigned d = 0; d < n; ++d) {
    ind.resize(ind.size() - 2);
    os << ind << "}\n";
  }
  os << "}\n";
}

/// broadcast: O = X tiled — a `xern.broadcast` adding leading axes. The
/// input's indices are the trailing suffix of the result's, so the flat
/// buffer tiles: O[i] = X[i % inCount].
void emitBroadcastComputeFn(llvm::raw_ostream &os, StringRef fn, StringRef X,
                            StringRef O, int64_t inCount, int64_t outCount,
                            int64_t mode) {
  // mode 0 (leading new axes): the buffer tiles, O[i] = X[i % inCount].
  // mode 1 (trailing new axes): each element repeats, O[i] = X[i / repeat].
  std::string idx = mode == 0
                        ? "i % " + std::to_string(inCount)
                        : "i / " + std::to_string(outCount / inCount);
  os << "// stage body: broadcast — " << O << " = " << X << " "
     << (mode == 0 ? "tiled" : "repeated") << " to " << outCount << "\n"
     << "fn " << fn << "() void {\n"
     << "  for (@range(i16, " << outCount << ")) |i| {\n"
     << "    " << O << "[i] = " << X << "[" << idx << "];\n"
     << "  }\n"
     << "}\n";
}

/// reduce: O[r] = REDUCE over the trailing dimension — a rank-reducing
/// `xern.reduce` (sum/mean/max/min). One scalar per row of the [rows,cols]
/// input; the result is a `[rows,1]` column.
void emitReduceComputeFn(llvm::raw_ostream &os, StringRef fn, StringRef X,
                         StringRef O, StringRef kind, int64_t rows,
                         int64_t cols) {
  os << "// stage body: reduce " << kind << " — " << O << "[r] = " << kind
     << " over " << cols << " cols\n"
     << "fn " << fn << "() void {\n"
     << "  for (@range(i16, " << rows << ")) |r| {\n"
     << "    const base: i16 = r * " << cols << ";\n"
     << "    var acc: f32 = " << X << "[base];\n"
     << "    var c: i16 = 1;\n"
     << "    while (c < " << cols << ") : (c += 1) {\n"
     << "      const v: f32 = " << X << "[base + c];\n";
  if (kind == "max")
    os << "      if (v > acc) { acc = v; }\n";
  else if (kind == "min")
    os << "      if (v < acc) { acc = v; }\n";
  else
    os << "      acc += v;\n"; // sum / mean
  os << "    }\n"
     << "    " << O << "[r] = acc"
     << (kind == "mean" ? " / " + std::to_string(cols) + ".0" : "") << ";\n"
     << "  }\n"
     << "}\n";
}

/// activation: O = act(X), elementwise — the parametrised `xern.unary`
/// kernel. CSL <math> has `sig` and `invsqrt_f32` but no `exp`/`tanh`, so
/// those use the sigmoid identities exp(z)=1/sig(-z)-1, tanh(z)=2·sig(2z)-1.
/// `scalar` is the baked constant for scalar_* kinds (ignored otherwise).
void emitUnaryComputeFn(llvm::raw_ostream &os, StringRef fn, StringRef X,
                        StringRef O, StringRef kind, StringRef count,
                        float scalar = 0.0f) {
  // the per-element expression for `kind`, in terms of `x`.
  std::string expr;
  auto fmt = [&](float f) {
    std::string s;
    llvm::raw_string_ostream o(s);
    o << llvm::format("%.9e", f);
    o.flush();
    return s;
  };
  if (kind == "relu")
    expr = "if (x > 0.0) x else 0.0";
  else if (kind == "elu")
    // JAX elu (alpha=1): x>0 ? x : exp(x)-1. exp(x) = 1/sig(-x) - 1,
    // so exp(x)-1 = 1/sig(-x) - 2.
    expr = "if (x > 0.0) x else 1.0 / math.sig(-x) - 2.0";
  else if (kind == "leaky_relu")
    // x >= 0 ? x : slope * x.
    expr = "if (x >= 0.0) x else " + fmt(scalar) + " * x";
  else if (kind == "log")
    expr = "math.log_f32(x)";
  else if (kind == "softplus")
    // softplus(x) = max(x, 0) + log(1 + exp(-|x|)). The log argument
    // is always in (1, 2]. exp(y) is computed via the math.sig
    // identity since CSL's <math> doesn't expose exp_f32 to the
    // composer alias (only log_f32 / sig / sqrt / invsqrt).
    expr = "(if (x > 0.0) x else 0.0) + "
           "math.log_f32(1.0 + (1.0 / math.sig(if (x < 0.0) -x else x) - 1.0))";
  else if (kind == "log_sigmoid")
    // log(sig(x)) = min(0, x) - log(1 + exp(-|x|)). Same shape as
    // softplus with sign flipped.
    expr = "(if (x < 0.0) x else 0.0) - "
           "math.log_f32(1.0 + (1.0 / math.sig(if (x < 0.0) -x else x) - 1.0))";
  else if (kind == "silu" || kind == "swish")
    expr = "x * math.sig(x)";
  else if (kind == "sigmoid" || kind == "logistic")
    expr = "math.sig(x)";
  else if (kind == "tanh")
    expr = "2.0 * math.sig(2.0 * x) - 1.0";
  else if (kind == "exp")
    expr = "1.0 / math.sig(-x) - 1.0";
  else if (kind == "neg")
    expr = "-x";
  else if (kind == "abs")
    expr = "if (x < 0.0) -x else x";
  else if (kind == "rsqrt")
    expr = "math.invsqrt_f32(x)";
  else if (kind == "sign")
    expr = "if (x > 0.0) 1.0 else if (x < 0.0) -1.0 else 0.0";
  else if (kind == "sqrt")
    expr = "1.0 / math.invsqrt_f32(x)";
  // scalar_* kinds — bake the constant into the expression.
  else if (kind == "scalar_add")     expr = "x + " + fmt(scalar);
  else if (kind == "scalar_mul")     expr = "x * " + fmt(scalar);
  else if (kind == "scalar_sub_rhs") expr = "x - " + fmt(scalar);
  else if (kind == "scalar_sub_lhs") expr = fmt(scalar) + " - x";
  else if (kind == "scalar_div_rhs") expr = "x / " + fmt(scalar);
  else if (kind == "scalar_div_lhs") expr = fmt(scalar) + " / x";
  else if (kind == "scalar_max")
    expr = "if (x > " + fmt(scalar) + ") x else " + fmt(scalar);
  else if (kind == "scalar_min")
    expr = "if (x < " + fmt(scalar) + ") x else " + fmt(scalar);
  else // fall through: 1/rsqrt(x); rsqrt(0)=+inf so sqrt(0)=0 falls out cleanly
    expr = "1.0 / math.invsqrt_f32(x)";
  os << "// stage body: " << kind << " — " << O << " = " << kind << "(" << X
     << ")  elementwise\n"
     << "fn " << fn << "() void {\n"
     << "  for (@range(i16, " << count << ")) |i| {\n"
     << "    const x: f32 = " << X << "[i];\n"
     << "    " << O << "[i] = " << expr << ";\n"
     << "  }\n"
     << "}\n";
}

/// rope: O = rotate_half(X, cos, sin) — rotary positional encoding. The
/// trailing (head) dimension D is split in half; for d < D/2
///   O[d]       = X[d]*cos[d]       - X[d+D/2]*sin[d]
///   O[d+D/2]   = X[d+D/2]*cos[d+D/2] + X[d]*sin[d+D/2]
/// cos/sin are per-position tables the same [rows,D] shape as the input.
void emitRopeComputeFn(llvm::raw_ostream &os, StringRef fn, StringRef X,
                       StringRef Cos, StringRef Sin, StringRef O,
                       StringRef rows, StringRef cols) {
  os << "// stage body: rope — " << O << " = rotate_half(" << X << ", " << Cos
     << ", " << Sin << ")\n"
     << "fn " << fn << "() void {\n"
     << "  const half: i16 = " << cols << " / 2;\n"
     << "  for (@range(i16, " << rows << ")) |r| {\n"
     << "    const base: i16 = r * " << cols << ";\n"
     << "    for (@range(i16, half)) |d| {\n"
     << "      const lo: i16 = base + d;\n"
     << "      const hi: i16 = base + d + half;\n"
     << "      const a: f32 = " << X << "[lo];\n"
     << "      const b: f32 = " << X << "[hi];\n"
     << "      " << O << "[lo] = a * " << Cos << "[lo] - b * " << Sin
     << "[lo];\n"
     << "      " << O << "[hi] = b * " << Cos << "[hi] + a * " << Sin
     << "[hi];\n"
     << "    }\n"
     << "  }\n"
     << "}\n";
}

/// slice: O = X[r0:r0+outRows*rs:rs, c0:c0+outCols*cs:cs] — a strided
/// window on the 2-D collapsed [_,inCols] view of the input.
void emitSliceComputeFn(llvm::raw_ostream &os, StringRef fn, StringRef X,
                        StringRef O, int64_t r0, int64_t rs, int64_t c0,
                        int64_t cs, int64_t inCols, int64_t outRows,
                        int64_t outCols) {
  os << "// stage body: slice — " << O << " = " << X << "[" << r0 << "::"
     << rs << ", " << c0 << "::" << cs << "]\n"
     << "fn " << fn << "() void {\n"
     << "  for (@range(i16, " << outRows << ")) |r| {\n"
     << "    const ir: i16 = " << r0 << " + r * " << rs << ";\n"
     << "    for (@range(i16, " << outCols << ")) |c| {\n"
     << "      " << O << "[r*" << outCols << " + c] = " << X << "[ir*"
     << inCols << " + " << c0 << " + c*" << cs << "];\n"
     << "    }\n"
     << "  }\n"
     << "}\n";
}

/// concat: O joins its inputs along the collapsed row axis (axis 0 — a flat
/// buffer stack) or the column axis (axis 1 — a per-row interleave).
void emitConcatComputeFn(llvm::raw_ostream &os, StringRef fn,
                         ArrayRef<std::string> ins, ArrayRef<int64_t> inR,
                         ArrayRef<int64_t> inC, int64_t axis, StringRef O,
                         int64_t outRows, int64_t outCols) {
  os << "// stage body: concat — " << O << " = join("
     << (axis == 0 ? "rows" : "cols") << ") of " << ins.size()
     << " inputs\n"
     << "fn " << fn << "() void {\n";
  if (axis == 0) {
    int64_t off = 0;
    for (size_t k = 0; k < ins.size(); ++k) {
      int64_t count = inR[k] * inC[k];
      os << "  for (@range(i16, " << count << ")) |i| { " << O << "[" << off
         << " + i] = " << ins[k] << "[i]; }\n";
      off += count;
    }
  } else {
    os << "  for (@range(i16, " << outRows << ")) |r| {\n";
    int64_t cbase = 0;
    for (size_t k = 0; k < ins.size(); ++k) {
      os << "    for (@range(i16, " << inC[k] << ")) |c| { " << O << "[r*"
         << outCols << " + " << cbase << " + c] = " << ins[k] << "[r*"
         << inC[k] << " + c]; }\n";
      cbase += inC[k];
    }
    os << "  }\n";
  }
  os << "}\n";
}

/// gather: O[t,:] = Table[Ids[t],:] — the embedding-lookup pattern. Ids
/// are host-supplied as f32 (small integers, exact); the kernel truncates
/// each to a table row index. Table is the replicated [V,cols] embedding.
void emitGatherComputeFn(llvm::raw_ostream &os, StringRef fn, StringRef Table,
                         StringRef Ids, StringRef O, StringRef rows,
                         StringRef cols) {
  os << "// stage body: gather — " << O << "[t,:] = " << Table << "["
     << Ids << "[t],:]\n"
     << "fn " << fn << "() void {\n"
     << "  for (@range(i16, " << rows << ")) |t| {\n"
     << "    const row: i16 = @as(i16, " << Ids << "[t]);\n"
     << "    for (@range(i16, " << cols << ")) |c| {\n"
     << "      " << O << "[t*" << cols << " + c] = " << Table << "[row*"
     << cols << " + c];\n"
     << "    }\n"
     << "  }\n"
     << "}\n";
}

/// scatter: O = Operand with whole rows overwritten — O[Ids[t],:] =
/// Updates[t,:]. The mirror of the gather: the base [rows,cols] is copied,
/// then the updRows update rows are written at their indexed positions.
/// Ids are host-supplied as f32; the kernel truncates each to a row index.
void emitScatterComputeFn(llvm::raw_ostream &os, StringRef fn,
                          StringRef Operand, StringRef Ids, StringRef Updates,
                          StringRef O, StringRef rows, StringRef cols,
                          StringRef updRows) {
  os << "// stage body: scatter — " << O << " = " << Operand << ", then "
     << O << "[" << Ids << "[t],:] = " << Updates << "[t,:]\n"
     << "fn " << fn << "() void {\n"
     << "  const base = @get_dsd(mem1d_dsd, .{ .base_address = &" << Operand
     << ", .extent = " << rows << "*" << cols << " });\n"
     << "  const dst = @get_dsd(mem1d_dsd, .{ .base_address = &" << O
     << ", .extent = " << rows << "*" << cols << " });\n"
     << "  @fmovs(dst, base);\n"
     << "  for (@range(i16, " << updRows << ")) |t| {\n"
     << "    const row: i16 = @as(i16, " << Ids << "[t]);\n"
     << "    for (@range(i16, " << cols << ")) |c| {\n"
     << "      " << O << "[row*" << cols << " + c] = " << Updates << "[t*"
     << cols << " + c];\n"
     << "    }\n"
     << "  }\n"
     << "}\n";
}

/// select: O[i] = P[i] != 0 ? A[i] : B[i] — ternary elementwise. The
/// predicate is carried as f32 (0 = false, non-zero = true), matching how
/// the dist buffers are typed for the f32-only device.
void emitSelectComputeFn(llvm::raw_ostream &os, StringRef fn, StringRef P,
                         StringRef A, StringRef B, StringRef O,
                         StringRef count) {
  os << "// stage body: select — " << O << " = (" << P << " != 0) ? " << A
     << " : " << B << "\n"
     << "fn " << fn << "() void {\n"
     << "  for (@range(i16, " << count << ")) |i| {\n"
     << "    " << O << "[i] = if (" << P << "[i] != 0.0) " << A << "[i] else "
     << B << "[i];\n"
     << "  }\n"
     << "}\n";
}

/// clamp: O[i] = max(Lo[i], min(X[i], Hi[i])) — ternary elementwise.
void emitClampComputeFn(llvm::raw_ostream &os, StringRef fn, StringRef Lo,
                        StringRef X, StringRef Hi, StringRef O,
                        StringRef count) {
  os << "// stage body: clamp — " << O << " = max(" << Lo << ", min(" << X
     << ", " << Hi << "))\n"
     << "fn " << fn << "() void {\n"
     << "  for (@range(i16, " << count << ")) |i| {\n"
     << "    var v: f32 = " << X << "[i];\n"
     << "    const hi: f32 = " << Hi << "[i];\n"
     << "    const lo: f32 = " << Lo << "[i];\n"
     << "    if (v > hi) { v = hi; }\n"
     << "    if (v < lo) { v = lo; }\n"
     << "    " << O << "[i] = v;\n"
     << "  }\n"
     << "}\n";
}

/// pad: O is the [outRows,outCols] result with `padVal` filling the border
/// and the input [inRows,inCols] copied at offset (rowLo, colLo). Only the
/// leading and trailing dims are padded; interior dims pass through (the
/// 2-D collapse view).
void emitPadComputeFn(llvm::raw_ostream &os, StringRef fn, StringRef X,
                      StringRef O, int64_t inRows, int64_t inCols,
                      int64_t outRows, int64_t outCols, int64_t rowLo,
                      int64_t colLo, float padVal) {
  std::string lit = std::to_string(padVal);
  if (lit.find('.') == std::string::npos)
    lit += ".0";
  os << "// stage body: pad — " << O << " = pad(" << X << ", value=" << lit
     << ", lo=[" << rowLo << "," << colLo << "])\n"
     << "fn " << fn << "() void {\n"
     << "  for (@range(i16, " << outRows * outCols << ")) |i| { " << O
     << "[i] = " << lit << "; }\n"
     << "  for (@range(i16, " << inRows << ")) |r| {\n"
     << "    for (@range(i16, " << inCols << ")) |c| {\n"
     << "      " << O << "[(r+" << rowLo << ")*" << outCols << " + (c+"
     << colLo << ")] = " << X << "[r*" << inCols << " + c];\n"
     << "    }\n"
     << "  }\n"
     << "}\n";
}

/// reverse: O = reverse(X) along the flagged dimensions. The kernel walks
/// the result's coordinates with a rank-deep loop nest and reflects each
/// flipped axis: in_index[d] = flip[d] ? (shape[d] - 1 - o[d]) : o[d].
void emitReverseComputeFn(llvm::raw_ostream &os, StringRef fn, StringRef X,
                          StringRef O, ArrayRef<int64_t> inShape,
                          ArrayRef<int64_t> flip) {
  unsigned n = inShape.size();
  SmallVector<int64_t> stride(n, 1);
  for (int d = (int)n - 2; d >= 0; --d)
    stride[d] = stride[d + 1] * inShape[d + 1];
  os << "// stage body: reverse — " << O << " = reverse(" << X
     << ") along [";
  for (unsigned d = 0; d < n; ++d) {
    if (d)
      os << ",";
    os << (flip[d] ? "1" : "0");
  }
  os << "]\n"
     << "fn " << fn << "() void {\n";
  std::string ind = "  ";
  for (unsigned d = 0; d < n; ++d) {
    os << ind << "for (@range(i16, " << inShape[d] << ")) |o" << d << "| {\n";
    ind += "  ";
  }
  auto flat = [&](bool reflect) {
    std::string s;
    for (unsigned d = 0; d < n; ++d) {
      if (d)
        s += " + ";
      std::string ix = "o" + std::to_string(d);
      if (reflect && flip[d])
        ix = "(" + std::to_string(inShape[d] - 1) + " - o" +
             std::to_string(d) + ")";
      if (stride[d] != 1)
        s += ix + "*" + std::to_string(stride[d]);
      else
        s += ix;
    }
    return s;
  };
  os << ind << O << "[" << flat(/*reflect=*/false) << "] = " << X << "["
     << flat(/*reflect=*/true) << "];\n";
  for (unsigned d = 0; d < n; ++d) {
    ind.resize(ind.size() - 2);
    os << ind << "}\n";
  }
  os << "}\n";
}

/// one_hot: O[i, c] = (c == Labels[i]) ? 1.0 : 0.0 — labels are f32 (small
/// integers, exact in f32); the kernel truncates each to a class index and
/// writes a one-hot row.
void emitOneHotComputeFn(llvm::raw_ostream &os, StringRef fn, StringRef Labels,
                         StringRef O, int64_t labelsCount, int64_t numClasses) {
  int64_t total = labelsCount * numClasses;
  os << "// stage body: one_hot — " << O << "[i,c] = (c == " << Labels
     << "[i]) ? 1.0 : 0.0  (" << labelsCount << " labels, " << numClasses
     << " classes)\n"
     << "fn " << fn << "() void {\n"
     << "  for (@range(i16, " << total << ")) |i| { " << O << "[i] = 0.0; }\n"
     << "  for (@range(i16, " << labelsCount << ")) |i| {\n"
     << "    const c: i16 = @as(i16, " << Labels << "[i]);\n"
     << "    " << O << "[i*" << numClasses << " + c] = 1.0;\n"
     << "  }\n"
     << "}\n";
}

/// qks: O[q,k] = softmax_k(scale · Σ_d Q[q,d] · K[k,d]) — the first half of
/// attention (QK^T + softmax), without the V multiply. Used as a fused
/// primitive in some xat decompositions.
void emitQksComputeFn(llvm::raw_ostream &os, StringRef fn, StringRef Q,
                      StringRef K, StringRef O, int64_t Tq, int64_t Tk,
                      int64_t D, StringRef scaleExpr) {
  std::string scaleInit = scaleExpr.empty()
                              ? ("math.invsqrt_f32(@as(f32, " +
                                 std::to_string(D) + "))")
                              : scaleExpr.str();
  os << "// stage body: qks — " << O << " = softmax(scale·" << Q << " "
     << K << "ᵀ)  [" << Tq << "x" << Tk << "]\n"
     << "fn " << fn << "() void {\n"
     << "  var scale: f32 = " << scaleInit << ";\n"
     << "  for (@range(i16, " << Tq << ")) |q| {\n"
     << "    for (@range(i16, " << Tk << ")) |t| {\n"
     << "      var acc: f32 = 0.0;\n"
     << "      for (@range(i16, " << D << ")) |d| {\n"
     << "        acc += " << Q << "[q*" << D << " + d] * " << K << "[t*"
     << D << " + d];\n"
     << "      }\n"
     << "      " << O << "[q*" << Tk << " + t] = scale * acc;\n"
     << "    }\n"
     << "    var maxv: f32 = " << O << "[q*" << Tk << "];\n"
     << "    for (@range(i16, " << Tk << ")) |t| {\n"
     << "      if (" << O << "[q*" << Tk << " + t] > maxv) { maxv = " << O
     << "[q*" << Tk << " + t]; }\n"
     << "    }\n"
     << "    var denom: f32 = 0.0;\n"
     << "    for (@range(i16, " << Tk << ")) |t| {\n"
     << "      const e: f32 = 1.0 / math.sig(maxv - " << O << "[q*" << Tk
     << " + t]) - 1.0;\n"
     << "      " << O << "[q*" << Tk << " + t] = e;\n"
     << "      denom += e;\n"
     << "    }\n"
     << "    const invden: f32 = 1.0 / denom;\n"
     << "    for (@range(i16, " << Tk << ")) |t| {\n"
     << "      " << O << "[q*" << Tk << " + t] = " << O << "[q*" << Tk
     << " + t] * invden;\n"
     << "    }\n"
     << "  }\n"
     << "}\n";
}

/// rms_scale: O = (X * rsqrt(mean(X²) + eps) * W) * S — the rms-then-scale
/// fusion. X [rows,cols], W [cols] (per-feature gain), S [cols] (a per-
/// feature scale layered after the rms gain).
void emitRmsScaleComputeFn(llvm::raw_ostream &os, StringRef fn, StringRef X,
                           StringRef W, StringRef S, StringRef O, int64_t rows,
                           int64_t cols) {
  os << "// stage body: rms_scale — " << O << " = (rmsnorm(" << X << ", "
     << W << ")) * " << S << "\n"
     << "fn " << fn << "() void {\n"
     << "  for (@range(i16, " << rows << ")) |r| {\n"
     << "    const base: i16 = r * " << cols << ";\n"
     << "    var ss: f32 = 0.0;\n"
     << "    for (@range(i16, " << cols << ")) |c| {\n"
     << "      const x: f32 = " << X << "[base + c];\n"
     << "      ss += x * x;\n"
     << "    }\n"
     << "    const inv: f32 = math.invsqrt_f32(ss / @as(f32, " << cols
     << ") + eps);\n"
     << "    for (@range(i16, " << cols << ")) |c| {\n"
     << "      " << O << "[base + c] = " << X << "[base + c] * inv * "
     << W << "[c] * " << S << "[c];\n"
     << "    }\n"
     << "  }\n"
     << "}\n";
}

/// A composed linear pipeline: `n` stages on a 1xn PE row. Stage 0 is gemm or
/// attention; stages 1..n-1 are gemm or rmsnorm. The row count is fixed across
/// the pipeline; only the column width changes — a gemm stage re-projects it,
/// rmsnorm preserves it. This is the shape-threading model of DESIGN §12.6.
struct PipeStage {
  enum Kind { Gemm, Attention, Rmsnorm } kind;
  int64_t outCols; // this stage's output column width
};
struct PipePlan {
  int n;
  int64_t rows; // M (gemm-first) or Tq (attention-first) — the full count
  int64_t k0;   // stage-0 gemm K, or attention Tk
  int tiles = 1; // row-replication factor T: the chain runs on T PE rows,
                 // each computing rows/T rows (DESIGN.md §17.5 step 5)
  SmallVector<PipeStage> stages;
};

/// The row-dimension param name.
std::string pipeRows(const PipePlan &p) {
  return p.stages[0].kind == PipeStage::Attention ? "Tq" : "M";
}
/// The per-PE row count — the full count when untiled, rows/T when the chain
/// is replicated across a T-row tile.
int64_t pipeRowsVal(const PipePlan &p) { return p.rows / p.tiles; }
/// The param name of stage i's output-column width. A gemm stage introduces a
/// fresh `P<i>`; rmsnorm preserves the previous width's name.
std::string pipeCol(const PipePlan &p, int i) {
  if (i == 0)
    return p.stages[0].kind == PipeStage::Attention ? "D" : "N";
  if (p.stages[i].kind == PipeStage::Gemm)
    return "P" + std::to_string(i);
  return pipeCol(p, i - 1);
}
/// stage i's concrete output column count.
int64_t pipeColVal(const PipePlan &p, int i) { return p.stages[i].outCols; }
/// The host-input symbol of a non-first stage (gemm weight W<i> / rmsnorm
/// gamma G<i>).
std::string pipeHostIn(const PipePlan &p, int i) {
  return (p.stages[i].kind == PipeStage::Gemm ? "W" : "G") +
         std::to_string(i);
}
/// Emit `param <dim>: i16;` for every pipeline dimension.
void emitPipeParamDecls(llvm::raw_ostream &os, const PipePlan &p) {
  bool attn = p.stages[0].kind == PipeStage::Attention;
  os << "param " << (attn ? "Tq" : "M") << ": i16;\n"
     << "param " << (attn ? "Tk" : "K") << ": i16;\n"
     << "param " << (attn ? "D" : "N") << ": i16;\n";
  for (int i = 1; i < p.n; ++i)
    if (p.stages[i].kind == PipeStage::Gemm)
      os << "param P" << i << ": i16;\n";
}
/// The `.M = M, ...` tile-param list passed to every set_tile_code.
std::string pipeTileParams(const PipePlan &p) {
  bool attn = p.stages[0].kind == PipeStage::Attention;
  std::string s =
      attn ? ".Tq = Tq, .Tk = Tk, .D = D" : ".M = M, .K = K, .N = N";
  for (int i = 1; i < p.n; ++i)
    if (p.stages[i].kind == PipeStage::Gemm) {
      std::string pi = std::to_string(i);
      s += ", .P" + pi + " = P" + pi;
    }
  return s;
}

/// Generate the composed pipeline layout — a 1xn PE row, n-1 routed hop
/// colors, per-PE recv/send extents threaded from the stage shapes.
std::string buildComposedPipelineLayoutCsl(const PipePlan &p) {
  int n = p.n;
  std::string rows = pipeRows(p);
  bool attn = p.stages[0].kind == PipeStage::Attention;
  std::string out;
  llvm::raw_string_ostream os(out);
  int T = p.tiles;
  os << "// CerebrasHLO composed N-stage pipeline layout — generated.\n";
  if (T > 1)
    os << "// " << n << " stages on a " << n << "x" << T << " PE grid — " << T
       << " row-replicated copies, " << (n - 1) << " hop color(s) per row.\n";
  else
    os << "// " << n << " stages on a 1x" << n << " PE row, " << (n - 1)
       << " routed hop color(s).\n";
  emitPipeParamDecls(os, p);
  os << "\n";
  for (int j = 0; j < n - 1; ++j)
    os << "const c" << j << ": color = @get_color(" << j << ");\n";
  os << "\nconst memcpy = @import_module(\"<memcpy/get_params>\", "
        ".{ .width = "
     << n << ", .height = " << T << " });\n\n"
     << "layout {\n"
     << "  @set_rectangle(" << n << ", " << T << ");\n";
  std::string tile = pipeTileParams(p);
  // Stage `pe` of replicated row `r`. The colors are reused across rows —
  // each @set_color_config is per-PE, so the same hop color routes
  // independently on every row.
  for (int r = 0; r < T; ++r)
    for (int pe = 0; pe < n; ++pe) {
      int recvC = pe > 0 ? pe - 1 : 0;
      int sendC = pe < n - 1 ? pe : n - 2;
      int64_t inCols = pipeColVal(p, pe > 0 ? pe - 1 : 0);
      int64_t outCols = pipeColVal(p, pe);
      os << "  @set_tile_code(" << pe << ", " << r << ", \"pe.csl\", .{\n"
         << "    .memcpy_params = memcpy.get_params(" << pe << "),\n"
         << "    .pe_id = " << pe << ", " << tile << ",\n"
         << "    .recv_color = c" << recvC << ", .send_color = c" << sendC
         << ",\n"
         << "    .recv_extent = " << rows << " * " << inCols
         << ", .send_extent = " << rows << " * " << outCols << ",\n"
         << "  });\n";
    }
  // Each hop color is configured on its sender PE j and receiver PE j+1, on
  // every replicated row.
  for (int r = 0; r < T; ++r)
    for (int j = 0; j < n - 1; ++j) {
      os << "  @set_color_config(" << j << ", " << r << ", c" << j
         << ", .{ .routes = .{ .rx = .{ RAMP }, .tx = .{ EAST } } });\n"
         << "  @set_color_config(" << (j + 1) << ", " << r << ", c" << j
         << ", .{ .routes = .{ .rx = .{ WEST }, .tx = .{ RAMP } } });\n";
    }
  if (attn)
    os << "  @export_name(\"Q\", [*]f32, true);\n"
       << "  @export_name(\"K\", [*]f32, true);\n"
       << "  @export_name(\"V\", [*]f32, true);\n";
  else
    os << "  @export_name(\"A\", [*]f32, true);\n"
       << "  @export_name(\"B\", [*]f32, true);\n";
  for (int i = 1; i < n; ++i)
    os << "  @export_name(\"" << pipeHostIn(p, i) << "\", [*]f32, true);\n";
  os << "  @export_name(\"Y\", [*]f32, true);\n"
     << "  @export_name(\"main\", fn()void);\n"
     << "}\n";
  return out;
}

/// Generate the composed N-stage pipeline pe.csl. One pe.csl for all PEs —
/// `pe_id` selects the stage. The stage bodies are spliced from the composable
/// body emitters; the streamed intermediate is re-shaped per stage (Cin holds
/// the received [rows x inCols], Cout the produced [rows x outCols]).
std::string buildComposedPipelinePeCsl(const PipePlan &p) {
  int n = p.n;
  bool attn = p.stages[0].kind == PipeStage::Attention;
  std::string rows = pipeRows(p);
  // The intermediate buffers are sized to the widest stage.
  int64_t maxCols = 0;
  for (int i = 0; i < n; ++i)
    if (pipeColVal(p, i) > maxCols)
      maxCols = pipeColVal(p, i);

  std::string out;
  llvm::raw_string_ostream os(out);
  os << "// CerebrasHLO composed N-stage pipeline — generated, do not edit.\n"
     << "// stage 0 (PE 0): " << (attn ? "attention" : "gemm")
     << ";  stages 1.." << (n - 1) << ": gemm/rmsnorm.\n"
     << "// Each stage's result streams across the fabric to the next; the\n"
     << "// intermediates never return to the host (DESIGN.md §3, §12.6).\n\n"
     << "param memcpy_params;\n"
     << "param pe_id: i16;\n";
  emitPipeParamDecls(os, p);
  os << "param recv_color: color;\n"
     << "param send_color: color;\n"
     << "param recv_extent: i16;\n"
     << "param send_extent: i16;\n\n"
     << "const sys_mod = @import_module(\"<memcpy/memcpy>\", memcpy_params);\n"
     << "const math    = @import_module(\"<math>\");\n\n"
     << "const send_oq = @get_output_queue(2);\n"
     << "const recv_iq = @get_input_queue(2);\n"
     << "const exit_task_id:  local_task_id = @get_local_task_id(9);\n"
     << "const stage_task_id: local_task_id = @get_local_task_id(10);\n"
     << "const eps: f32 = 1.0e-5;\n"
     << "const LAST: i16 = " << (n - 1) << ";\n\n";
  if (attn)
    os << "var Q = @zeros([Tq*D]f32);\n"
       << "var K = @zeros([Tk*D]f32);\n"
       << "var V = @zeros([Tk*D]f32);\n"
       << "var Srow = @zeros([Tk]f32);\n";
  else
    os << "var A = @zeros([M*K]f32);\n"
       << "var B = @zeros([K*N]f32);\n";
  // Per non-first-stage host inputs: a gemm weight or an rmsnorm gamma.
  for (int i = 1; i < n; ++i) {
    if (p.stages[i].kind == PipeStage::Gemm)
      os << "var W" << i << " = @zeros([" << pipeCol(p, i - 1) << "*"
         << pipeCol(p, i) << "]f32);\n";
    else
      os << "var G" << i << " = @zeros([" << pipeCol(p, i - 1) << "]f32);\n";
  }
  os << "var Y = @zeros([" << rows << "*" << pipeCol(p, n - 1) << "]f32);\n"
     << "var Cin  = @zeros([" << rows << "*" << maxCols
     << "]f32); // streamed-in intermediate\n"
     << "var Cout = @zeros([" << rows << "*" << maxCols
     << "]f32); // stage output / streamed-out\n\n";
  if (attn)
    os << "var Q_ptr: [*]f32 = &Q;\n"
       << "var K_ptr: [*]f32 = &K;\n"
       << "var V_ptr: [*]f32 = &V;\n";
  else
    os << "var A_ptr: [*]f32 = &A;\n"
       << "var B_ptr: [*]f32 = &B;\n";
  for (int i = 1; i < n; ++i) {
    std::string h = pipeHostIn(p, i);
    os << "var " << h << "_ptr: [*]f32 = &" << h << ";\n";
  }
  os << "var Y_ptr: [*]f32 = &Y;\n\n";
  // stage 0 writes Cout.
  if (attn)
    emitAttentionComputeFn(os, "stage0", "Q", "K", "V", "Cout", "Tq", "Tk", "D", "Srow");
  else
    emitGemmComputeFn(os, "stage0", "A", "B", "Cout", "M", "K", "N");
  os << "\n";
  // stages 1..n-1: read Cin, write Cout (the last stage writes Y).
  for (int i = 1; i < n; ++i) {
    std::string fn = "stage" + std::to_string(i);
    std::string outBuf = (i == n - 1) ? "Y" : "Cout";
    if (p.stages[i].kind == PipeStage::Gemm)
      emitGemmComputeFn(os, fn, "Cin", "W" + std::to_string(i), outBuf, rows,
                        pipeCol(p, i - 1), pipeCol(p, i));
    else
      emitRmsNormComputeFn(os, fn, "Cin", "G" + std::to_string(i), outBuf,
                           rows, pipeCol(p, i - 1));
    os << "\n";
  }
  os << "fn send_stage() void {\n"
     << "  const c_dsd = @get_dsd(mem1d_dsd, "
        ".{ .base_address = &Cout, .extent = send_extent });\n"
     << "  const out_dsd = @get_dsd(fabout_dsd, if (@is_arch(\"wse3\")) .{\n"
     << "                    .extent = send_extent, .output_queue = send_oq\n"
     << "                  } else .{\n"
     << "                    .fabric_color = send_color, "
        ".extent = send_extent,\n"
     << "                    .output_queue = send_oq\n"
     << "                  });\n"
     << "  @fmovs(out_dsd, c_dsd, "
        ".{ .async = true, .activate = exit_task_id });\n"
     << "}\n\n"
     << "fn recv_stage() void {\n"
     << "  const c_dsd = @get_dsd(mem1d_dsd, "
        ".{ .base_address = &Cin, .extent = recv_extent });\n"
     << "  const in_dsd = @get_dsd(fabin_dsd, "
        ".{ .extent = recv_extent, .input_queue = recv_iq });\n"
     << "  @fmovs(c_dsd, in_dsd, "
        ".{ .async = true, .activate = stage_task_id });\n"
     << "}\n\n"
     << "task stage_task() void {\n";
  // Dispatch: run this PE's stage, then forward to the next PE or finish.
  for (int i = 1; i < n; ++i)
    os << (i == 1 ? "  if" : "  } else if") << " (pe_id == " << i << ") {\n"
       << "    stage" << i << "();\n";
  os << "  }\n"
     << "  if (pe_id == LAST) {\n"
     << "    sys_mod.unblock_cmd_stream();\n"
     << "  } else {\n"
     << "    send_stage();\n"
     << "  }\n"
     << "}\n\n"
     << "task exit_task() void {\n"
     << "  sys_mod.unblock_cmd_stream();\n"
     << "}\n\n"
     << "fn main() void {\n"
     << "  if (pe_id == 0) {\n"
     << "    stage0();\n"
     << "    send_stage();\n"
     << "  } else {\n"
     << "    recv_stage();\n"
     << "  }\n"
     << "}\n\n"
     << "comptime {\n"
     << "  @bind_local_task(exit_task, exit_task_id);\n"
     << "  @bind_local_task(stage_task, stage_task_id);\n"
     << "  @initialize_queue(send_oq,\n"
     << "                    if (@is_arch(\"wse3\")) .{ .color = send_color } "
        "else .{});\n"
     << "  @initialize_queue(recv_iq, .{ .color = recv_color });\n";
  if (attn)
    os << "  @export_symbol(Q_ptr, \"Q\");\n"
       << "  @export_symbol(K_ptr, \"K\");\n"
       << "  @export_symbol(V_ptr, \"V\");\n";
  else
    os << "  @export_symbol(A_ptr, \"A\");\n"
       << "  @export_symbol(B_ptr, \"B\");\n";
  for (int i = 1; i < n; ++i) {
    std::string h = pipeHostIn(p, i);
    os << "  @export_symbol(" << h << "_ptr, \"" << h << "\");\n";
  }
  os << "  @export_symbol(Y_ptr, \"Y\");\n"
     << "  @export_symbol(main);\n"
     << "}\n";
  return out;
}

/// The pipeline manifest: cslc params, fabric geometry, and per-PE host I/O —
/// stage 0's inputs on PE 0, each non-first stage's weight/gamma on its PE,
/// the final Y from PE n-1.
std::string buildPipelineManifest(const PipePlan &p) {
  int n = p.n;
  bool attn = p.stages[0].kind == PipeStage::Attention;
  int T = p.tiles;
  bool tiled = T > 1;
  int64_t rows = p.rows, k0 = p.k0, c0 = pipeColVal(p, 0);
  int64_t rowsParam = rows / T; // the per-PE row count
  std::string out;
  llvm::raw_string_ostream os(out);
  os << "{\n"
     << "  \"arch\": \"wse3\",\n"
     << "  \"kernel\": \"pipeline\",\n"
     << "  \"launch\": \"main\",\n"
     << "  \"cslc_params\": \"";
  if (attn)
    os << "Tq:" << rowsParam << ",Tk:" << k0 << ",D:" << c0;
  else
    os << "M:" << rowsParam << ",K:" << k0 << ",N:" << c0;
  for (int i = 1; i < n; ++i)
    if (p.stages[i].kind == PipeStage::Gemm)
      os << ",P" << i << ":" << pipeColVal(p, i);
  os << "\",\n";
  // A 1xN PE row (or an NxT grid when row-replicated) plus the memcpy halo
  // (offset 4 west, 5 east — as the 2-stage pipeline used [11,3] for n=2).
  os << "  \"fabric_dims\": [" << (n + 9) << ", " << (tiled ? T + 2 : 3)
     << "],\n"
     << "  \"fabric_offsets\": [4, 1],\n"
     << "  \"device_dtype\": \"f32\",\n";
  if (tiled)
    os << "  \"tiles\": " << T << ",\n";
  // One tensor entry. `col` is the stage column. An untiled pipeline pins a
  // tensor to PE [col, 0]; a row-replicated one marks it `rows` (its leading
  // dim split across the T rows) or `replicated` (copied onto every row).
  auto tensor = [&](StringRef name, int64_t d0, int64_t d1, int col,
                    bool rowsTiled) {
    os << "    { \"name\": \"" << name << "\", \"shape\": [" << d0;
    if (d1 >= 0)
      os << ", " << d1;
    os << "], \"dtype\": \"f32\", ";
    if (tiled)
      os << "\"tiling\": \"" << (rowsTiled ? "rows" : "replicated")
         << "\", \"col\": " << col << " }";
    else
      os << "\"pe\": [" << col << ", 0] }";
  };
  os << "  \"inputs\": [\n";
  if (attn) {
    tensor("Q", rows, c0, 0, /*rowsTiled=*/true);
    os << ",\n";
    tensor("K", k0, c0, 0, /*rowsTiled=*/false);
    os << ",\n";
    tensor("V", k0, c0, 0, /*rowsTiled=*/false);
  } else {
    tensor("A", rows, k0, 0, /*rowsTiled=*/true);
    os << ",\n";
    tensor("B", k0, c0, 0, /*rowsTiled=*/false);
  }
  for (int i = 1; i < n; ++i) {
    os << ",\n";
    std::string h = pipeHostIn(p, i);
    if (p.stages[i].kind == PipeStage::Gemm)
      tensor(h, pipeColVal(p, i - 1), pipeColVal(p, i), i, /*rowsTiled=*/false);
    else
      tensor(h, pipeColVal(p, i - 1), -1, i, /*rowsTiled=*/false);
  }
  os << "\n  ],\n"
     << "  \"outputs\": [\n";
  tensor("Y", rows, pipeColVal(p, n - 1), n - 1, /*rowsTiled=*/true);
  os << "\n  ]\n}\n";
  return out;
}

/// A fan-out composition: a root stage (@gemm/@attention) whose result is
/// broadcast to K independent leaf stages — a one-level route DAG, not a
/// chain. The root sits on PE 0; each leaf on PE 1..K reads the same streamed
/// intermediate and produces its own output. (DESIGN.md §12.6.)
struct FanoutPlan {
  bool attnRoot;
  int64_t rows, k0, cols0; // the root output is [rows x cols0]
  SmallVector<PipeStage> leaves; // leaves[j] runs on PE j+1
};

/// The 1-based index (= PE id) of leaf j.
std::string fanLeafIdx(int j) { return std::to_string(j + 1); }
/// The host-input symbol of leaf j (gemm weight W<i> / rmsnorm gamma G<i>).
std::string fanHostIn(const FanoutPlan &p, int j) {
  return (p.leaves[j].kind == PipeStage::Gemm ? "W" : "G") + fanLeafIdx(j);
}
/// Emit `param <dim>: i16;` for the root dims and each gemm leaf's P<i>.
void emitFanoutParamDecls(llvm::raw_ostream &os, const FanoutPlan &p) {
  os << "param " << (p.attnRoot ? "Tq" : "M") << ": i16;\n"
     << "param " << (p.attnRoot ? "Tk" : "K") << ": i16;\n"
     << "param " << (p.attnRoot ? "D" : "N") << ": i16;\n";
  for (int j = 0; j < (int)p.leaves.size(); ++j)
    if (p.leaves[j].kind == PipeStage::Gemm)
      os << "param P" << fanLeafIdx(j) << ": i16;\n";
}
/// The `.M = M, ...` tile-param list passed to every set_tile_code.
std::string fanoutTileParams(const FanoutPlan &p) {
  std::string s = p.attnRoot ? ".Tq = Tq, .Tk = Tk, .D = D"
                             : ".M = M, .K = K, .N = N";
  for (int j = 0; j < (int)p.leaves.size(); ++j)
    if (p.leaves[j].kind == PipeStage::Gemm) {
      std::string pi = fanLeafIdx(j);
      s += ", .P" + pi + " = P" + pi;
    }
  return s;
}

/// Fan-out layout: a 1x(K+1) PE row with a single *multicast* color — the
/// root sends once, each intermediate leaf both consumes (RAMP) and forwards
/// (EAST), so every leaf taps the same stream.
std::string buildFanoutLayoutCsl(const FanoutPlan &p) {
  int k = p.leaves.size();
  std::string rows = p.attnRoot ? "Tq" : "M";
  std::string out;
  llvm::raw_string_ostream os(out);
  os << "// CerebrasHLO composed fan-out pipeline layout — generated.\n"
     << "// 1 root + " << k << " leaves on a 1x" << (k + 1)
     << " PE row, 1 multicast color.\n";
  emitFanoutParamDecls(os, p);
  os << "\nconst c0: color = @get_color(0);\n\n"
     << "const memcpy = @import_module(\"<memcpy/get_params>\", "
        ".{ .width = "
     << (k + 1) << ", .height = 1 });\n\n"
     << "layout {\n"
     << "  @set_rectangle(" << (k + 1) << ", 1);\n";
  std::string tile = fanoutTileParams(p);
  for (int pe = 0; pe <= k; ++pe) {
    os << "  @set_tile_code(" << pe << ", 0, \"pe.csl\", .{\n"
       << "    .memcpy_params = memcpy.get_params(" << pe << "),\n"
       << "    .pe_id = " << pe << ", " << tile << ",\n"
       << "    .xfer_extent = " << rows << " * " << p.cols0 << ",\n"
       << "  });\n";
  }
  // The root drives c0 east; each leaf receives it, and every leaf but the
  // last also forwards it so the stream reaches all K leaves.
  os << "  @set_color_config(0, 0, c0, "
        ".{ .routes = .{ .rx = .{ RAMP }, .tx = .{ EAST } } });\n";
  for (int pe = 1; pe <= k; ++pe)
    os << "  @set_color_config(" << pe << ", 0, c0, .{ .routes = .{ "
       << ".rx = .{ WEST }, .tx = .{ RAMP"
       << (pe < k ? ", EAST" : "") << " } } });\n";
  if (p.attnRoot)
    os << "  @export_name(\"Q\", [*]f32, true);\n"
       << "  @export_name(\"K\", [*]f32, true);\n"
       << "  @export_name(\"V\", [*]f32, true);\n";
  else
    os << "  @export_name(\"A\", [*]f32, true);\n"
       << "  @export_name(\"B\", [*]f32, true);\n";
  for (int j = 0; j < k; ++j)
    os << "  @export_name(\"" << fanHostIn(p, j) << "\", [*]f32, true);\n";
  for (int j = 0; j < k; ++j)
    os << "  @export_name(\"Y" << fanLeafIdx(j) << "\", [*]f32, true);\n";
  os << "  @export_name(\"main\", fn()void);\n"
     << "}\n";
  return out;
}

/// Fan-out pe.csl: the root on PE 0 broadcasts its result; each leaf on
/// PE 1..K reads the same Cin and produces its own Y<i> (leaves are terminal —
/// they unblock rather than forward a stage result).
std::string buildFanoutPeCsl(const FanoutPlan &p) {
  int k = p.leaves.size();
  std::string rows = p.attnRoot ? "Tq" : "M";
  std::string col0 = p.attnRoot ? "D" : "N";
  std::string out;
  llvm::raw_string_ostream os(out);
  os << "// CerebrasHLO composed fan-out pipeline — generated, do not edit.\n"
     << "// PE 0: " << (p.attnRoot ? "attention" : "gemm")
     << " root;  PE 1.." << k << ": independent leaf stages.\n"
     << "// The root's result is broadcast on one color; the intermediates\n"
     << "// never return to the host (DESIGN.md §3, §12.6).\n\n"
     << "param memcpy_params;\n"
     << "param pe_id: i16;\n";
  emitFanoutParamDecls(os, p);
  os << "param xfer_extent: i16;\n\n"
     << "const sys_mod = @import_module(\"<memcpy/memcpy>\", memcpy_params);\n"
     << "const math    = @import_module(\"<math>\");\n\n"
     << "const send_oq = @get_output_queue(2);\n"
     << "const recv_iq = @get_input_queue(2);\n"
     << "const exit_task_id:  local_task_id = @get_local_task_id(9);\n"
     << "const stage_task_id: local_task_id = @get_local_task_id(10);\n"
     << "const eps: f32 = 1.0e-5;\n"
     << "const c0: color = @get_color(0);\n\n";
  if (p.attnRoot)
    os << "var Q = @zeros([Tq*D]f32);\n"
       << "var K = @zeros([Tk*D]f32);\n"
       << "var V = @zeros([Tk*D]f32);\n"
       << "var Srow = @zeros([Tk]f32);\n";
  else
    os << "var A = @zeros([M*K]f32);\n"
       << "var B = @zeros([K*N]f32);\n";
  for (int j = 0; j < k; ++j) {
    std::string idx = fanLeafIdx(j);
    if (p.leaves[j].kind == PipeStage::Gemm)
      os << "var W" << idx << " = @zeros([" << col0 << "*P" << idx
         << "]f32);\n";
    else
      os << "var G" << idx << " = @zeros([" << col0 << "]f32);\n";
  }
  for (int j = 0; j < k; ++j) {
    std::string idx = fanLeafIdx(j);
    std::string w =
        p.leaves[j].kind == PipeStage::Gemm ? "P" + idx : col0;
    os << "var Y" << idx << " = @zeros([" << rows << "*" << w << "]f32);\n";
  }
  os << "var Cin  = @zeros([" << rows << "*" << col0
     << "]f32); // broadcast intermediate\n"
     << "var Cout = @zeros([" << rows << "*" << col0
     << "]f32); // root output\n\n";
  if (p.attnRoot)
    os << "var Q_ptr: [*]f32 = &Q;\n"
       << "var K_ptr: [*]f32 = &K;\n"
       << "var V_ptr: [*]f32 = &V;\n";
  else
    os << "var A_ptr: [*]f32 = &A;\n"
       << "var B_ptr: [*]f32 = &B;\n";
  for (int j = 0; j < k; ++j) {
    std::string h = fanHostIn(p, j);
    os << "var " << h << "_ptr: [*]f32 = &" << h << ";\n";
  }
  for (int j = 0; j < k; ++j)
    os << "var Y" << fanLeafIdx(j) << "_ptr: [*]f32 = &Y" << fanLeafIdx(j)
       << ";\n";
  os << "\n";
  if (p.attnRoot)
    emitAttentionComputeFn(os, "stage0", "Q", "K", "V", "Cout", "Tq", "Tk", "D", "Srow");
  else
    emitGemmComputeFn(os, "stage0", "A", "B", "Cout", "M", "K", "N");
  os << "\n";
  for (int j = 0; j < k; ++j) {
    std::string idx = fanLeafIdx(j), fn = "stage" + idx;
    if (p.leaves[j].kind == PipeStage::Gemm)
      emitGemmComputeFn(os, fn, "Cin", "W" + idx, "Y" + idx, rows, col0,
                        "P" + idx);
    else
      emitRmsNormComputeFn(os, fn, "Cin", "G" + idx, "Y" + idx, rows, col0);
    os << "\n";
  }
  os << "fn send_stage() void {\n"
     << "  const c_dsd = @get_dsd(mem1d_dsd, "
        ".{ .base_address = &Cout, .extent = xfer_extent });\n"
     << "  const out_dsd = @get_dsd(fabout_dsd, if (@is_arch(\"wse3\")) .{\n"
     << "                    .extent = xfer_extent, .output_queue = send_oq\n"
     << "                  } else .{\n"
     << "                    .fabric_color = c0, .extent = xfer_extent,\n"
     << "                    .output_queue = send_oq\n"
     << "                  });\n"
     << "  @fmovs(out_dsd, c_dsd, "
        ".{ .async = true, .activate = exit_task_id });\n"
     << "}\n\n"
     << "fn recv_stage() void {\n"
     << "  const c_dsd = @get_dsd(mem1d_dsd, "
        ".{ .base_address = &Cin, .extent = xfer_extent });\n"
     << "  const in_dsd = @get_dsd(fabin_dsd, "
        ".{ .extent = xfer_extent, .input_queue = recv_iq });\n"
     << "  @fmovs(c_dsd, in_dsd, "
        ".{ .async = true, .activate = stage_task_id });\n"
     << "}\n\n"
     << "task stage_task() void {\n";
  for (int j = 0; j < k; ++j)
    os << (j == 0 ? "  if" : "  } else if") << " (pe_id == " << fanLeafIdx(j)
       << ") {\n    stage" << fanLeafIdx(j) << "();\n";
  os << "  }\n"
     << "  sys_mod.unblock_cmd_stream(); // leaves are terminal\n"
     << "}\n\n"
     << "task exit_task() void {\n"
     << "  sys_mod.unblock_cmd_stream();\n"
     << "}\n\n"
     << "fn main() void {\n"
     << "  if (pe_id == 0) {\n"
     << "    stage0();\n"
     << "    send_stage();\n"
     << "  } else {\n"
     << "    recv_stage();\n"
     << "  }\n"
     << "}\n\n"
     << "comptime {\n"
     << "  @bind_local_task(exit_task, exit_task_id);\n"
     << "  @bind_local_task(stage_task, stage_task_id);\n"
     << "  @initialize_queue(send_oq,\n"
     << "                    if (@is_arch(\"wse3\")) .{ .color = c0 } "
        "else .{});\n"
     << "  @initialize_queue(recv_iq, .{ .color = c0 });\n";
  if (p.attnRoot)
    os << "  @export_symbol(Q_ptr, \"Q\");\n"
       << "  @export_symbol(K_ptr, \"K\");\n"
       << "  @export_symbol(V_ptr, \"V\");\n";
  else
    os << "  @export_symbol(A_ptr, \"A\");\n"
       << "  @export_symbol(B_ptr, \"B\");\n";
  for (int j = 0; j < k; ++j) {
    std::string h = fanHostIn(p, j);
    os << "  @export_symbol(" << h << "_ptr, \"" << h << "\");\n";
  }
  for (int j = 0; j < k; ++j)
    os << "  @export_symbol(Y" << fanLeafIdx(j) << "_ptr, \"Y"
       << fanLeafIdx(j) << "\");\n";
  os << "  @export_symbol(main);\n"
     << "}\n";
  return out;
}

/// The fan-out manifest: the root inputs on PE 0, each leaf's weight/gamma
/// and output on its PE.
std::string buildFanoutManifest(const FanoutPlan &p) {
  int k = p.leaves.size();
  std::string out;
  llvm::raw_string_ostream os(out);
  os << "{\n"
     << "  \"arch\": \"wse3\",\n"
     << "  \"kernel\": \"pipeline\",\n"
     << "  \"launch\": \"main\",\n"
     << "  \"cslc_params\": \"";
  if (p.attnRoot)
    os << "Tq:" << p.rows << ",Tk:" << p.k0 << ",D:" << p.cols0;
  else
    os << "M:" << p.rows << ",K:" << p.k0 << ",N:" << p.cols0;
  for (int j = 0; j < k; ++j)
    if (p.leaves[j].kind == PipeStage::Gemm)
      os << ",P" << fanLeafIdx(j) << ":" << p.leaves[j].outCols;
  os << "\",\n"
     << "  \"fabric_dims\": [" << (k + 10) << ", 3],\n"
     << "  \"fabric_offsets\": [4, 1],\n"
     << "  \"device_dtype\": \"f32\",\n"
     << "  \"inputs\": [\n";
  if (p.attnRoot)
    os << "    { \"name\": \"Q\", \"shape\": [" << p.rows << ", " << p.cols0
       << "], \"dtype\": \"f32\", \"pe\": [0, 0] },\n"
       << "    { \"name\": \"K\", \"shape\": [" << p.k0 << ", " << p.cols0
       << "], \"dtype\": \"f32\", \"pe\": [0, 0] },\n"
       << "    { \"name\": \"V\", \"shape\": [" << p.k0 << ", " << p.cols0
       << "], \"dtype\": \"f32\", \"pe\": [0, 0] }";
  else
    os << "    { \"name\": \"A\", \"shape\": [" << p.rows << ", " << p.k0
       << "], \"dtype\": \"f32\", \"pe\": [0, 0] },\n"
       << "    { \"name\": \"B\", \"shape\": [" << p.k0 << ", " << p.cols0
       << "], \"dtype\": \"f32\", \"pe\": [0, 0] }";
  for (int j = 0; j < k; ++j) {
    std::string h = fanHostIn(p, j);
    if (p.leaves[j].kind == PipeStage::Gemm)
      os << ",\n    { \"name\": \"" << h << "\", \"shape\": [" << p.cols0
         << ", " << p.leaves[j].outCols << "], \"dtype\": \"f32\", \"pe\": ["
         << (j + 1) << ", 0] }";
    else
      os << ",\n    { \"name\": \"" << h << "\", \"shape\": [" << p.cols0
         << "], \"dtype\": \"f32\", \"pe\": [" << (j + 1) << ", 0] }";
  }
  os << "\n  ],\n"
     << "  \"outputs\": [\n";
  for (int j = 0; j < k; ++j) {
    int64_t oc =
        p.leaves[j].kind == PipeStage::Gemm ? p.leaves[j].outCols : p.cols0;
    os << "    { \"name\": \"Y" << fanLeafIdx(j) << "\", \"shape\": ["
       << p.rows << ", " << oc << "], \"dtype\": \"f32\", \"pe\": ["
       << (j + 1) << ", 0] }" << (j + 1 < k ? "," : "") << "\n";
  }
  os << "  ]\n}\n";
  return out;
}

/// Emit a composed fan-out pipeline: the root's result is broadcast to K
/// independent leaf stages (a one-level route DAG).
FailureOr<EmitResult> emitFanoutPipeline(ArrayRef<RectOp> rects,
                                         ArrayRef<KernelOp> ks,
                                         ProgramOp program) {
  int k = static_cast<int>(rects.size()) - 1;
  auto dt = [](Value v) { return dyn_cast<DTensorType>(v.getType()); };

  FanoutPlan plan;
  KernelOp k0 = ks[0];
  if (k0.getCallee() == "gemm") {
    if (k0.getInputs().size() != 2) {
      k0.emitOpError("fan-out @gemm root expects 2 inputs");
      return failure();
    }
    DTensorType a = dt(k0.getInputs()[0]), b = dt(k0.getInputs()[1]);
    if (!a || !b || a.getShape().size() != 2 || b.getShape().size() != 2 ||
        !a.getElementType().isF32() || !b.getElementType().isF32() ||
        a.getShape()[1] != b.getShape()[0]) {
      k0.emitOpError("fan-out @gemm root operands must be f32 2-D dtensors "
                     "forming a valid A@B");
      return failure();
    }
    plan.attnRoot = false;
    plan.rows = a.getShape()[0];
    plan.k0 = a.getShape()[1];
    plan.cols0 = b.getShape()[1];
  } else if (k0.getCallee() == "attention") {
    if (k0.getInputs().size() != 3) {
      k0.emitOpError("fan-out @attention root expects 3 inputs");
      return failure();
    }
    DTensorType q = dt(k0.getInputs()[0]), kk = dt(k0.getInputs()[1]),
                v = dt(k0.getInputs()[2]);
    for (DTensorType t : {q, kk, v})
      if (!t || t.getShape().size() != 2 || !t.getElementType().isF32()) {
        k0.emitOpError("fan-out @attention operands must be f32 2-D dtensors");
        return failure();
      }
    if (kk.getShape()[1] != q.getShape()[1] ||
        v.getShape()[0] != kk.getShape()[0] ||
        v.getShape()[1] != q.getShape()[1]) {
      k0.emitOpError("fan-out @attention shapes must be Q[Tq,D] K[Tk,D] "
                     "V[Tk,D]");
      return failure();
    }
    plan.attnRoot = true;
    plan.rows = q.getShape()[0];
    plan.k0 = kk.getShape()[0];
    plan.cols0 = q.getShape()[1];
  } else {
    program.emitOpError("fan-out root must be @gemm or @attention");
    return failure();
  }

  plan.leaves.resize(k);
  for (int j = 0; j < k; ++j) {
    KernelOp ki = ks[j + 1];
    if (ki.getInputs().size() != 2) {
      ki.emitOpError("fan-out leaf expects 2 inputs (the broadcast "
                     "intermediate and a host parameter)");
      return failure();
    }
    DTensorType streamed = dt(ki.getInputs()[0]);
    DTensorType host = dt(ki.getInputs()[1]);
    if (!streamed || streamed.getShape().size() != 2 ||
        streamed.getShape()[0] != plan.rows ||
        streamed.getShape()[1] != plan.cols0) {
      ki.emitOpError("fan-out leaf input 0 must be the root's result");
      return failure();
    }
    if (ki.getCallee() == "rmsnorm") {
      if (!host || host.getShape().size() != 1 ||
          host.getShape()[0] != plan.cols0) {
        ki.emitOpError("fan-out @rmsnorm gamma must be a 1-D dtensor of the "
                       "root width");
        return failure();
      }
      plan.leaves[j] = {PipeStage::Rmsnorm, plan.cols0};
    } else if (ki.getCallee() == "gemm") {
      if (!host || host.getShape().size() != 2 ||
          host.getShape()[0] != plan.cols0 || !host.getElementType().isF32()) {
        ki.emitOpError("fan-out @gemm weight must be an f32 2-D dtensor "
                       "[rootCols, newCols]");
        return failure();
      }
      plan.leaves[j] = {PipeStage::Gemm, host.getShape()[1]};
    } else {
      ki.emitOpError("fan-out leaves must be @gemm or @rmsnorm");
      return failure();
    }
  }

  EmitResult result;
  result.layoutCsl = buildFanoutLayoutCsl(plan);
  result.peCsl = buildFanoutPeCsl(plan);
  result.manifestJson = buildFanoutManifest(plan);
  result.sourcemapJson =
      std::string("{\n  \"entries\": [\n    { \"file\": \"pe.csl\", "
                  "\"line\": 1, \"fabric_op\": \"fabric.program\", "
                  "\"fabric_loc\": \"") +
      jsonEscape(locStr(program)) + "\", \"detail\": \"fan-out 1->" +
      std::to_string(k) + "\" }\n  ]\n}\n";
  return result;
}

/// A fan-in composition: two producer rectangles (@gemm) whose results are
/// joined by an @add. The join sits in the middle of the PE row with a
/// producer on each side, so each producer is adjacent to the join — a
/// one-level converging route DAG (the residual-add arity). DESIGN.md §12.6.
struct FaninPlan {
  int64_t rows, cols; // both producers yield [rows x cols]
  int64_t ka, kb;     // producer A's / producer B's contraction dim
};

/// Fan-in layout: a 1x3 PE row — producer A on PE 0, the join on PE 1,
/// producer B on PE 2 — with c0 carrying A's result east into the join and
/// c1 carrying B's result west into the join.
std::string buildFaninLayoutCsl(const FaninPlan &p) {
  std::string out;
  llvm::raw_string_ostream os(out);
  os << "// CerebrasHLO composed fan-in pipeline layout — generated.\n"
     << "// 2 producers + 1 join on a 1x3 PE row, 2 converging colors.\n"
     << "param M: i16;\nparam Ka: i16;\nparam Kb: i16;\nparam N: i16;\n\n"
     << "const c0: color = @get_color(0);\n"
     << "const c1: color = @get_color(1);\n\n"
     << "const memcpy = @import_module(\"<memcpy/get_params>\", "
        ".{ .width = 3, .height = 1 });\n\n"
     << "layout {\n"
     << "  @set_rectangle(3, 1);\n";
  for (int pe = 0; pe < 3; ++pe)
    os << "  @set_tile_code(" << pe << ", 0, \"pe.csl\", .{\n"
       << "    .memcpy_params = memcpy.get_params(" << pe << "),\n"
       << "    .pe_id = " << pe << ", .M = M, .Ka = Ka, .Kb = Kb, .N = N,\n"
       << "    .send_color = " << (pe == 2 ? "c1" : "c0")
       << ", .recv_color_a = c0, .recv_color_b = c1,\n"
       << "    .xfer_extent = M * N,\n"
       << "  });\n";
  // c0: producer A (PE 0) -> join (PE 1).  c1: producer B (PE 2) -> join.
  os << "  @set_color_config(0, 0, c0, "
        ".{ .routes = .{ .rx = .{ RAMP }, .tx = .{ EAST } } });\n"
     << "  @set_color_config(1, 0, c0, "
        ".{ .routes = .{ .rx = .{ WEST }, .tx = .{ RAMP } } });\n"
     << "  @set_color_config(2, 0, c1, "
        ".{ .routes = .{ .rx = .{ RAMP }, .tx = .{ WEST } } });\n"
     << "  @set_color_config(1, 0, c1, "
        ".{ .routes = .{ .rx = .{ EAST }, .tx = .{ RAMP } } });\n"
     << "  @export_name(\"A0\", [*]f32, true);\n"
     << "  @export_name(\"B0\", [*]f32, true);\n"
     << "  @export_name(\"A1\", [*]f32, true);\n"
     << "  @export_name(\"B1\", [*]f32, true);\n"
     << "  @export_name(\"Y\", [*]f32, true);\n"
     << "  @export_name(\"main\", fn()void);\n"
     << "}\n";
  return out;
}

/// Fan-in pe.csl: producers on PE 0 / PE 2 each compute a gemm and send;
/// the join on PE 1 receives both streams (a 2-way barrier on `arrived`) and
/// adds them.
std::string buildFaninPeCsl(const FaninPlan &) {
  std::string out;
  llvm::raw_string_ostream os(out);
  os << "// CerebrasHLO composed fan-in pipeline — generated, do not edit.\n"
     << "// PE 0 / PE 2: @gemm producers;  PE 1: @add join (2-way barrier).\n"
     << "// The producer results stream in and are added; the intermediates\n"
     << "// never return to the host (DESIGN.md §3, §12.6).\n\n"
     << "param memcpy_params;\n"
     << "param pe_id: i16;\n"
     << "param M: i16;\nparam Ka: i16;\nparam Kb: i16;\nparam N: i16;\n"
     << "param send_color: color;\n"
     << "param recv_color_a: color;\n"
     << "param recv_color_b: color;\n"
     << "param xfer_extent: i16;\n\n"
     << "const sys_mod = @import_module(\"<memcpy/memcpy>\", memcpy_params);\n"
     << "const math    = @import_module(\"<math>\");\n\n"
     << "const send_oq   = @get_output_queue(2);\n"
     << "const recv_iq_a = @get_input_queue(2);\n"
     << "const recv_iq_b = @get_input_queue(3);\n"
     << "const exit_task_id:   local_task_id = @get_local_task_id(9);\n"
     << "const join_a_task_id: local_task_id = @get_local_task_id(10);\n"
     << "const join_b_task_id: local_task_id = @get_local_task_id(11);\n\n"
     << "var A0 = @zeros([M*Ka]f32);\n"
     << "var B0 = @zeros([Ka*N]f32);\n"
     << "var A1 = @zeros([M*Kb]f32);\n"
     << "var B1 = @zeros([Kb*N]f32);\n"
     << "var Cout = @zeros([M*N]f32); // this producer's gemm result\n"
     << "var Cin0 = @zeros([M*N]f32); // producer A's result, at the join\n"
     << "var Cin1 = @zeros([M*N]f32); // producer B's result, at the join\n"
     << "var Y    = @zeros([M*N]f32);\n"
     << "var arrived: i16 = 0;        // join barrier\n\n"
     << "var A0_ptr: [*]f32 = &A0;\n"
     << "var B0_ptr: [*]f32 = &B0;\n"
     << "var A1_ptr: [*]f32 = &A1;\n"
     << "var B1_ptr: [*]f32 = &B1;\n"
     << "var Y_ptr:  [*]f32 = &Y;\n\n";
  emitGemmComputeFn(os, "producerA", "A0", "B0", "Cout", "M", "Ka", "N");
  os << "\n";
  emitGemmComputeFn(os, "producerB", "A1", "B1", "Cout", "M", "Kb", "N");
  os << "\n";
  emitAddComputeFn(os, "join", "Cin0", "Cin1", "Y", "M", "N");
  os << "\n"
     << "fn send_stage() void {\n"
     << "  const c_dsd = @get_dsd(mem1d_dsd, "
        ".{ .base_address = &Cout, .extent = xfer_extent });\n"
     << "  const out_dsd = @get_dsd(fabout_dsd, if (@is_arch(\"wse3\")) .{\n"
     << "                    .extent = xfer_extent, .output_queue = send_oq\n"
     << "                  } else .{\n"
     << "                    .fabric_color = send_color, "
        ".extent = xfer_extent,\n"
     << "                    .output_queue = send_oq\n"
     << "                  });\n"
     << "  @fmovs(out_dsd, c_dsd, "
        ".{ .async = true, .activate = exit_task_id });\n"
     << "}\n\n"
     << "fn recv_a() void {\n"
     << "  const c_dsd = @get_dsd(mem1d_dsd, "
        ".{ .base_address = &Cin0, .extent = xfer_extent });\n"
     << "  const in_dsd = @get_dsd(fabin_dsd, "
        ".{ .extent = xfer_extent, .input_queue = recv_iq_a });\n"
     << "  @fmovs(c_dsd, in_dsd, "
        ".{ .async = true, .activate = join_a_task_id });\n"
     << "}\n\n"
     << "fn recv_b() void {\n"
     << "  const c_dsd = @get_dsd(mem1d_dsd, "
        ".{ .base_address = &Cin1, .extent = xfer_extent });\n"
     << "  const in_dsd = @get_dsd(fabin_dsd, "
        ".{ .extent = xfer_extent, .input_queue = recv_iq_b });\n"
     << "  @fmovs(c_dsd, in_dsd, "
        ".{ .async = true, .activate = join_b_task_id });\n"
     << "}\n\n"
     << "fn finish_join() void {\n"
     << "  join();\n"
     << "  sys_mod.unblock_cmd_stream();\n"
     << "}\n\n"
     << "task join_a_task() void {\n"
     << "  arrived += 1;\n"
     << "  if (arrived == 2) { finish_join(); }\n"
     << "}\n\n"
     << "task join_b_task() void {\n"
     << "  arrived += 1;\n"
     << "  if (arrived == 2) { finish_join(); }\n"
     << "}\n\n"
     << "task exit_task() void {\n"
     << "  sys_mod.unblock_cmd_stream();\n"
     << "}\n\n"
     << "fn main() void {\n"
     << "  if (pe_id == 0) {\n"
     << "    producerA();\n"
     << "    send_stage();\n"
     << "  } else if (pe_id == 2) {\n"
     << "    producerB();\n"
     << "    send_stage();\n"
     << "  } else {\n"
     << "    recv_a();\n"
     << "    recv_b();\n"
     << "  }\n"
     << "}\n\n"
     << "comptime {\n"
     << "  @bind_local_task(exit_task, exit_task_id);\n"
     << "  @bind_local_task(join_a_task, join_a_task_id);\n"
     << "  @bind_local_task(join_b_task, join_b_task_id);\n"
     << "  @initialize_queue(send_oq,\n"
     << "                    if (@is_arch(\"wse3\")) .{ .color = send_color } "
        "else .{});\n"
     << "  @initialize_queue(recv_iq_a, .{ .color = recv_color_a });\n"
     << "  @initialize_queue(recv_iq_b, .{ .color = recv_color_b });\n"
     << "  @export_symbol(A0_ptr, \"A0\");\n"
     << "  @export_symbol(B0_ptr, \"B0\");\n"
     << "  @export_symbol(A1_ptr, \"A1\");\n"
     << "  @export_symbol(B1_ptr, \"B1\");\n"
     << "  @export_symbol(Y_ptr, \"Y\");\n"
     << "  @export_symbol(main);\n"
     << "}\n";
  return out;
}

/// The fan-in manifest: producer A's inputs on PE 0, producer B's on PE 2,
/// the joined Y from PE 1.
std::string buildFaninManifest(const FaninPlan &p) {
  std::string out;
  llvm::raw_string_ostream os(out);
  os << "{\n"
     << "  \"arch\": \"wse3\",\n"
     << "  \"kernel\": \"pipeline\",\n"
     << "  \"launch\": \"main\",\n"
     << "  \"cslc_params\": \"M:" << p.rows << ",Ka:" << p.ka
     << ",Kb:" << p.kb << ",N:" << p.cols << "\",\n"
     << "  \"fabric_dims\": [12, 3],\n"
     << "  \"fabric_offsets\": [4, 1],\n"
     << "  \"device_dtype\": \"f32\",\n"
     << "  \"inputs\": [\n"
     << "    { \"name\": \"A0\", \"shape\": [" << p.rows << ", " << p.ka
     << "], \"dtype\": \"f32\", \"pe\": [0, 0] },\n"
     << "    { \"name\": \"B0\", \"shape\": [" << p.ka << ", " << p.cols
     << "], \"dtype\": \"f32\", \"pe\": [0, 0] },\n"
     << "    { \"name\": \"A1\", \"shape\": [" << p.rows << ", " << p.kb
     << "], \"dtype\": \"f32\", \"pe\": [2, 0] },\n"
     << "    { \"name\": \"B1\", \"shape\": [" << p.kb << ", " << p.cols
     << "], \"dtype\": \"f32\", \"pe\": [2, 0] }\n"
     << "  ],\n"
     << "  \"outputs\": [\n"
     << "    { \"name\": \"Y\", \"shape\": [" << p.rows << ", " << p.cols
     << "], \"dtype\": \"f32\", \"pe\": [1, 0] }\n"
     << "  ]\n}\n";
  return out;
}

/// Emit a composed fan-in pipeline: two @gemm producers joined by an @add.
FailureOr<EmitResult> emitFaninPipeline(ArrayRef<RectOp> rects,
                                        ArrayRef<KernelOp> ks,
                                        ProgramOp program) {
  (void)rects;
  auto dt = [](Value v) { return dyn_cast<DTensorType>(v.getType()); };
  auto readGemm = [&](KernelOp k, int64_t &rows, int64_t &kk,
                      int64_t &cols) -> LogicalResult {
    if (k.getCallee() != "gemm")
      return k.emitOpError("fan-in producers must be @gemm");
    if (k.getInputs().size() != 2)
      return k.emitOpError("fan-in @gemm producer expects 2 inputs");
    DTensorType a = dt(k.getInputs()[0]), b = dt(k.getInputs()[1]);
    if (!a || !b || a.getShape().size() != 2 || b.getShape().size() != 2 ||
        !a.getElementType().isF32() || !b.getElementType().isF32() ||
        a.getShape()[1] != b.getShape()[0])
      return k.emitOpError("fan-in @gemm operands must be f32 2-D dtensors "
                           "forming a valid A@B");
    rows = a.getShape()[0];
    kk = a.getShape()[1];
    cols = b.getShape()[1];
    return success();
  };
  FaninPlan plan;
  int64_t r0, c0v, r1, c1v;
  if (failed(readGemm(ks[0], r0, plan.ka, c0v)) ||
      failed(readGemm(ks[1], r1, plan.kb, c1v)))
    return failure();
  if (r0 != r1 || c0v != c1v) {
    KernelOp join = ks[2];
    join.emitOpError("fan-in producers must yield the same shape");
    return failure();
  }
  plan.rows = r0;
  plan.cols = c0v;

  EmitResult result;
  result.layoutCsl = buildFaninLayoutCsl(plan);
  result.peCsl = buildFaninPeCsl(plan);
  result.manifestJson = buildFaninManifest(plan);
  result.sourcemapJson =
      std::string("{\n  \"entries\": [\n    { \"file\": \"pe.csl\", "
                  "\"line\": 1, \"fabric_op\": \"fabric.program\", "
                  "\"fabric_loc\": \"") +
      jsonEscape(locStr(program)) +
      "\", \"detail\": \"fan-in 2->1\" }\n  ]\n}\n";
  return result;
}

/// A residual composition: y = x + f(x). The root produces x; a sublayer f —
/// itself an S-stage chain — consumes x; an @add joins x and f(x). This is a
/// diamond route DAG combining fan-out (x reaches both f and the add) with
/// fan-in (the add joins two streams): a true transformer residual, with f a
/// multi-level pipeline. DESIGN.md §12.6.
struct ResidualPlan {
  bool attnRoot;
  int64_t rows, cols, k0;        // x is [rows x cols]; k0 = gemm K / attn Tk
  SmallVector<PipeStage> sublayer; // f: S shape-preserving stages (gemm/rmsnorm)
};

/// The host-input symbol of sublayer stage i (1-based): gemm weight W<i> /
/// rmsnorm gamma G<i>.
std::string resSubHost(const ResidualPlan &p, int i) {
  return (p.sublayer[i - 1].kind == PipeStage::Gemm ? "W" : "G") +
         std::to_string(i);
}

/// Residual layout: a 1x(S+2) PE row — root (PE 0), the S sublayer stages
/// (PE 1..S), the @add (PE S+1). Color c0 carries x and is multicast — PE 1
/// consumes it, PE 1..S forward it east, PE S+1 consumes it. Colors c1..c(S-1)
/// are the sublayer hops; cS carries f(x) from PE S to the add.
std::string buildResidualLayoutCsl(const ResidualPlan &p) {
  int s = p.sublayer.size();
  int addPe = s + 1;
  std::string rows = p.attnRoot ? "Tq" : "M";
  std::string out;
  llvm::raw_string_ostream os(out);
  os << "// CerebrasHLO composed residual pipeline layout — generated.\n"
     << "// y = x + f(x): root (PE 0), " << s << "-stage sublayer f (PE 1.."
     << s << "), add (PE " << addPe << ").\n"
     << "param " << (p.attnRoot ? "Tq" : "M") << ": i16;\n"
     << "param " << (p.attnRoot ? "Tk" : "K") << ": i16;\n"
     << "param " << (p.attnRoot ? "D" : "N") << ": i16;\n\n";
  for (int c = 0; c <= s; ++c)
    os << "const c" << c << ": color = @get_color(" << c << ");\n";
  os << "\nconst memcpy = @import_module(\"<memcpy/get_params>\", "
        ".{ .width = "
     << (s + 2) << ", .height = 1 });\n\n"
     << "layout {\n"
     << "  @set_rectangle(" << (s + 2) << ", 1);\n";
  std::string tile = p.attnRoot ? ".Tq = Tq, .Tk = Tk, .D = D"
                                : ".M = M, .K = K, .N = N";
  for (int pe = 0; pe <= addPe; ++pe) {
    // send color: root drives c0; sublayer PE i drives ci; the add sends none.
    int sendC = pe == 0 ? 0 : (pe <= s ? pe : 0);
    // primary recv color: PE 1 and the add take c0 (x); PE i>1 takes c(i-1).
    int recvC = pe <= 1 ? 0 : (pe <= s ? pe - 1 : 0);
    os << "  @set_tile_code(" << pe << ", 0, \"pe.csl\", .{\n"
       << "    .memcpy_params = memcpy.get_params(" << pe << "),\n"
       << "    .pe_id = " << pe << ", " << tile << ",\n"
       << "    .send_color = c" << sendC << ", .recv_color = c" << recvC
       << ", .recv_color_f = c" << s << ",\n"
       << "    .xfer_extent = " << rows << " * " << p.cols << ",\n"
       << "  });\n";
  }
  // c0 (x): driven east by the root, consumed by PE 1, forwarded by PE 1..S,
  // consumed by the add — a multicast down the row.
  os << "  @set_color_config(0, 0, c0, "
        ".{ .routes = .{ .rx = .{ RAMP }, .tx = .{ EAST } } });\n";
  for (int pe = 1; pe <= s; ++pe)
    os << "  @set_color_config(" << pe << ", 0, c0, .{ .routes = .{ "
       << ".rx = .{ WEST }, .tx = .{ "
       << (pe == 1 ? "RAMP, EAST" : "EAST") << " } } });\n";
  os << "  @set_color_config(" << addPe << ", 0, c0, "
        ".{ .routes = .{ .rx = .{ WEST }, .tx = .{ RAMP } } });\n";
  // c1..c(S-1): the sublayer chain hops.
  for (int c = 1; c < s; ++c)
    os << "  @set_color_config(" << c << ", 0, c" << c
       << ", .{ .routes = .{ .rx = .{ RAMP }, .tx = .{ EAST } } });\n"
       << "  @set_color_config(" << (c + 1) << ", 0, c" << c
       << ", .{ .routes = .{ .rx = .{ WEST }, .tx = .{ RAMP } } });\n";
  // cS: f(x) from the last sublayer stage to the add.
  os << "  @set_color_config(" << s << ", 0, c" << s
     << ", .{ .routes = .{ .rx = .{ RAMP }, .tx = .{ EAST } } });\n"
     << "  @set_color_config(" << addPe << ", 0, c" << s
     << ", .{ .routes = .{ .rx = .{ WEST }, .tx = .{ RAMP } } });\n";
  if (p.attnRoot)
    os << "  @export_name(\"Q\", [*]f32, true);\n"
       << "  @export_name(\"K\", [*]f32, true);\n"
       << "  @export_name(\"V\", [*]f32, true);\n";
  else
    os << "  @export_name(\"A\", [*]f32, true);\n"
       << "  @export_name(\"B\", [*]f32, true);\n";
  for (int i = 1; i <= s; ++i)
    os << "  @export_name(\"" << resSubHost(p, i) << "\", [*]f32, true);\n";
  os << "  @export_name(\"Y\", [*]f32, true);\n"
     << "  @export_name(\"main\", fn()void);\n"
     << "}\n";
  return out;
}

/// Residual pe.csl: PE 0 produces x and broadcasts it; PE 1..S form the
/// sublayer chain (each receives, computes its stage, sends on); PE S+1
/// receives both x and f(x) (a 2-way barrier) and adds them.
std::string buildResidualPeCsl(const ResidualPlan &p) {
  int s = p.sublayer.size();
  std::string rows = p.attnRoot ? "Tq" : "M";
  std::string cols = p.attnRoot ? "D" : "N";
  std::string out;
  llvm::raw_string_ostream os(out);
  os << "// CerebrasHLO composed residual pipeline — generated, do not edit.\n"
     << "// y = x + f(x).  PE 0: " << (p.attnRoot ? "attention" : "gemm")
     << " root;  PE 1.." << s << ": sublayer f;  PE " << (s + 1)
     << ": @add join.\n"
     << "// A diamond route DAG — x is multicast to f and to the add; the\n"
     << "// intermediates never return to the host (DESIGN.md §3, §12.6).\n\n"
     << "param memcpy_params;\n"
     << "param pe_id: i16;\n"
     << "param " << (p.attnRoot ? "Tq" : "M") << ": i16;\n"
     << "param " << (p.attnRoot ? "Tk" : "K") << ": i16;\n"
     << "param " << (p.attnRoot ? "D" : "N") << ": i16;\n"
     << "param send_color: color;\n"
     << "param recv_color: color;\n"
     << "param recv_color_f: color;\n"
     << "param xfer_extent: i16;\n\n"
     << "const sys_mod = @import_module(\"<memcpy/memcpy>\", memcpy_params);\n"
     << "const math    = @import_module(\"<math>\");\n\n"
     << "const send_oq   = @get_output_queue(2);\n"
     << "const recv_iq   = @get_input_queue(2);\n"
     << "const recv_iq_f = @get_input_queue(3);\n"
     << "const exit_task_id: local_task_id = @get_local_task_id(9);\n"
     << "const rx_task_id:   local_task_id = @get_local_task_id(10);\n"
     << "const rf_task_id:   local_task_id = @get_local_task_id(11);\n"
     << "const eps: f32 = 1.0e-5;\n"
     << "const ADD_PE: i16 = " << (s + 1) << ";\n\n";
  if (p.attnRoot)
    os << "var Q = @zeros([Tq*D]f32);\n"
       << "var K = @zeros([Tk*D]f32);\n"
       << "var V = @zeros([Tk*D]f32);\n"
       << "var Srow = @zeros([Tk]f32);\n";
  else
    os << "var A = @zeros([M*K]f32);\n"
       << "var B = @zeros([K*N]f32);\n";
  for (int i = 1; i <= s; ++i) {
    if (p.sublayer[i - 1].kind == PipeStage::Gemm)
      os << "var W" << i << " = @zeros([" << cols << "*" << cols << "]f32);\n";
    else
      os << "var G" << i << " = @zeros([" << cols << "]f32);\n";
  }
  os << "var Cin  = @zeros([" << rows << "*" << cols
     << "]f32); // received intermediate (x at the add)\n"
     << "var Cout = @zeros([" << rows << "*" << cols
     << "]f32); // this stage's output\n"
     << "var Cf   = @zeros([" << rows << "*" << cols
     << "]f32); // f(x), at the add\n"
     << "var Y    = @zeros([" << rows << "*" << cols << "]f32);\n"
     << "var arrived: i16 = 0;      // join barrier\n\n";
  if (p.attnRoot)
    os << "var Q_ptr: [*]f32 = &Q;\n"
       << "var K_ptr: [*]f32 = &K;\n"
       << "var V_ptr: [*]f32 = &V;\n";
  else
    os << "var A_ptr: [*]f32 = &A;\n"
       << "var B_ptr: [*]f32 = &B;\n";
  for (int i = 1; i <= s; ++i) {
    std::string h = resSubHost(p, i);
    os << "var " << h << "_ptr: [*]f32 = &" << h << ";\n";
  }
  os << "var Y_ptr: [*]f32 = &Y;\n\n";
  if (p.attnRoot)
    emitAttentionComputeFn(os, "stage0", "Q", "K", "V", "Cout", "Tq", "Tk", "D", "Srow");
  else
    emitGemmComputeFn(os, "stage0", "A", "B", "Cout", "M", "K", "N");
  os << "\n";
  // The sublayer stages: each reads Cin, writes Cout (shape-preserving).
  for (int i = 1; i <= s; ++i) {
    std::string fn = "stage" + std::to_string(i);
    if (p.sublayer[i - 1].kind == PipeStage::Gemm)
      emitGemmComputeFn(os, fn, "Cin", "W" + std::to_string(i), "Cout", rows,
                        cols, cols);
    else
      emitRmsNormComputeFn(os, fn, "Cin", "G" + std::to_string(i), "Cout",
                           rows, cols);
    os << "\n";
  }
  emitAddComputeFn(os, "join", "Cin", "Cf", "Y", rows, cols);
  os << "\n"
     << "fn send_stage() void {\n"
     << "  const c_dsd = @get_dsd(mem1d_dsd, "
        ".{ .base_address = &Cout, .extent = xfer_extent });\n"
     << "  const out_dsd = @get_dsd(fabout_dsd, if (@is_arch(\"wse3\")) .{\n"
     << "                    .extent = xfer_extent, .output_queue = send_oq\n"
     << "                  } else .{\n"
     << "                    .fabric_color = send_color, "
        ".extent = xfer_extent,\n"
     << "                    .output_queue = send_oq\n"
     << "                  });\n"
     << "  @fmovs(out_dsd, c_dsd, "
        ".{ .async = true, .activate = exit_task_id });\n"
     << "}\n\n"
     << "fn recv_main() void {\n"
     << "  const c_dsd = @get_dsd(mem1d_dsd, "
        ".{ .base_address = &Cin, .extent = xfer_extent });\n"
     << "  const in_dsd = @get_dsd(fabin_dsd, "
        ".{ .extent = xfer_extent, .input_queue = recv_iq });\n"
     << "  @fmovs(c_dsd, in_dsd, "
        ".{ .async = true, .activate = rx_task_id });\n"
     << "}\n\n"
     << "fn recv_f() void {\n"
     << "  const c_dsd = @get_dsd(mem1d_dsd, "
        ".{ .base_address = &Cf, .extent = xfer_extent });\n"
     << "  const in_dsd = @get_dsd(fabin_dsd, "
        ".{ .extent = xfer_extent, .input_queue = recv_iq_f });\n"
     << "  @fmovs(c_dsd, in_dsd, "
        ".{ .async = true, .activate = rf_task_id });\n"
     << "}\n\n"
     << "fn finish_join() void {\n"
     << "  join();\n"
     << "  sys_mod.unblock_cmd_stream();\n"
     << "}\n\n"
     << "task rx_task() void {\n"
     << "  if (pe_id == ADD_PE) {\n"
     << "    arrived += 1;      // x arrived at the add\n"
     << "    if (arrived == 2) { finish_join(); }\n"
     << "  } else {\n";
  // A sublayer PE: run this PE's stage, then forward its result.
  for (int i = 1; i <= s; ++i)
    os << (i == 1 ? "    if" : "    } else if") << " (pe_id == " << i
       << ") {\n      stage" << i << "();\n";
  os << "    }\n"
     << "    send_stage();\n"
     << "  }\n"
     << "}\n\n"
     << "task rf_task() void {\n"
     << "  arrived += 1;        // f(x) arrived at the add\n"
     << "  if (arrived == 2) { finish_join(); }\n"
     << "}\n\n"
     << "task exit_task() void {\n"
     << "  sys_mod.unblock_cmd_stream();\n"
     << "}\n\n"
     << "fn main() void {\n"
     << "  if (pe_id == 0) {\n"
     << "    stage0();          // x -> Cout\n"
     << "    send_stage();      // broadcast x\n"
     << "  } else if (pe_id == ADD_PE) {\n"
     << "    recv_main();       // x\n"
     << "    recv_f();          // f(x)\n"
     << "  } else {\n"
     << "    recv_main();       // a sublayer stage's input\n"
     << "  }\n"
     << "}\n\n"
     << "comptime {\n"
     << "  @bind_local_task(exit_task, exit_task_id);\n"
     << "  @bind_local_task(rx_task, rx_task_id);\n"
     << "  @bind_local_task(rf_task, rf_task_id);\n"
     << "  @initialize_queue(send_oq,\n"
     << "                    if (@is_arch(\"wse3\")) .{ .color = send_color } "
        "else .{});\n"
     << "  @initialize_queue(recv_iq, .{ .color = recv_color });\n"
     << "  @initialize_queue(recv_iq_f, .{ .color = recv_color_f });\n";
  if (p.attnRoot)
    os << "  @export_symbol(Q_ptr, \"Q\");\n"
       << "  @export_symbol(K_ptr, \"K\");\n"
       << "  @export_symbol(V_ptr, \"V\");\n";
  else
    os << "  @export_symbol(A_ptr, \"A\");\n"
       << "  @export_symbol(B_ptr, \"B\");\n";
  for (int i = 1; i <= s; ++i) {
    std::string h = resSubHost(p, i);
    os << "  @export_symbol(" << h << "_ptr, \"" << h << "\");\n";
  }
  os << "  @export_symbol(Y_ptr, \"Y\");\n"
     << "  @export_symbol(main);\n"
     << "}\n";
  return out;
}

/// The residual manifest: root inputs on PE 0, each sublayer stage's host
/// parameter on its PE, the joined Y from PE S+1.
std::string buildResidualManifest(const ResidualPlan &p) {
  int s = p.sublayer.size();
  std::string out;
  llvm::raw_string_ostream os(out);
  os << "{\n"
     << "  \"arch\": \"wse3\",\n"
     << "  \"kernel\": \"pipeline\",\n"
     << "  \"launch\": \"main\",\n"
     << "  \"cslc_params\": \"";
  if (p.attnRoot)
    os << "Tq:" << p.rows << ",Tk:" << p.k0 << ",D:" << p.cols;
  else
    os << "M:" << p.rows << ",K:" << p.k0 << ",N:" << p.cols;
  os << "\",\n"
     << "  \"fabric_dims\": [" << (s + 11) << ", 3],\n"
     << "  \"fabric_offsets\": [4, 1],\n"
     << "  \"device_dtype\": \"f32\",\n"
     << "  \"inputs\": [\n";
  if (p.attnRoot)
    os << "    { \"name\": \"Q\", \"shape\": [" << p.rows << ", " << p.cols
       << "], \"dtype\": \"f32\", \"pe\": [0, 0] },\n"
       << "    { \"name\": \"K\", \"shape\": [" << p.k0 << ", " << p.cols
       << "], \"dtype\": \"f32\", \"pe\": [0, 0] },\n"
       << "    { \"name\": \"V\", \"shape\": [" << p.k0 << ", " << p.cols
       << "], \"dtype\": \"f32\", \"pe\": [0, 0] }";
  else
    os << "    { \"name\": \"A\", \"shape\": [" << p.rows << ", " << p.k0
       << "], \"dtype\": \"f32\", \"pe\": [0, 0] },\n"
       << "    { \"name\": \"B\", \"shape\": [" << p.k0 << ", " << p.cols
       << "], \"dtype\": \"f32\", \"pe\": [0, 0] }";
  for (int i = 1; i <= s; ++i) {
    std::string h = resSubHost(p, i);
    if (p.sublayer[i - 1].kind == PipeStage::Gemm)
      os << ",\n    { \"name\": \"" << h << "\", \"shape\": [" << p.cols
         << ", " << p.cols << "], \"dtype\": \"f32\", \"pe\": [" << i
         << ", 0] }";
    else
      os << ",\n    { \"name\": \"" << h << "\", \"shape\": [" << p.cols
         << "], \"dtype\": \"f32\", \"pe\": [" << i << ", 0] }";
  }
  os << "\n  ],\n"
     << "  \"outputs\": [\n"
     << "    { \"name\": \"Y\", \"shape\": [" << p.rows << ", " << p.cols
     << "], \"dtype\": \"f32\", \"pe\": [" << (s + 1) << ", 0] }\n"
     << "  ]\n}\n";
  return out;
}

/// Emit a composed residual pipeline: y = x + f(x).
FailureOr<EmitResult> emitResidualPipeline(ArrayRef<RectOp> rects,
                                           ArrayRef<KernelOp> ks,
                                           ProgramOp program) {
  (void)rects;
  auto dt = [](Value v) { return dyn_cast<DTensorType>(v.getType()); };
  ResidualPlan plan;

  KernelOp root = ks[0];
  if (root.getCallee() == "gemm") {
    if (root.getInputs().size() != 2) {
      root.emitOpError("residual @gemm root expects 2 inputs");
      return failure();
    }
    DTensorType a = dt(root.getInputs()[0]), b = dt(root.getInputs()[1]);
    if (!a || !b || a.getShape().size() != 2 || b.getShape().size() != 2 ||
        !a.getElementType().isF32() || !b.getElementType().isF32() ||
        a.getShape()[1] != b.getShape()[0]) {
      root.emitOpError("residual @gemm root operands must be f32 2-D dtensors "
                       "forming a valid A@B");
      return failure();
    }
    plan.attnRoot = false;
    plan.rows = a.getShape()[0];
    plan.k0 = a.getShape()[1];
    plan.cols = b.getShape()[1];
  } else if (root.getCallee() == "attention") {
    if (root.getInputs().size() != 3) {
      root.emitOpError("residual @attention root expects 3 inputs");
      return failure();
    }
    DTensorType q = dt(root.getInputs()[0]), kk = dt(root.getInputs()[1]),
                v = dt(root.getInputs()[2]);
    for (DTensorType t : {q, kk, v})
      if (!t || t.getShape().size() != 2 || !t.getElementType().isF32()) {
        root.emitOpError("residual @attention operands must be f32 2-D "
                         "dtensors");
        return failure();
      }
    if (kk.getShape()[1] != q.getShape()[1] ||
        v.getShape()[0] != kk.getShape()[0] ||
        v.getShape()[1] != q.getShape()[1]) {
      root.emitOpError("residual @attention shapes must be Q[Tq,D] K[Tk,D] "
                       "V[Tk,D]");
      return failure();
    }
    plan.attnRoot = true;
    plan.rows = q.getShape()[0];
    plan.k0 = kk.getShape()[0];
    plan.cols = q.getShape()[1];
  } else {
    program.emitOpError("residual root must be @gemm or @attention");
    return failure();
  }

  // The sublayer f is a chain of S = n-2 stages, each shape-preserving so
  // x + f(x) is well-defined. Each stage's input 1 is a host parameter.
  int s = static_cast<int>(ks.size()) - 2;
  for (int i = 1; i <= s; ++i) {
    KernelOp sub = ks[i];
    if (sub.getInputs().size() != 2) {
      sub.emitOpError("residual sublayer stage expects 2 inputs (the "
                      "intermediate and a host parameter)");
      return failure();
    }
    DTensorType host = dt(sub.getInputs()[1]);
    if (sub.getCallee() == "rmsnorm") {
      if (!host || host.getShape().size() != 1 ||
          host.getShape()[0] != plan.cols) {
        sub.emitOpError("residual @rmsnorm gamma must be a 1-D dtensor of "
                        "the tensor width");
        return failure();
      }
      plan.sublayer.push_back({PipeStage::Rmsnorm, plan.cols});
    } else if (sub.getCallee() == "gemm") {
      if (!host || host.getShape().size() != 2 ||
          host.getShape()[0] != plan.cols ||
          host.getShape()[1] != plan.cols || !host.getElementType().isF32()) {
        sub.emitOpError("residual @gemm sublayer weight must be a square f32 "
                        "dtensor [cols, cols] (it must preserve the shape)");
        return failure();
      }
      plan.sublayer.push_back({PipeStage::Gemm, plan.cols});
    } else {
      sub.emitOpError("residual sublayer stages must be @gemm or @rmsnorm");
      return failure();
    }
  }
  // The residual composer uses S+1 colors (the multicast cx, S-1 sublayer
  // hops, cf); reject a sublayer that would exceed the 24-color WSE budget.
  if (static_cast<int>(plan.sublayer.size()) + 1 > 24) {
    program.emitOpError("residual sublayer needs ")
        << (plan.sublayer.size() + 1)
        << " colors, exceeding the 24-color WSE budget";
    return failure();
  }

  EmitResult result;
  result.layoutCsl = buildResidualLayoutCsl(plan);
  result.peCsl = buildResidualPeCsl(plan);
  result.manifestJson = buildResidualManifest(plan);
  result.sourcemapJson =
      std::string("{\n  \"entries\": [\n    { \"file\": \"pe.csl\", "
                  "\"line\": 1, \"fabric_op\": \"fabric.program\", "
                  "\"fabric_loc\": \"") +
      jsonEscape(locStr(program)) +
      "\", \"detail\": \"residual y = x + f(x)\" }\n  ]\n}\n";
  return result;
}

/// Emit a composed on-fabric N-stage *linear* pipeline. Stage 0 is @gemm or
/// @attention; stages 1..N-1 are @gemm or @rmsnorm. The composer threads the
/// tensor shape through the stages (a gemm re-projects the width, rmsnorm
/// preserves it) and generates the composed CSL onto a 1xN PE row with N-1
/// routed hop colors (DESIGN.md §12.6).
FailureOr<EmitResult> emitLinearPipeline(ArrayRef<RectOp> rects,
                                         ArrayRef<KernelOp> ks,
                                         ProgramOp program, int tiles = 1) {
  int n = static_cast<int>(rects.size());
  // The linear composer assigns one color per hop; reject a chain that would
  // exceed the 24-color WSE budget (the generic composer, which reuses colors
  // across non-overlapping routes, has no such limit).
  if (n - 1 > 24) {
    program.emitOpError("linear pipeline needs ")
        << (n - 1) << " hop colors, exceeding the 24-color WSE budget";
    return failure();
  }
  auto dt = [](Value v) { return dyn_cast<DTensorType>(v.getType()); };

  PipePlan plan;
  plan.n = n;
  plan.stages.resize(n);

  // ---- stage 0: @gemm or @attention establishes [rows x cols] ----
  KernelOp k0 = ks[0];
  if (k0.getCallee() == "gemm") {
    if (k0.getInputs().size() != 2) {
      k0.emitOpError("pipeline @gemm expects 2 inputs");
      return failure();
    }
    DTensorType a = dt(k0.getInputs()[0]), b = dt(k0.getInputs()[1]);
    if (!a || !b || a.getShape().size() != 2 || b.getShape().size() != 2 ||
        !a.getElementType().isF32() || !b.getElementType().isF32()) {
      k0.emitOpError("pipeline @gemm operands must be f32 2-D dtensors");
      return failure();
    }
    if (a.getShape()[1] != b.getShape()[0]) {
      k0.emitOpError("pipeline @gemm operand shapes are not a valid A@B");
      return failure();
    }
    plan.rows = a.getShape()[0];
    plan.k0 = a.getShape()[1];
    plan.stages[0] = {PipeStage::Gemm, b.getShape()[1]};
  } else if (k0.getCallee() == "attention") {
    if (k0.getInputs().size() != 3) {
      k0.emitOpError("pipeline @attention expects 3 inputs");
      return failure();
    }
    DTensorType q = dt(k0.getInputs()[0]), k = dt(k0.getInputs()[1]),
                v = dt(k0.getInputs()[2]);
    for (DTensorType t : {q, k, v})
      if (!t || t.getShape().size() != 2 || !t.getElementType().isF32()) {
        k0.emitOpError("pipeline @attention operands must be f32 2-D dtensors");
        return failure();
      }
    int64_t tq = q.getShape()[0], d = q.getShape()[1], tk = k.getShape()[0];
    if (k.getShape()[1] != d || v.getShape()[0] != tk ||
        v.getShape()[1] != d) {
      k0.emitOpError("pipeline @attention shapes must be Q[Tq,D] K[Tk,D] "
                     "V[Tk,D]");
      return failure();
    }
    plan.rows = tq;
    plan.k0 = tk;
    plan.stages[0] = {PipeStage::Attention, d};
  } else {
    program.emitOpError("pipeline stage 0 must be @gemm or @attention");
    return failure();
  }

  // ---- stages 1..n-1: @gemm or @rmsnorm, shape threaded from the previous ----
  for (int i = 1; i < n; ++i) {
    KernelOp ki = ks[i];
    int64_t prevCols = plan.stages[i - 1].outCols;
    if (ki.getInputs().size() != 2) {
      ki.emitOpError("pipeline stage kernel expects 2 inputs (the streamed "
                     "intermediate and a host parameter)");
      return failure();
    }
    DTensorType streamed = dt(ki.getInputs()[0]);
    DTensorType host = dt(ki.getInputs()[1]);
    if (!streamed || streamed.getShape().size() != 2 ||
        streamed.getShape()[0] != plan.rows ||
        streamed.getShape()[1] != prevCols) {
      ki.emitOpError("pipeline stage input 0 must be the previous stage's "
                     "result");
      return failure();
    }
    if (ki.getCallee() == "rmsnorm") {
      if (!host || host.getShape().size() != 1 ||
          host.getShape()[0] != prevCols) {
        ki.emitOpError("pipeline @rmsnorm gamma must be a 1-D dtensor of the "
                       "stage width");
        return failure();
      }
      plan.stages[i] = {PipeStage::Rmsnorm, prevCols};
    } else if (ki.getCallee() == "gemm") {
      if (!host || host.getShape().size() != 2 ||
          host.getShape()[0] != prevCols || !host.getElementType().isF32()) {
        ki.emitOpError("pipeline @gemm weight must be an f32 2-D dtensor "
                       "[prevCols, newCols]");
        return failure();
      }
      plan.stages[i] = {PipeStage::Gemm, host.getShape()[1]};
    } else {
      ki.emitOpError("pipeline stages 1..N-1 must be @gemm or @rmsnorm");
      return failure();
    }
  }

  // Row replication (DESIGN.md §17.5 step 5): a uniformly `[T,1]`-sharded
  // chain runs on T independent PE rows, each computing rows/T rows.
  plan.tiles = tiles;
  if (tiles > 1 && plan.rows % tiles != 0) {
    program.emitOpError("row-replicated pipeline: the row count ")
        << plan.rows << " is not divisible by the tile count " << tiles;
    return failure();
  }

  EmitResult result;
  // Generate the composed CSL by splicing each stage's kernel body into the
  // composed-program skeleton (DESIGN.md §12.6) — not a fixed template.
  result.layoutCsl = buildComposedPipelineLayoutCsl(plan);
  result.peCsl = buildComposedPipelinePeCsl(plan);
  result.manifestJson = buildPipelineManifest(plan);
  std::string desc;
  for (int i = 0; i < n; ++i) {
    if (i)
      desc += "->";
    desc += plan.stages[i].kind == PipeStage::Gemm        ? "gemm"
            : plan.stages[i].kind == PipeStage::Attention ? "attention"
                                                          : "rmsnorm";
  }
  result.sourcemapJson =
      std::string("{\n  \"entries\": [\n    { \"file\": \"pe.csl\", "
                  "\"line\": 1, \"fabric_op\": \"fabric.program\", "
                  "\"fabric_loc\": \"") +
      jsonEscape(locStr(program)) + "\", \"detail\": \"pipeline " + desc +
      "\" }\n  ]\n}\n";
  return result;
}

//===-- @fused stages ----------------------------------------------------===//

/// A @fused rectangle runs front-end-generated straight-line CSL: the
/// StableHLO generic lowering (CerebrasStableHLO) hands over the whole
/// stage as two string attributes, `csl_decls` (module-scope buffers) and
/// `csl_body` (the stage function's body), and the composer only splices
/// them in. Placeholders resolved here:
///   `@@PE@@`    the rectangle's index (its `pe_id`),
///   `@@IN<k>@@` operand k's buffer — a dist's host buffer or a route's
///               Cin_a/Cin_b/Cin_c,
///   `@@OUT@@`   the stage result buffer (Cout).
/// Any other `@@...@@` token is a typed error, never silently left in.
static LogicalResult emitFusedStage(raw_ostream &os, StringRef fn, KernelOp k,
                                    ArrayRef<std::string> ins, int pe) {
  auto decls = k->getAttrOfType<StringAttr>("csl_decls");
  auto body = k->getAttrOfType<StringAttr>("csl_body");
  if (!body) {
    k.emitOpError("@fused kernel needs a csl_body string attribute");
    return failure();
  }
  bool ok = true;
  auto subst = [&](StringRef src) {
    std::string out;
    out.reserve(src.size());
    size_t pos = 0;
    while (true) {
      size_t a = src.find("@@", pos);
      if (a == StringRef::npos) {
        out += src.substr(pos).str();
        break;
      }
      size_t b = src.find("@@", a + 2);
      if (b == StringRef::npos) {
        ok = false;
        break;
      }
      out += src.substr(pos, a - pos).str();
      StringRef tok = src.substr(a + 2, b - a - 2);
      unsigned idx = 0;
      if (tok == "PE")
        out += std::to_string(pe);
      else if (tok == "OUT")
        out += "Cout";
      else if (tok.consume_front("IN") && !tok.getAsInteger(10, idx) &&
               idx < ins.size())
        out += ins[idx];
      else
        ok = false;
      pos = b + 2;
    }
    return out;
  };
  std::string d = decls ? subst(decls.getValue()) : std::string();
  std::string b = subst(body.getValue());
  if (!ok) {
    k.emitOpError("@fused kernel CSL has an unresolved @@placeholder@@");
    return failure();
  }
  os << "// stage body: fused region (generated by the front end)\n" << d
     << "fn " << fn << "() void {\n" << b << "}\n";
  return success();
}

/// First of the three fabric colors an SPMD group's chain uses (gc0, gc1:
/// the forward chain, alternating by rank parity; gc2: the broadcast back).
/// A program with SPMD groups has no fabric.route, so these never collide
/// with route colors.
static constexpr int kGrpColor0 = 8;

/// The SPMD group primitive spliced into pe.csl when a program has an SPMD
/// @fused kernel (DESIGN.md §12.7); `grp_rank` is a run-time variable set by
/// main() from the PE's coordinates. `grp_bcast(src, s, dst, n)` copies the
/// n 32-bit words at `src` on rank s into `dst` on every rank of the group:
/// rank s sends them down the forward chain (each rank in between forwards
/// them fabric to fabric), the last rank stores them and broadcasts them
/// back to all the others on gc2 — two pipelined streams, about 2n + 2P
/// cycles. Every rank of the group calls it with the same s and n, in the
/// same order; the code is synchronous, so the group stays in lockstep and
/// a round's data never overtakes the previous one's (both streams are
/// FIFO). rank s also receives its own words back unless it is the last.
/// `grp_send_next` / `grp_recv_prev` move n words one hop down the forward
/// chain (a chain reduction: each rank receives its predecessor's words,
/// combines, sends on); all ranks must agree on which ranks send.
static const char *kGrpPrimitives = R"CSL(
// ---- SPMD group primitives (CerebrasHLO graph composer) ----
const g_oq_e = @get_output_queue(5);
const g_iq_e = @get_input_queue(5);
const g_oq_b = @get_output_queue(6);
const g_iq_b = @get_input_queue(6);
const g_oq_w = @get_output_queue(7);
const g_iq_w = @get_input_queue(7);
var g_dummy = @zeros([1]u32);

fn grp_bcast(src: [*]u32, s: i16, dst: [*]u32, n: i16) void {
  if (grp_size == 1) {
    for (@range(i16, n)) |i| { dst[i] = src[i]; }
    return;
  }
  const last = grp_size - 1;
  var fin = @get_dsd(fabin_dsd, .{ .extent = 1, .input_queue = g_iq_e });
  fin = @set_dsd_length(fin, @bitcast(u16, n));
  var fout = @get_dsd(fabout_dsd, .{ .extent = 1, .output_queue = g_oq_e });
  fout = @set_dsd_length(fout, @bitcast(u16, n));
  var bin = @get_dsd(fabin_dsd, .{ .extent = 1, .input_queue = g_iq_b });
  bin = @set_dsd_length(bin, @bitcast(u16, n));
  var bout = @get_dsd(fabout_dsd, .{ .extent = 1, .output_queue = g_oq_b });
  bout = @set_dsd_length(bout, @bitcast(u16, n));
  var msrc = @get_dsd(mem1d_dsd, .{ .base_address = &g_dummy, .extent = 1 });
  msrc = @set_dsd_base_addr(msrc, src);
  msrc = @set_dsd_length(msrc, @bitcast(u16, n));
  var mdst = @get_dsd(mem1d_dsd, .{ .base_address = &g_dummy, .extent = 1 });
  mdst = @set_dsd_base_addr(mdst, dst);
  mdst = @set_dsd_length(mdst, @bitcast(u16, n));
  if (grp_rank == s) {
    if (grp_rank < last) {
      @mov32(fout, msrc);
    } else {
      @mov32(bout, msrc);
      @mov32(mdst, msrc);
    }
  } else if (grp_rank > s and grp_rank < last) {
    @mov32(fout, fin);
  }
  if (grp_rank == last and s < last) {
    @mov32(mdst, fin);
    @mov32(bout, mdst);
  }
  if (grp_rank < last) {
    @mov32(mdst, bin);
  }
}

// The n words at src to the next rank of the group (forward chain).
fn grp_send_next(src: [*]u32, n: i16) void {
  var fout = @get_dsd(fabout_dsd, .{ .extent = 1, .output_queue = g_oq_e });
  fout = @set_dsd_length(fout, @bitcast(u16, n));
  var msrc = @get_dsd(mem1d_dsd, .{ .base_address = &g_dummy, .extent = 1 });
  msrc = @set_dsd_base_addr(msrc, src);
  msrc = @set_dsd_length(msrc, @bitcast(u16, n));
  @mov32(fout, msrc);
}

// n words from the previous rank of the group into dst.
fn grp_recv_prev(dst: [*]u32, n: i16) void {
  var fin = @get_dsd(fabin_dsd, .{ .extent = 1, .input_queue = g_iq_e });
  fin = @set_dsd_length(fin, @bitcast(u16, n));
  var mdst = @get_dsd(mem1d_dsd, .{ .base_address = &g_dummy, .extent = 1 });
  mdst = @set_dsd_base_addr(mdst, dst);
  mdst = @set_dsd_length(mdst, @bitcast(u16, n));
  @mov32(mdst, fin);
}

// Rank s's n words into dst on every rank of the segment [lo, hi) of
// consecutive ranks holding the caller (s in it): down the forward chain
// to hi - 1 and up the backward chain to lo, each rank storing and passing
// them on. Segments are independent: every rank of a segment calls it with
// the same s, n, lo, hi in the same order; ranks of other segments may be
// in other calls.
fn grp_bcast_seg(src: [*]u32, s: i16, dst: [*]u32, n: i16, lo: i16, hi: i16) void {
  var mdst = @get_dsd(mem1d_dsd, .{ .base_address = &g_dummy, .extent = 1 });
  mdst = @set_dsd_base_addr(mdst, dst);
  mdst = @set_dsd_length(mdst, @bitcast(u16, n));
  var fout = @get_dsd(fabout_dsd, .{ .extent = 1, .output_queue = g_oq_e });
  fout = @set_dsd_length(fout, @bitcast(u16, n));
  var wout = @get_dsd(fabout_dsd, .{ .extent = 1, .output_queue = g_oq_w });
  wout = @set_dsd_length(wout, @bitcast(u16, n));
  if (grp_rank == s) {
    var msrc = @get_dsd(mem1d_dsd, .{ .base_address = &g_dummy, .extent = 1 });
    msrc = @set_dsd_base_addr(msrc, src);
    msrc = @set_dsd_length(msrc, @bitcast(u16, n));
    @mov32(mdst, msrc);
    if (grp_rank < hi - 1) { @mov32(fout, msrc); }
    if (grp_rank > lo) { @mov32(wout, msrc); }
  } else if (grp_rank > s) {
    var fin = @get_dsd(fabin_dsd, .{ .extent = 1, .input_queue = g_iq_e });
    fin = @set_dsd_length(fin, @bitcast(u16, n));
    @mov32(mdst, fin);
    if (grp_rank < hi - 1) { @mov32(fout, mdst); }
  } else {
    var win = @get_dsd(fabin_dsd, .{ .extent = 1, .input_queue = g_iq_w });
    win = @set_dsd_length(win, @bitcast(u16, n));
    @mov32(mdst, win);
    if (grp_rank > lo) { @mov32(wout, mdst); }
  }
}
)CSL";

//===-- Generic graph composer -------------------------------------------===//

/// A topology-agnostic composer. It places rect i on PE i (program order, so
/// every fabric.route flows east), assigns one color per route, and emits each
/// PE's recv/kernel/send generically — subsuming the special-case composers.
/// Kernels are @gemm/@rmsnorm/@add; each PE has at most 2 incoming and 2
/// outgoing routes. This is the general arbitrary-DAG composer of DESIGN §12.6.
FailureOr<EmitResult> emitGraphPipeline(ArrayRef<RectOp> rects,
                                        ArrayRef<KernelOp> ks,
                                        ProgramOp program, int tiles = 1) {
  // Local non-const copies — Op accessors are not const-qualified.
  SmallVector<RectOp> Rects(rects.begin(), rects.end());
  SmallVector<KernelOp> Ks(ks.begin(), ks.end());
  int n = static_cast<int>(Rects.size());
  auto dt = [](Value v) { return dyn_cast<DTensorType>(v.getType()); };

  // Row replication (DESIGN.md §17.5 step 5): when the program is uniformly
  // `shard [T,1]`, the whole rectangle graph runs on T independent PE bands,
  // each handling rows/T rows. `rowsOf` is a dtensor's per-band leading
  // extent — divided by T when the dtensor is row-sharded, unchanged
  // otherwise (a weight, a 1-D gamma, a replicated K/V).
  int T = tiles;
  auto rowsOf = [&](DTensorType t) -> int64_t {
    int64_t r = t.getShape()[0];
    return rowShardFactor(t) > 0 ? r / T : r;
  };
  if (T > 1) {
    LogicalResult divok = success();
    program.walk([&](Operation *op) {
      for (Value v : op->getResults())
        if (auto d = dyn_cast<DTensorType>(v.getType()))
          if (rowShardFactor(d) > 0 && d.getShape()[0] % T != 0) {
            op->emitOpError("row-replicated graph: row count ")
                << d.getShape()[0] << " is not divisible by the tile count "
                << T;
            divok = failure();
          }
    });
    if (failed(divok))
      return failure();
  }
  auto rectOf = [&](Operation *op) -> int {
    for (int i = 0; i < n; ++i)
      if (Rects[i].getOperation()->isProperAncestor(op))
        return i;
    return -1;
  };
  auto rectProducing = [&](Value v) -> int {
    for (int i = 0; i < n; ++i)
      if (Rects[i].getOperation()->getNumResults() &&
          Rects[i].getOperation()->getResult(0) == v)
        return i;
    return -1;
  };

  // ---- routes: one color per fabric.route, all flowing east ----
  SmallVector<RouteOp> routeOps;
  program.getBody().walk([&](RouteOp r) { routeOps.push_back(r); });
  int R = static_cast<int>(routeOps.size());
  SmallVector<int> rSrc(R), rDst(R);
  SmallVector<int64_t> rElems(R);
  auto routeOfVal = [&](Value v) -> int {
    Operation *d = v.getDefiningOp();
    for (int j = 0; j < R; ++j)
      if (routeOps[j].getOperation() == d)
        return j;
    return -1;
  };
  for (int j = 0; j < R; ++j) {
    RouteOp rt = routeOps[j];
    rSrc[j] = rectProducing(rt.getSource());
    int dst = -1;
    for (Operation *u : rt.getResult().getUsers())
      if (int b = rectOf(u); b >= 0)
        dst = b;
    rDst[j] = dst;
    DTensorType t = dt(rt.getSource());
    if (!t) {
      rt.emitOpError("graph composer routes need a dtensor source");
      return failure();
    }
    if (t.getShape().size() == 1) {
      // 1-D dtensor: treat as `[shape[0], 1]` for element-count purposes.
      // The composer's per-PE buffers and routing are flat anyway.
      rElems[j] = t.getShape()[0];
    } else if (t.getShape().size() == 2) {
      rElems[j] = rowsOf(t) * t.getShape()[1];
    } else {
      // Rank ≥ 3: compute the total flat element count. Treating
      // higher-rank dtensors as flat memory is fine for routing
      // (the per-PE compute knows what to do with the bytes).
      int64_t n = 1;
      for (int64_t d : t.getShape()) n *= d;
      rElems[j] = n;
    }
    if (rSrc[j] < 0 || rDst[j] < 0 || rSrc[j] >= rDst[j]) {
      rt.emitOpError("graph composer expects program-order (east-flowing) "
                     "routes");
      return failure();
    }
  }

  // ---- SPMD groups (DESIGN.md §12.7) ----
  // A @fused kernel with `spmd_ranks = P` runs the same stage on P PEs —
  // ranks 0..P-1, consecutive on the snake — that exchange data through the
  // group primitives (grp_bcast). Its host inputs and its result may be
  // split across the ranks (`spmd_in` / `spmd_out`). Rect i occupies snake
  // positions pos0[i] .. pos0[i] + ranks[i] - 1.
  SmallVector<int> ranks(n, 1), pos0(n, 0);
  bool anySpmd = false;
  for (int i = 0; i < n; ++i)
    if (auto a = Ks[i]->getAttrOfType<IntegerAttr>("spmd_ranks")) {
      if (Ks[i].getCallee() != "fused" || a.getInt() < 1 ||
          a.getInt() > 4096) {
        Ks[i].emitOpError("spmd_ranks must be 1..4096 on a @fused kernel");
        return failure();
      }
      ranks[i] = static_cast<int>(a.getInt());
      anySpmd |= ranks[i] > 1;
    }
  if (anySpmd && (R > 0 || T > 1)) {
    program.emitOpError("SPMD groups take no fabric.route and no row "
                        "replication (DESIGN.md §12.7)");
    return failure();
  }
  int npe = 0;
  for (int i = 0; i < n; ++i) {
    pos0[i] = npe;
    npe += ranks[i];
  }

  // ---- per-rect: incoming (operand order) / outgoing route lists ----
  SmallVector<SmallVector<int>> inR(n), outR(n);
  for (int j = 0; j < R; ++j)
    outR[rSrc[j]].push_back(j);
  for (int i = 0; i < n; ++i) {
    // A kernel can reference the same incoming route from multiple
    // operand slots (e.g. `@mul(%r, %r)` for an `x * x` rect). The
    // route only delivers data once; counting it twice inflates the
    // PE's `expected` arrival count and the per-PE program hangs
    // waiting for a phantom second arrival. Dedupe by route index so
    // the actual arrival count matches the physical routing.
    for (Value op : Ks[i].getInputs())
      if (int j = routeOfVal(op); j >= 0) {
        bool dup = false;
        for (int k : inR[i]) if (k == j) { dup = true; break; }
        if (!dup) inR[i].push_back(j);
      }
  }
  for (int i = 0; i < n; ++i)
    if (inR[i].size() > 3 || outR[i].size() > 3) {
      Rects[i].emitOpError("graph composer supports at most 3 incoming and 3 "
                           "outgoing routes per rectangle");
      return failure();
    }

  // ---- per-rect: kernel kind, shapes, operand buffers, host dists ----
  struct DistInfo {
    std::string name;
    int64_t r, c; // c == 0 for a 1-D dtensor — the per-band extents
    int pe;
    std::string dtype; // host dtype: "f32" or "bf16"
    bool rowTiled;     // its leading dim is split across the T replica bands
    // Original input dtensor shape (rank-N). Used by the manifest emit
    // so the host shape matches what JAX expects, even when the per-PE
    // layout is just rows × cols.
    SmallVector<int64_t> shape;
    // An input of an SPMD group: its split across the ranks (`spmd_in`).
    DictionaryAttr spmd;
  };
  SmallVector<DistInfo> dists;
  SmallVector<std::string> op0(n), op1(n), op2(n);
  SmallVector<SmallVector<std::string>> fusedIn(n); // @fused operand buffers
  SmallVector<int64_t> outRows(n), outCols(n), gemmK(n, 0), gemmB(n, 1),
                       attnTk(n, 0);
  SmallVector<int64_t> inElems(n, 0); // operand-0 element count (@broadcast)
  SmallVector<std::string> actKind(n); // op_kind of an @activation kernel
  SmallVector<float> actScalar(n, 0.0f); // scalar_val for scalar_* op_kinds
  SmallVector<SmallVector<int64_t>> sliceWin(n); // {r0,rs,c0,cs,inCols}
  SmallVector<int64_t> concatAx(n, 0);           // @concat join axis
  SmallVector<SmallVector<int64_t>> transPerm(n), transInShape(n); // @transpose
  SmallVector<int64_t> bcastMode(n, 0);  // @broadcast tiling mode
  SmallVector<std::string> redKind(n);   // @reduce kind
  SmallVector<SmallVector<int64_t>> padParams(n);     // [rowLo,rowHi,colLo,colHi]
  SmallVector<float> padVal(n, 0.0f);                 // @pad constant value
  SmallVector<SmallVector<int64_t>> revShape(n), revFlip(n); // @reverse
  SmallVector<int64_t> oneHotN(n, 0);                 // @one_hot class count
  SmallVector<bool> outSharded(n, false);
  SmallVector<bool> outIs1D(n, false);
  // Original output dtensor shape (rank-N). Used to report the right
  // shape in the manifest output even when outRows × outCols flattens it.
  SmallVector<SmallVector<int64_t>> outShape(n);
  for (int i = 0; i < n; ++i) {
    StringRef callee = Ks[i].getCallee();
    if (callee != "gemm" && callee != "rmsnorm" && callee != "layernorm" &&
        callee != "add" && callee != "gelu" && callee != "attention" &&
        callee != "sub" && callee != "mul" && callee != "div" &&
        callee != "softmax" && callee != "log_softmax" &&
        callee != "relu_grad" && callee != "swiglu" &&
        callee != "reshape" && callee != "transpose" &&
        callee != "broadcast" && callee != "activation" &&
        callee != "rope" && callee != "slice" && callee != "concat" &&
        callee != "gather" && callee != "scatter" && callee != "reduce" &&
        callee != "select" && callee != "clamp" && callee != "pad" &&
        callee != "reverse" && callee != "one_hot" && callee != "qks" &&
        callee != "rms_scale" && callee != "fused") {
      Ks[i].emitOpError("graph composer kernels must be @gemm/@rmsnorm/"
                        "@layernorm/@add/@sub/@mul/@div/@gelu/@softmax/"
                        "@swiglu/@reduce/@reshape/@transpose/@broadcast/"
                        "@activation/@rope/@slice/@concat/@gather/@scatter/"
                        "@select/@clamp/@pad/@reverse/@one_hot/@qks/"
                        "@rms_scale/@attention/@fused");
      return failure();
    }
    DTensorType ot = dt(Ks[i].getOutputs()[0]);
    if (!ot) {
      Ks[i].emitOpError("graph composer kernel output must be a dtensor");
      return failure();
    }
    outShape[i].assign(ot.getShape().begin(), ot.getShape().end());
    if (ot.getShape().size() == 1) {
      // Treat 1-D outputs (e.g. @reduce(axis=-1) producing `[N]`) as
      // `[N, 1]` for the rest of the per-PE layout. Element count and
      // routing math is unaffected; the per-PE buffer is just flat.
      // The manifest still reports the original 1-D shape, so the host
      // sees the tensor JAX expects.
      outRows[i] = rowsOf(ot);
      outCols[i] = 1;
      outIs1D[i] = true;
    } else if (ot.getShape().size() == 2) {
      outRows[i] = rowsOf(ot); // per-band row count
      outCols[i] = ot.getShape()[1];
    } else {
      // Rank ≥ 3 (e.g. Flax MHA's `[1, T, 1, D]` after a batched
      // dot_general). Flatten leading dims into rows; last dim is cols.
      int64_t rows = 1;
      for (size_t k = 0; k < ot.getShape().size() - 1; ++k)
        rows *= ot.getShape()[k];
      outRows[i] = rows;
      outCols[i] = ot.getShape().back();
    }
    outSharded[i] = rowShardFactor(ot) > 0;
    // gelu/softmax, the activation kernel, the shape ops and slice are
    // unary; attention and rope are ternary; concat is variadic (2 or 3);
    // the rest are binary.
    bool unary = callee == "gelu" || callee == "softmax" ||
                 callee == "log_softmax" ||
                 callee == "reshape" || callee == "transpose" ||
                 callee == "broadcast" || callee == "activation" ||
                 callee == "slice" || callee == "reduce" ||
                 callee == "pad" || callee == "reverse" ||
                 callee == "one_hot";
    bool ternary = callee == "attention" || callee == "rope" ||
                   callee == "scatter" || callee == "select" ||
                   callee == "clamp" || callee == "rms_scale" ||
                   callee == "layernorm";
    bool quaternary = callee == "swiglu";
    // @fused carries its own straight-line CSL (see emitFusedStage) and
    // takes any number of host dists plus up to three routes.
    unsigned arity = callee == "concat" || callee == "fused"
                                          ? Ks[i].getInputs().size()
                     : unary              ? 1
                     : ternary            ? 3
                     : quaternary         ? 4
                                          : 2;
    if (Ks[i].getInputs().size() != arity ||
        (callee == "concat" && (arity < 2 || arity > 3))) {
      Ks[i].emitOpError("graph composer kernel arity mismatch");
      return failure();
    }
    if (callee == "gemm") {
      // If the importer set explicit gemm_m / gemm_k / gemm_n attrs
      // (Option C: any batching + contracting dot_general flattens to
      // M @ K = K @ N = M @ N), trust them. Otherwise fall back to the
      // rank-2 LHS interpretation (K = lhs.shape[1]).
      if (auto k = Ks[i]->getAttrOfType<IntegerAttr>("gemm_k"))
        gemmK[i] = k.getInt();
      else {
        DTensorType a = dt(Ks[i].getInputs()[0]);
        gemmK[i] = a ? a.getShape()[1] : 0;
      }
      // Also honor gemm_m / gemm_n if set (otherwise outRows / outCols
      // are derived from the output shape).
      if (auto m = Ks[i]->getAttrOfType<IntegerAttr>("gemm_m"))
        outRows[i] = m.getInt();
      if (auto n = Ks[i]->getAttrOfType<IntegerAttr>("gemm_n"))
        outCols[i] = n.getInt();
      if (auto bb = Ks[i]->getAttrOfType<IntegerAttr>("gemm_b"))
        gemmB[i] = bb.getInt();
    }
    if (callee == "broadcast") {
      // operand 0's element count — the tile period of the broadcast.
      DTensorType a = dt(Ks[i].getInputs()[0]);
      inElems[i] = 1;
      if (a)
        for (int64_t d : a.getShape())
          inElems[i] *= d;
    }
    if (callee == "activation") {
      auto k = Ks[i]->getAttrOfType<StringAttr>("op_kind");
      if (!k) {
        Ks[i].emitOpError("@activation kernel needs an op_kind attribute");
        return failure();
      }
      actKind[i] = k.getValue().str();
      if (StringRef(actKind[i]).starts_with("scalar_") ||
          actKind[i] == "leaky_relu") {
        auto sv = Ks[i]->getAttrOfType<FloatAttr>("scalar_val");
        if (!sv) {
          Ks[i].emitOpError("@activation op_kind '" + actKind[i] +
                            "' requires a `scalar_val` float attribute");
          return failure();
        }
        actScalar[i] = (float)sv.getValueAsDouble();
      }
    }
    if (callee == "slice") {
      auto w = Ks[i]->getAttrOfType<DenseI64ArrayAttr>("slice_window");
      if (!w || w.size() != 5) {
        Ks[i].emitOpError("@slice kernel needs a 5-entry slice_window");
        return failure();
      }
      sliceWin[i].assign(w.asArrayRef().begin(), w.asArrayRef().end());
    }
    if (callee == "concat") {
      auto a = Ks[i]->getAttrOfType<IntegerAttr>("concat_axis");
      if (!a) {
        Ks[i].emitOpError("@concat kernel needs a concat_axis attribute");
        return failure();
      }
      concatAx[i] = a.getInt();
    }
    if (callee == "broadcast") {
      auto md = Ks[i]->getAttrOfType<IntegerAttr>("bcast_mode");
      bcastMode[i] = md ? md.getInt() : 0;
    }
    if (callee == "reduce") {
      auto k = Ks[i]->getAttrOfType<StringAttr>("reduce_kind");
      if (!k) {
        Ks[i].emitOpError("@reduce kernel needs a reduce_kind attribute");
        return failure();
      }
      redKind[i] = k.getValue().str();
    }
    if (callee == "transpose") {
      auto p = Ks[i]->getAttrOfType<DenseI64ArrayAttr>("transpose_perm");
      auto s = Ks[i]->getAttrOfType<DenseI64ArrayAttr>("transpose_in_shape");
      if (!p || !s || p.size() != s.size() || p.empty()) {
        Ks[i].emitOpError("@transpose kernel needs matching transpose_perm "
                          "and transpose_in_shape attributes");
        return failure();
      }
      transPerm[i].assign(p.asArrayRef().begin(), p.asArrayRef().end());
      transInShape[i].assign(s.asArrayRef().begin(), s.asArrayRef().end());
    }
    if (callee == "pad") {
      auto p = Ks[i]->getAttrOfType<DenseI64ArrayAttr>("pad_params");
      auto v = Ks[i]->getAttrOfType<FloatAttr>("pad_value");
      if (!p || p.size() != 4 || !v) {
        Ks[i].emitOpError("@pad kernel needs pad_params [rowLo,rowHi,colLo,"
                          "colHi] and a pad_value attribute");
        return failure();
      }
      padParams[i].assign(p.asArrayRef().begin(), p.asArrayRef().end());
      padVal[i] = v.getValueAsDouble();
    }
    if (callee == "reverse") {
      auto s = Ks[i]->getAttrOfType<DenseI64ArrayAttr>("reverse_in_shape");
      auto f = Ks[i]->getAttrOfType<DenseI64ArrayAttr>("reverse_flip");
      if (!s || !f || s.size() != f.size() || s.empty()) {
        Ks[i].emitOpError("@reverse kernel needs matching reverse_in_shape "
                          "and reverse_flip attributes");
        return failure();
      }
      revShape[i].assign(s.asArrayRef().begin(), s.asArrayRef().end());
      revFlip[i].assign(f.asArrayRef().begin(), f.asArrayRef().end());
    }
    if (callee == "one_hot") {
      auto nc = Ks[i]->getAttrOfType<IntegerAttr>("num_classes");
      if (!nc) {
        Ks[i].emitOpError("@one_hot kernel needs a num_classes attribute");
        return failure();
      }
      oneHotN[i] = nc.getInt();
    }
    if (callee == "attention") {
      // O[Tq,D] = softmax(Q Kᵀ/√D) V — Tk is the K operand's row count.
      DTensorType k = dt(Ks[i].getInputs()[1]);
      attnTk[i] = k ? k.getShape()[0] : 0;
    }
    // map each operand to a buffer: a route -> Cin_a/Cin_b/Cin_c (by incoming
    // slot), a dist -> the dist's host buffer. A @fused kernel is variadic:
    // its operand buffer names land in fusedIn[i] instead of op0..op2.
    std::string *slot[3] = {&op0[i], &op1[i], &op2[i]};
    if (callee == "fused")
      fusedIn[i].resize(arity);
    for (int k = 0; k < (int)arity; ++k) {
      std::string *dst = callee == "fused" ? &fusedIn[i][k] : slot[k];
      Value v = Ks[i].getInputs()[k];
      int j = routeOfVal(v);
      if (j >= 0) {
        int p = 0;
        for (int q = 0; q < (int)inR[i].size(); ++q)
          if (inR[i][q] == j)
            p = q;
        *dst = p == 0 ? "Cin_a" : p == 1 ? "Cin_b" : "Cin_c";
      } else if (auto d = v.getDefiningOp<DistOp>()) {
        DTensorType t = dt(v);
        std::string dty = hostDtypeOf(t.getElementType());
        DistInfo di{d.getName().str(),
                    rowsOf(t),
                    t.getShape().size() == 2 ? t.getShape()[1] : 0, i,
                    dty.empty() ? "f32" : dty,
                    rowShardFactor(t) > 0,
                    {t.getShape().begin(), t.getShape().end()},
                    DictionaryAttr()};
        if (ranks[i] > 1) {
          auto arr = Ks[i]->getAttrOfType<ArrayAttr>("spmd_in");
          if (!arr || arr.size() != arity ||
              !isa<DictionaryAttr>(arr[k])) {
            Ks[i].emitOpError("an SPMD @fused kernel needs one spmd_in "
                              "dictionary per operand");
            return failure();
          }
          di.spmd = cast<DictionaryAttr>(arr[k]);
        }
        // One record per (name, PE): a graph input shared by ops on different
        // PEs is loaded onto each of them (host h2d targets each PE).
        bool seen = false;
        for (DistInfo &e : dists)
          if (e.name == di.name && e.pe == di.pe)
            seen = true;
        if (!seen)
          dists.push_back(di);
        *dst = di.name;
      } else {
        Ks[i].emitOpError("graph composer operand must be a route or a dist");
        return failure();
      }
    }
  }

  // ---- host outputs: every rectangle holding a fabric.collect ----
  // Multiple collects (one per JAX return value) are supported. Each PE
  // exports every output name as an alias to its own Cout buffer; only
  // the producing PE's Cout actually contains the right bytes, but the
  // host reads each name from the right (col, row), so the aliasing is
  // safe.
  struct OutputInfo {
    std::string name;
    int pe;
    std::string dtype;
    SmallVector<int64_t> shape;
    bool sharded;
    DictionaryAttr spmd; // the result of an SPMD group (`spmd_out`)
    // A @fused kernel's result k > 0 leaves through its own module-scope
    // array (`csl_outs[k - 1]`, @@PE@@ resolved) instead of Cout.
    std::string sym;
  };
  SmallVector<OutputInfo> outputs;
  program.getBody().walk([&](CollectOp c) {
    int b = rectOf(c.getOperation());
    if (b < 0) return;
    OutputInfo info;
    info.name = c.getName().str();
    info.pe = b;
    info.dtype = "f32";
    info.sharded = false;
    if (DTensorType t = dt(c.getValue())) {
      std::string dty = hostDtypeOf(t.getElementType());
      if (!dty.empty()) info.dtype = dty;
      info.shape.assign(t.getShape().begin(), t.getShape().end());
      info.sharded = rowShardFactor(t) > 0;
    }
    // Which of the kernel's results the collect takes.
    unsigned k = 0;
    if (auto r = dyn_cast<OpResult>(c.getValue()))
      if (r.getOwner() == Ks[b].getOperation())
        k = r.getResultNumber();
    if (k > 0) {
      auto syms = Ks[b]->getAttrOfType<ArrayAttr>("csl_outs");
      StringAttr sym =
          Ks[b].getCallee() == "fused" && syms && syms.size() >= k
              ? dyn_cast<StringAttr>(syms[k - 1])
              : StringAttr();
      if (!sym) {
        Ks[b].emitOpError("a kernel result other than the first must be a "
                          "@fused kernel's, named in csl_outs");
        info.sym = "?";
      } else {
        info.sym = sym.getValue().str();
        for (size_t at; (at = info.sym.find("@@PE@@")) != std::string::npos;)
          info.sym.replace(at, 6, std::to_string(b));
      }
    }
    if (ranks[b] > 1) {
      if (k == 0) {
        info.spmd = Ks[b]->getAttrOfType<DictionaryAttr>("spmd_out");
      } else if (auto outs = Ks[b]->getAttrOfType<ArrayAttr>("spmd_outs")) {
        if (outs.size() >= k)
          info.spmd = dyn_cast<DictionaryAttr>(outs[k - 1]);
      }
      if (!info.spmd)
        Ks[b].emitOpError("an SPMD @fused kernel needs an spmd_out "
                          "dictionary (spmd_outs for results past the "
                          "first)");
    }
    outputs.push_back(std::move(info));
  });
  for (const OutputInfo &o : outputs)
    if ((ranks[o.pe] > 1 && !o.spmd) || o.sym == "?")
      return failure();
  if (outputs.empty()) {
    program.emitOpError("graph composer needs at least one fabric.collect");
    return failure();
  }
  // Sort outputs by their `out<i>` index so the manifest matches JAX's
  // return-value position. CollectOp walk order is IR-emission order
  // — JAX may schedule grads in a different order than their declared
  // return position, which would otherwise scramble the host-side
  // unpack.
  std::sort(outputs.begin(), outputs.end(),
            [](const OutputInfo &a, const OutputInfo &b) {
              auto idx = [](const std::string &n) -> int {
                if (n.size() <= 3 || n.compare(0, 3, "out") != 0) return 0;
                int v = 0;
                for (size_t i = 3; i < n.size(); ++i) {
                  if (n[i] < '0' || n[i] > '9') return 0;
                  v = v * 10 + (n[i] - '0');
                }
                return v;
              };
              return idx(a.name) < idx(b.name);
            });

  // One record per distinct dist name — for buffer/export declarations (a
  // shared input has the same buffer on every PE). `dists` keeps the per-PE
  // entries, which the manifest needs so the host loads each consuming PE.
  SmallVector<DistInfo> uniqDists;
  for (const DistInfo &d : dists) {
    bool seen = false;
    for (const DistInfo &u : uniqDists)
      if (u.name == d.name)
        seen = true;
    if (!seen)
      uniqDists.push_back(d);
  }

  bool anyFused = false;
  for (int i = 0; i < n; ++i)
    if (Ks[i].getCallee() == "fused")
      anyFused = true;

  int64_t maxElems = 1;
  for (int j = 0; j < R; ++j)
    maxElems = std::max<int64_t>(maxElems, rElems[j]);
  for (int i = 0; i < n; ++i)
    maxElems = std::max<int64_t>(maxElems,
                                 gemmB[i] * outRows[i] * outCols[i]);
  // The attention softmax scratch is sized to the widest key count.
  int64_t maxTk = 1;
  bool anyAttn = false;
  for (int i = 0; i < n; ++i)
    if (Ks[i].getCallee() == "attention") {
      anyAttn = true;
      maxTk = std::max<int64_t>(maxTk, attnTk[i]);
    }

  // Each route's fabric color, from the color-allocation pass — routes whose
  // pipeline windows do not overlap share a color, so the color count is not
  // bounded by the route count. Falls back to the route index if unallocated.
  SmallVector<int> rColor(R);
  for (int j = 0; j < R; ++j) {
    IntegerAttr ca = routeOps[j].getColorAttr();
    rColor[j] = ca ? static_cast<int>(ca.getInt()) : j;
  }
  SmallVector<int> distinctColors;
  distinctColors.push_back(0); // always declared — the unused-param dummy
  for (int j = 0; j < R; ++j) {
    bool seen = false;
    for (int v : distinctColors)
      if (v == rColor[j])
        seen = true;
    if (!seen)
      distinctColors.push_back(rColor[j]);
  }
  auto colorName = [&](int j) { return "c" + std::to_string(rColor[j]); };

  // 2-D placement: rect i sits at snake position i on a WxH boustrophedon
  // grid — even rows run left-to-right, odd rows right-to-left, so rect i+1 is
  // always physically adjacent to rect i (its east/west neighbour mid-row, its
  // south neighbour at a row turn). The route topology is therefore unchanged
  // from the 1-D case; only the per-hop compass direction varies.
  int W = 1;
  while (W * W < npe)
    ++W;
  int H = (npe + W - 1) / W;
  auto gcol = [&](int p) {
    int row = p / W, within = p % W;
    return (row % 2 == 0) ? within : (W - 1 - within);
  };
  auto grow = [&](int p) { return p / W; };
  // The grid row of snake position p in replica band r — each replica is a
  // full WxH boustrophedon copy, stacked H rows below the one before it.
  auto growR = [&](int p, int r) { return r * H + grow(p); };
  // Direction from PE i to PE i+1 along the snake.
  auto fwd = [&](int i) -> std::string {
    if ((i + 1) / W == i / W)
      return (i / W) % 2 == 0 ? "EAST" : "WEST";
    return "SOUTH";
  };
  // Direction PE i receives the snake stream from (opposite of fwd(i-1)).
  auto bwd = [&](int i) -> std::string {
    std::string f = fwd(i - 1);
    if (f == "EAST")
      return "WEST";
    if (f == "WEST")
      return "EAST";
    return "NORTH";
  };

  // ================= layout.csl =================
  std::string layout;
  {
    llvm::raw_string_ostream os(layout);
    os << "// CerebrasHLO generic graph-composed pipeline layout — generated.\n";
    if (T > 1)
      os << "// " << n << " rectangles on a " << W << "x" << H
         << " PE grid (boustrophedon), row-replicated across " << T
         << " bands — " << R << " route(s), " << distinctColors.size()
         << " fabric color(s) per band (DESIGN.md §5.3, §12.6, §17.5).\n";
    else
      os << "// " << n << " rectangles on a " << W << "x" << H
         << " PE grid (boustrophedon), " << R << " route(s), "
         << distinctColors.size()
         << " fabric color(s) (DESIGN.md §5.3, §12.6).\n";
    for (int v : distinctColors)
      os << "const c" << v << ": color = @get_color(" << v << ");\n";
    if (anySpmd)
      // SPMD group chains: two colors alternating along the forward chain
      // (a rank sends on one and receives on the other) and the broadcast
      // color from the last rank back to all others. Groups sit on disjoint
      // snake segments, so every group reuses the same three.
      os << "const gc0: color = @get_color(" << kGrpColor0 << ");\n"
         << "const gc1: color = @get_color(" << kGrpColor0 + 1 << ");\n"
         << "const gc2: color = @get_color(" << kGrpColor0 + 2 << ");\n"
         << "const gc3: color = @get_color(" << kGrpColor0 + 3 << ");\n"
         << "const gc4: color = @get_color(" << kGrpColor0 + 4 << ");\n";
    os << "\nconst memcpy = @import_module(\"<memcpy/get_params>\", "
          ".{ .width = "
       << W << ", .height = " << (H * T) << " });\n\n"
       << "layout {\n"
       << "  @set_rectangle(" << W << ", " << (H * T) << ");\n";
    auto inC = [&](int i, int s) {
      return (int)inR[i].size() > s ? colorName(inR[i][s]) : "c0";
    };
    auto outC = [&](int i, int s) {
      return (int)outR[i].size() > s ? colorName(outR[i][s]) : "c0";
    };
    auto inE = [&](int i, int s) -> int64_t {
      return (int)inR[i].size() > s ? rElems[inR[i][s]] : 1;
    };
    // Each replica band r holds one full copy of the rectangle graph; the
    // hop colors are reused band to band (every @set_color_config is per-PE).
    for (int r = 0; r < T; ++r) {
      for (int i = 0; i < n; ++i)
      for (int g = 0; g < ranks[i]; ++g) {
        int p = pos0[i] + g;
        os << "  @set_tile_code(" << gcol(p) << ", " << growR(p, r)
           << ", \"pe.csl\", .{\n"
           << "    .memcpy_params = memcpy.get_params(" << gcol(p) << "),\n";
        // A rank's number is read at run time from its coordinates
        // (grp_base: rank 0's snake position), so ranks with the same
        // column, parity and position in the chain share one compiled
        // program: cslc compiles a few dozen instead of one per rank.
        if (anySpmd)
          os << "    .grp_base = " << pos0[i] << ", .grp_size = " << ranks[i]
             << ", .grp_pos = "
             << (ranks[i] == 1 ? 3 : g == 0 ? 0 : g == ranks[i] - 1 ? 2 : 1)
             << ", .ge_send = " << (g % 2 ? "gc1" : "gc0")
             << ", .ge_recv = " << (g % 2 ? "gc0" : "gc1")
             << ", .gbc = gc2, .gw_send = " << (g % 2 ? "gc3" : "gc4")
             << ", .gw_recv = " << (g % 2 ? "gc4" : "gc3") << ",\n";
        os << "    .pe_id = " << i << ", .expected = " << inR[i].size()
           << ", .n_out = " << outR[i].size() << ",\n"
           << "    .in_color_a = " << inC(i, 0) << ", .in_color_b = "
           << inC(i, 1) << ", .in_color_c = " << inC(i, 2) << ",\n"
           << "    .out_color_a = " << outC(i, 0) << ", .out_color_b = "
           << outC(i, 1) << ", .out_color_c = " << outC(i, 2) << ",\n"
           << "    .recv_ext_a = " << inE(i, 0) << ", .recv_ext_b = "
           << inE(i, 1) << ", .recv_ext_c = " << inE(i, 2)
           << ", .send_ext = "
           << (gemmB[i] * outRows[i] * outCols[i]) << ",\n"
           << "  });\n";
      }
      // Trailing grid cells (the grid is WxH ≥ n) get an idle filler tile so
      // every PE in the rectangle is programmed; a filler has no routes.
      for (int p = npe; p < W * H; ++p)
        os << "  @set_tile_code(" << gcol(p) << ", " << growR(p, r)
           << ", \"pe.csl\", .{\n"
           << "    .memcpy_params = memcpy.get_params(" << gcol(p) << "),\n"
           << (anySpmd ? "    .grp_base = " + std::to_string(p) +
                             ", .grp_size = 1, .grp_pos = 3, .ge_send = gc0, "
                             ".ge_recv = gc0, .gbc = gc0, .gw_send = gc0, "
                             ".gw_recv = gc0,\n"
                       : std::string())
           << "    .pe_id = " << p << ", .expected = 0, .n_out = 0,\n"
           << "    .in_color_a = c0, .in_color_b = c0, .in_color_c = c0,\n"
           << "    .out_color_a = c0, .out_color_b = c0, .out_color_c = c0,\n"
           << "    .recv_ext_a = 1, .recv_ext_b = 1, .recv_ext_c = 1, "
              ".send_ext = 1,\n"
           << "  });\n";
    }
    // Each route's color: sourced at its producer, forwarded along the snake
    // by the PEs in between, consumed at its destination — on every band.
    for (int r = 0; r < T; ++r)
      for (int j = 0; j < R; ++j) {
        std::string c = colorName(j);
        os << "  @set_color_config(" << gcol(rSrc[j]) << ", "
           << growR(rSrc[j], r)
           << ", " << c << ", .{ .routes = .{ .rx = .{ RAMP }, .tx = .{ "
           << fwd(rSrc[j]) << " } } });\n";
        for (int k = rSrc[j] + 1; k < rDst[j]; ++k)
          os << "  @set_color_config(" << gcol(k) << ", " << growR(k, r)
             << ", " << c << ", .{ .routes = .{ .rx = .{ " << bwd(k)
             << " }, .tx = .{ " << fwd(k) << " } } });\n";
        os << "  @set_color_config(" << gcol(rDst[j]) << ", "
           << growR(rDst[j], r)
           << ", " << c << ", .{ .routes = .{ .rx = .{ " << bwd(rDst[j])
           << " }, .tx = .{ RAMP } } });\n";
      }
    // Each SPMD group's chain and broadcast colors (the routes the group
    // primitives in pe.csl drive): rank g sends forward on its ge_send and
    // receives from rank g - 1 on its ge_recv; gc2 carries the last rank's
    // broadcast back down the chain to every other rank.
    for (int i = 0; i < n; ++i) {
      int P = ranks[i];
      for (int g = 0; P > 1 && g < P; ++g) {
        int p = pos0[i] + g;
        auto cfg = [&](const char *c, std::string rx, std::string tx) {
          os << "  @set_color_config(" << gcol(p) << ", " << grow(p) << ", "
             << c << ", .{ .routes = .{ .rx = .{ " << rx << " }, .tx = .{ "
             << tx << " } } });\n";
        };
        if (g < P - 1)
          cfg(g % 2 ? "gc1" : "gc0", "RAMP", fwd(p));
        if (g > 0)
          cfg(g % 2 ? "gc0" : "gc1", bwd(p), "RAMP");
        if (g == P - 1)
          cfg("gc2", "RAMP", bwd(p));
        else if (g == 0)
          cfg("gc2", fwd(p), "RAMP");
        else
          cfg("gc2", fwd(p), "RAMP, " + bwd(p));
        // The backward chain (gc3 / gc4 alternating by parity): rank g
        // sends to rank g - 1 on its gw_send, receives rank g + 1 on its
        // gw_recv (segmented broadcasts, grp_bcast_seg).
        if (g > 0)
          cfg(g % 2 ? "gc3" : "gc4", "RAMP", bwd(p));
        if (g < P - 1)
          cfg(g % 2 ? "gc4" : "gc3", fwd(p), "RAMP");
      }
    }
    for (const DistInfo &d : uniqDists) {
      const std::string distEltTy = d.dtype == "i32" ? "i32" : "f32";
      os << "  @export_name(\"" << d.name << "\", [*]" << distEltTy
         << ", true);\n";
    }
    for (const OutputInfo &o : outputs)
      os << "  @export_name(\"" << o.name << "\", [*]f32, true);\n";
    os << "  @export_name(\"main\", fn()void);\n"
       << "}\n";
  }

  // ================= pe.csl =================
  std::string pe;
  {
    llvm::raw_string_ostream os(pe);
    os << "// CerebrasHLO generic graph-composed pipeline — generated.\n"
       << "// PE i runs rectangle i; routes flow east. Each PE receives its\n"
       << "// inputs (a barrier when >1), runs its kernel, sends its result\n"
       << "// on each outgoing route (DESIGN.md §12.6).\n\n"
       << "param memcpy_params;\n"
       << "param pe_id: i16;\n"
       << "param expected: i16;   // incoming route count\n"
       << "param n_out: i16;      // outgoing route count\n"
       << "param in_color_a: color;\n"
       << "param in_color_b: color;\n"
       << "param in_color_c: color;\n"
       << "param out_color_a: color;\n"
       << "param out_color_b: color;\n"
       << "param out_color_c: color;\n"
       << "param recv_ext_a: i16;\n"
       << "param recv_ext_b: i16;\n"
       << "param recv_ext_c: i16;\n"
       << "param send_ext: i16;\n";
    if (anySpmd)
      os << "param grp_base: i16;  // snake position of the group's rank 0\n"
         << "param grp_size: i16;  // ranks in the group (1: none)\n"
         << "param grp_pos: i16;   // 0 first, 1 middle, 2 last rank, 3 none\n"
         << "param ge_send: color;\n"
         << "param ge_recv: color;\n"
         << "param gbc: color;\n"
         << "param gw_send: color;\n"
         << "param gw_recv: color;\n"
         << "const layout_mod = @import_module(\"<layout>\");\n"
         << "// This PE's rank in its SPMD group, from its coordinates (main).\n"
         << "var grp_rank: i16 = 0;\n";
    os << "\n"
       << "const sys_mod = @import_module(\"<memcpy/memcpy>\", "
          "memcpy_params);\n"
       << "const math    = @import_module(\"<math>\");\n\n"
       << "const oq2 = @get_output_queue(2);\n"
       << "const oq3 = @get_output_queue(3);\n"
       << "const oq4 = @get_output_queue(4);\n"
       << "const iq2 = @get_input_queue(2);\n"
       << "const iq3 = @get_input_queue(3);\n"
       << "const iq4 = @get_input_queue(4);\n"
       << "const exit_task_id:   local_task_id = @get_local_task_id(9);\n"
       << "const recv_a_task_id: local_task_id = @get_local_task_id(10);\n"
       << "const recv_b_task_id: local_task_id = @get_local_task_id(11);\n"
       << "const recv_c_task_id: local_task_id = @get_local_task_id(12);\n"
       << "const eps: f32 = 1.0e-5;\n\n";
    for (const DistInfo &d : uniqDists) {
      // Allocate the full flat element count so rank-N inputs (e.g.
      // [1, 4, 8] from a Flax MHA QKV-projection input) get the right
      // buffer size. The rank-2 [r, c] form is preserved as a fallback
      // when the shape isn't tracked.
      int64_t totalElems = 1;
      if (!d.shape.empty()) {
        for (int64_t s : d.shape) totalElems *= s;
      } else {
        totalElems = d.c ? d.r * d.c : d.r;
      }
      // dtype defaults to f32; i32 lands here for Flax Embed indices
      // (the gather kernel reads the ids as int32).
      const std::string distEltTy = d.dtype == "i32" ? "i32" : "f32";
      if (anyFused) {
        // Only the PEs that consume a host input hold its buffer, sized to
        // what they hold (an SPMD rank holds its block); every other PE
        // keeps a 1-element placeholder (pe_id is a comptime param, so the
        // extent folds per tile).
        std::string ext;
        for (const DistInfo &e : dists)
          if (e.name == d.name) {
            int64_t n = 1;
            for (int64_t s : e.shape)
              n *= s;
            if (e.shape.empty())
              n = e.c ? e.r * e.c : e.r;
            ext += "if (pe_id == " + std::to_string(e.pe) + ") " +
                   std::to_string(n) + " else ";
          }
        if (!anySpmd) {
          // Unchanged form when no SPMD group exists.
          std::string cond;
          for (const DistInfo &e : dists)
            if (e.name == d.name)
              cond += (cond.empty() ? "" : " or ") +
                      ("pe_id == " + std::to_string(e.pe));
          os << "var " << d.name << " = @zeros([if (" << cond << ") "
             << totalElems << " else 1]" << distEltTy << ");\n";
          continue;
        }
        os << "var " << d.name << " = @zeros([" << ext << "1]" << distEltTy
           << ");\n";
        continue;
      }
      os << "var " << d.name << " = @zeros([" << totalElems
         << "]" << distEltTy << ");\n";
    }
    if (anyFused) {
      // Per-tile extents: each PE sizes its route buffers and its result
      // to its own params rather than to the widest tensor in the graph.
      os << "var Cin_a = @zeros([recv_ext_a]f32);\n"
         << "var Cin_b = @zeros([recv_ext_b]f32);\n"
         << "var Cin_c = @zeros([recv_ext_c]f32);\n"
         << "var Cout  = @zeros([send_ext]f32);\n";
    } else
    os << "var Cin_a = @zeros([" << maxElems << "]f32);\n"
       << "var Cin_b = @zeros([" << maxElems << "]f32);\n"
       << "var Cin_c = @zeros([" << maxElems << "]f32);\n"
       << "var Cout  = @zeros([" << maxElems << "]f32);\n";
    if (anyAttn)
      os << "var Srow = @zeros([" << maxTk << "]f32); // attention scratch\n";
    os << "var arrived: i16 = 0;\n"
       << "var done: i16 = 0;\n\n";
    for (const DistInfo &d : uniqDists) {
      const std::string distEltTy = d.dtype == "i32" ? "i32" : "f32";
      os << "var " << d.name << "_ptr: [*]" << distEltTy << " = &"
         << d.name << ";\n";
    }
    os << "var Cout_ptr: [*]f32 = &Cout;\n\n";
    // Shared helpers the @fused stage bodies call (emitted once).
    if (anySpmd)
      os << kGrpPrimitives << "\n";
    if (auto pre = program->getAttrOfType<StringAttr>("csl_prelude"))
      os << pre.getValue() << "\n";
    // one stage fn per rectangle.
    for (int i = 0; i < n; ++i) {
      std::string fn = "stage" + std::to_string(i);
      StringRef callee = Ks[i].getCallee();
      if (callee == "gemm")
        emitGemmComputeFn(os, fn, op0[i], op1[i], "Cout",
                          std::to_string(outRows[i]),
                          std::to_string(gemmK[i]),
                          std::to_string(outCols[i]),
                          std::to_string(gemmB[i]));
      else if (callee == "rmsnorm")
        emitRmsNormComputeFn(os, fn, op0[i], op1[i], "Cout",
                             std::to_string(outRows[i]),
                             std::to_string(outCols[i]));
      else if (callee == "layernorm")
        emitLayerNormComputeFn(os, fn, op0[i], op1[i], op2[i], "Cout",
                               std::to_string(outRows[i]),
                               std::to_string(outCols[i]));
      else if (callee == "gelu")
        emitGeluComputeFn(os, fn, op0[i], "Cout",
                          std::to_string(outRows[i]),
                          std::to_string(outCols[i]));
      else if (callee == "softmax")
        emitSoftmaxComputeFn(os, fn, op0[i], "Cout",
                             std::to_string(outRows[i]),
                             std::to_string(outCols[i]));
      else if (callee == "log_softmax")
        emitLogSoftmaxComputeFn(os, fn, op0[i], "Cout",
                                std::to_string(outRows[i]),
                                std::to_string(outCols[i]));
      else if (callee == "reduce") {
        // @reduce produces (outRows*outCols) scalars (one per leading
        // input row); the trailing extent is the input's last dim
        // (rank-2: cols, rank-≥3: shape.back() after the leading axes
        // collapse to rows). The output dtensor is either [R,1] (the
        // 1-D-xern-promotion path) or the original N-D-collapsed shape;
        // in both cases R = outRows*outCols.
        DTensorType a = dt(Ks[i].getInputs()[0]);
        int64_t trail = 0;
        if (a && !a.getShape().empty())
          trail = a.getShape().back();
        emitReduceComputeFn(os, fn, op0[i], "Cout", redKind[i],
                            outRows[i] * outCols[i], trail);
      }
      else if (callee == "attention")
        emitAttentionComputeFn(os, fn, op0[i], op1[i], op2[i], "Cout",
                               std::to_string(outRows[i]),
                               std::to_string(attnTk[i]),
                               std::to_string(outCols[i]), "Srow");
      else if (callee == "sub" || callee == "mul" || callee == "div")
        emitElementwiseComputeFn(os, fn, op0[i], op1[i], "Cout", callee,
                                 std::to_string(outRows[i]),
                                 std::to_string(outCols[i]));
      else if (callee == "relu_grad")
        emitReluGradComputeFn(os, fn, op0[i], op1[i], "Cout",
                              std::to_string(outRows[i]),
                              std::to_string(outCols[i]));
      else if (callee == "reshape")
        emitReshapeComputeFn(os, fn, op0[i], "Cout",
                             std::to_string(outRows[i] * outCols[i]));
      else if (callee == "transpose")
        emitTransposeComputeFn(os, fn, op0[i], "Cout", transInShape[i],
                               transPerm[i]);
      else if (callee == "broadcast")
        emitBroadcastComputeFn(os, fn, op0[i], "Cout", inElems[i],
                               outRows[i] * outCols[i], bcastMode[i]);
      else if (callee == "activation")
        emitUnaryComputeFn(os, fn, op0[i], "Cout", actKind[i],
                           std::to_string(outRows[i] * outCols[i]),
                           actScalar[i]);
      else if (callee == "rope")
        emitRopeComputeFn(os, fn, op0[i], op1[i], op2[i], "Cout",
                          std::to_string(outRows[i]),
                          std::to_string(outCols[i]));
      else if (callee == "slice")
        emitSliceComputeFn(os, fn, op0[i], "Cout", sliceWin[i][0],
                           sliceWin[i][1], sliceWin[i][2], sliceWin[i][3],
                           sliceWin[i][4], outRows[i], outCols[i]);
      else if (callee == "concat") {
        // gather each input's buffer name and 2-D collapsed extents.
        std::string *slot[3] = {&op0[i], &op1[i], &op2[i]};
        SmallVector<std::string> cins;
        SmallVector<int64_t> cinR, cinC;
        for (unsigned k = 0; k < Ks[i].getInputs().size(); ++k) {
          cins.push_back(*slot[k]);
          DTensorType t = dt(Ks[i].getInputs()[k]);
          cinR.push_back(t ? rowsOf(t) : 0);
          cinC.push_back(t && t.getShape().size() == 2 ? t.getShape()[1] : 1);
        }
        emitConcatComputeFn(os, fn, cins, cinR, cinC, concatAx[i], "Cout",
                            outRows[i], outCols[i]);
      } else if (callee == "gather")
        emitGatherComputeFn(os, fn, op0[i], op1[i], "Cout",
                            std::to_string(outRows[i]),
                            std::to_string(outCols[i]));
      else if (callee == "scatter") {
        DTensorType u = dt(Ks[i].getInputs()[2]); // updates [T,D]
        emitScatterComputeFn(os, fn, op0[i], op1[i], op2[i], "Cout",
                             std::to_string(outRows[i]),
                             std::to_string(outCols[i]),
                             std::to_string(u ? rowsOf(u) : 0));
      } else if (callee == "select")
        emitSelectComputeFn(os, fn, op0[i], op1[i], op2[i], "Cout",
                            std::to_string(outRows[i] * outCols[i]));
      else if (callee == "clamp")
        // operand order is (lo, x, hi)
        emitClampComputeFn(os, fn, op0[i], op1[i], op2[i], "Cout",
                           std::to_string(outRows[i] * outCols[i]));
      else if (callee == "pad") {
        DTensorType ia = dt(Ks[i].getInputs()[0]);
        int64_t inR = ia ? rowsOf(ia) : 0;
        int64_t inC =
            ia && ia.getShape().size() == 2 ? ia.getShape()[1] : 0;
        emitPadComputeFn(os, fn, op0[i], "Cout", inR, inC, outRows[i],
                         outCols[i], padParams[i][0], padParams[i][2],
                         padVal[i]);
      } else if (callee == "reverse")
        emitReverseComputeFn(os, fn, op0[i], "Cout", revShape[i],
                             revFlip[i]);
      else if (callee == "one_hot") {
        DTensorType ia = dt(Ks[i].getInputs()[0]);
        int64_t labelsCount = 1;
        if (ia)
          for (int64_t d : ia.getShape())
            labelsCount *= d;
        emitOneHotComputeFn(os, fn, op0[i], "Cout", labelsCount, oneHotN[i]);
      } else if (callee == "qks") {
        DTensorType q = dt(Ks[i].getInputs()[0]);
        DTensorType k = dt(Ks[i].getInputs()[1]);
        std::string scaleExpr;
        if (auto sc = Ks[i]->getAttrOfType<FloatAttr>("scale")) {
          std::string buf;
          llvm::raw_string_ostream ss(buf);
          ss << sc.getValueAsDouble();
          scaleExpr = buf;
        }
        emitQksComputeFn(os, fn, op0[i], op1[i], "Cout",
                         q ? rowsOf(q) : 0, k ? rowsOf(k) : 0,
                         q && q.getShape().size() == 2 ? q.getShape()[1]
                                                       : 0,
                         scaleExpr);
      } else if (callee == "rms_scale")
        emitRmsScaleComputeFn(os, fn, op0[i], op1[i], op2[i], "Cout",
                              outRows[i], outCols[i]);
      else if (callee == "fused") {
        if (failed(emitFusedStage(os, fn, Ks[i], fusedIn[i], i)))
          return failure();
      } else
        emitAddComputeFn(os, fn, op0[i], op1[i], "Cout",
                         std::to_string(outRows[i]),
                         std::to_string(outCols[i]));
      os << "\n";
    }
    os << "fn recv_a() void {\n"
       << "  const m = @get_dsd(mem1d_dsd, "
          ".{ .base_address = &Cin_a, .extent = recv_ext_a });\n"
       << "  const f = @get_dsd(fabin_dsd, "
          ".{ .extent = recv_ext_a, .input_queue = iq2 });\n"
       << "  @fmovs(m, f, .{ .async = true, .activate = recv_a_task_id });\n"
       << "}\n\n"
       << "fn recv_b() void {\n"
       << "  const m = @get_dsd(mem1d_dsd, "
          ".{ .base_address = &Cin_b, .extent = recv_ext_b });\n"
       << "  const f = @get_dsd(fabin_dsd, "
          ".{ .extent = recv_ext_b, .input_queue = iq3 });\n"
       << "  @fmovs(m, f, .{ .async = true, .activate = recv_b_task_id });\n"
       << "}\n\n"
       << "fn recv_c() void {\n"
       << "  const m = @get_dsd(mem1d_dsd, "
          ".{ .base_address = &Cin_c, .extent = recv_ext_c });\n"
       << "  const f = @get_dsd(fabin_dsd, "
          ".{ .extent = recv_ext_c, .input_queue = iq4 });\n"
       << "  @fmovs(m, f, .{ .async = true, .activate = recv_c_task_id });\n"
       << "}\n\n"
       << "fn send_a() void {\n"
       << "  const m = @get_dsd(mem1d_dsd, "
          ".{ .base_address = &Cout, .extent = send_ext });\n"
       << "  const f = @get_dsd(fabout_dsd, if (@is_arch(\"wse3\")) .{\n"
       << "              .extent = send_ext, .output_queue = oq2\n"
       << "            } else .{\n"
       << "              .fabric_color = out_color_a, .extent = send_ext,\n"
       << "              .output_queue = oq2\n"
       << "            });\n"
       << "  @fmovs(f, m, .{ .async = true, .activate = exit_task_id });\n"
       << "}\n\n"
       << "fn send_b() void {\n"
       << "  const m = @get_dsd(mem1d_dsd, "
          ".{ .base_address = &Cout, .extent = send_ext });\n"
       << "  const f = @get_dsd(fabout_dsd, if (@is_arch(\"wse3\")) .{\n"
       << "              .extent = send_ext, .output_queue = oq3\n"
       << "            } else .{\n"
       << "              .fabric_color = out_color_b, .extent = send_ext,\n"
       << "              .output_queue = oq3\n"
       << "            });\n"
       << "  @fmovs(f, m, .{ .async = true, .activate = exit_task_id });\n"
       << "}\n\n"
       << "fn send_c() void {\n"
       << "  const m = @get_dsd(mem1d_dsd, "
          ".{ .base_address = &Cout, .extent = send_ext });\n"
       << "  const f = @get_dsd(fabout_dsd, if (@is_arch(\"wse3\")) .{\n"
       << "              .extent = send_ext, .output_queue = oq4\n"
       << "            } else .{\n"
       << "              .fabric_color = out_color_c, .extent = send_ext,\n"
       << "              .output_queue = oq4\n"
       << "            });\n"
       << "  @fmovs(f, m, .{ .async = true, .activate = exit_task_id });\n"
       << "}\n\n"
       << "fn fire() void {\n";
    for (int i = 0; i < n; ++i)
      os << (i == 0 ? "  if" : "  } else if") << " (pe_id == " << i
         << ") {\n    stage" << i << "();\n";
    os << "  }\n"
       << "  if (n_out == 0) {\n"
       << "    sys_mod.unblock_cmd_stream();\n"
       << "  } else {\n"
       << "    send_a();\n"
       << "    if (n_out >= 2) { send_b(); }\n"
       << "    if (n_out == 3) { send_c(); }\n"
       << "  }\n"
       << "}\n\n"
       << "task recv_a_task() void {\n"
       << "  arrived += 1;\n"
       << "  if (arrived == expected) { fire(); }\n"
       << "}\n\n"
       << "task recv_b_task() void {\n"
       << "  arrived += 1;\n"
       << "  if (arrived == expected) { fire(); }\n"
       << "}\n\n"
       << "task recv_c_task() void {\n"
       << "  arrived += 1;\n"
       << "  if (arrived == expected) { fire(); }\n"
       << "}\n\n"
       << "task exit_task() void {\n"
       << "  done += 1;\n"
       << "  if (done == n_out) { sys_mod.unblock_cmd_stream(); }\n"
       << "}\n\n"
       << "fn main() void {\n"
       << (anySpmd ? "  {\n"
                     "    const x = @as(i16, layout_mod.get_x_coord());\n"
                     "    const y = @as(i16, layout_mod.get_y_coord());\n"
                     "    const w: i16 = " + std::to_string(W) + ";\n"
                     "    // The row within this PE's replica band.\n"
                     "    const yb = y % " + std::to_string(H) + ";\n"
                     "    var p = yb * w + x;\n"
                     "    if (yb % 2 == 1) { p = yb * w + (w - 1 - x); }\n"
                     "    grp_rank = p - grp_base;\n"
                     "  }\n"
                   : std::string())
       << "  if (expected == 0) {\n"
       << "    fire();\n"
       << "  } else {\n"
       << "    recv_a();\n"
       << "    if (expected >= 2) { recv_b(); }\n"
       << "    if (expected == 3) { recv_c(); }\n"
       << "  }\n"
       << "}\n\n";
    // Further results of a multi-result @fused kernel: their f32 arrays
    // exist on every PE (one word where the kernel does not run).
    for (const OutputInfo &o : outputs)
      if (!o.sym.empty())
        os << "var " << o.sym << "_ptr: [*]f32 = &" << o.sym << ";\n";
    os << "comptime {\n"
       << "  @bind_local_task(recv_a_task, recv_a_task_id);\n"
       << "  @bind_local_task(recv_b_task, recv_b_task_id);\n"
       << "  @bind_local_task(recv_c_task, recv_c_task_id);\n"
       << "  @bind_local_task(exit_task, exit_task_id);\n"
       // Bind only the queues this PE uses — binding an unused queue to a
       // duplicate dummy color makes wavelet delivery ambiguous (a deadlock).
       << "  if (expected >= 1) {\n"
       << "    @initialize_queue(iq2, .{ .color = in_color_a });\n"
       << "  }\n"
       << "  if (expected >= 2) {\n"
       << "    @initialize_queue(iq3, .{ .color = in_color_b });\n"
       << "  }\n"
       << "  if (expected == 3) {\n"
       << "    @initialize_queue(iq4, .{ .color = in_color_c });\n"
       << "  }\n"
       << "  if (n_out >= 1) {\n"
       << "    @initialize_queue(oq2,\n"
       << "      if (@is_arch(\"wse3\")) .{ .color = out_color_a } else .{});\n"
       << "  }\n"
       << "  if (n_out >= 2) {\n"
       << "    @initialize_queue(oq3,\n"
       << "      if (@is_arch(\"wse3\")) .{ .color = out_color_b } else .{});\n"
       << "  }\n"
       << "  if (n_out == 3) {\n"
       << "    @initialize_queue(oq4,\n"
       << "      if (@is_arch(\"wse3\")) .{ .color = out_color_c } else .{});\n"
       << "  }\n";
    if (anySpmd)
      os << "  if (grp_size > 1) {\n"
         << "    if (grp_pos < 2) {\n"
         << "      @initialize_queue(g_oq_e, .{ .color = ge_send });\n"
         << "      @initialize_queue(g_iq_b, .{ .color = gbc });\n"
         << "    }\n"
         << "    if (grp_pos > 0) {\n"
         << "      @initialize_queue(g_iq_e, .{ .color = ge_recv });\n"
         << "    }\n"
         << "    if (grp_pos == 2) {\n"
         << "      @initialize_queue(g_oq_b, .{ .color = gbc });\n"
         << "    }\n"
         << "    if (grp_pos > 0) {\n"
         << "      @initialize_queue(g_oq_w, .{ .color = gw_send });\n"
         << "    }\n"
         << "    if (grp_pos < 2) {\n"
         << "      @initialize_queue(g_iq_w, .{ .color = gw_recv });\n"
         << "    }\n"
         << "  }\n";
    for (const DistInfo &d : uniqDists)
      os << "  @export_symbol(" << d.name << "_ptr, \"" << d.name << "\");\n";
    // Every PE exports its local Cout under every output's name. Only
    // the producing PE's Cout has the right bytes for a given name; the
    // host reads each output from the right (col, row) per the manifest.
    for (const OutputInfo &o : outputs)
      os << "  @export_symbol("
         << (o.sym.empty() ? std::string("Cout") : o.sym) << "_ptr, \""
         << o.name << "\");\n";
    os << "  @export_symbol(main);\n"
       << "}\n";
  }

  // ================= manifest.json =================
  std::string manifest;
  {
    llvm::raw_string_ostream os(manifest);
    bool tiled = T > 1;
    os << "{\n  \"arch\": \"wse3\",\n  \"kernel\": \"pipeline\",\n"
       << "  \"launch\": \"main\",\n  \"cslc_params\": \"\",\n"
       << "  \"fabric_dims\": [" << (W + 9) << ", " << (H * T + 2) << "],\n"
       << "  \"fabric_offsets\": [4, 1],\n"
       << "  \"device_dtype\": \"f32\",\n";
    if (tiled)
      os << "  \"tiles\": " << T << ",\n  \"band_height\": " << H << ",\n";
    os << "  \"inputs\": [\n";
    // An untiled program pins a tensor to PE [col,row]; a row-replicated one
    // gives its band-relative [col,row] — the host expands over the T bands.
    auto place = [&](int pe, bool rowTiled) {
      if (tiled)
        os << "\"tiling\": \"" << (rowTiled ? "rows" : "replicated")
           << "\", \"col\": " << gcol(pe) << ", \"row\": " << grow(pe) << " }";
      else
        os << "\"pe\": [" << gcol(pos0[pe]) << ", " << grow(pos0[pe])
           << "] }";
    };
    // An SPMD group's tensor: the PE of every rank, and how the tensor is
    // split — a block distribution: rank r's number read as mixed-radix
    // digits over `counts` (the first most significant), digit k selecting
    // block `digit * blocks[k]` .. `+ blocks[k]` of dimension dims[k] (dims
    // -1: no dimension, the ranks along that digit hold the same blocks);
    // ranks past the product of the counts hold nothing. No dims: every
    // rank holds it whole. `words`: 32-bit words per element. Shape stays
    // global.
    auto spmdJson = [&](int rect, DictionaryAttr d) -> std::string {
      std::string j;
      llvm::raw_string_ostream js(j);
      js << "\"spmd\": { \"ranks\": [";
      for (int g = 0; g < ranks[rect]; ++g)
        js << (g ? ", " : "") << "[" << gcol(pos0[rect] + g) << ", "
           << grow(pos0[rect] + g) << "]";
      js << "]";
      for (const char *k : {"dims", "blocks", "counts"}) {
        js << ", \"" << k << "\": [";
        if (auto a = d.getAs<DenseI64ArrayAttr>(k))
          for (int64_t q = 0; q < a.size(); ++q)
            js << (q ? ", " : "") << a[q];
        js << "]";
      }
      int64_t w = 1;
      if (auto a = d.getAs<IntegerAttr>("words"))
        w = a.getInt();
      js << ", \"words\": " << w << " }, ";
      return j;
    };
    auto globalShape = [](DictionaryAttr d) -> SmallVector<int64_t> {
      SmallVector<int64_t> v;
      if (auto a = d.getAs<DenseI64ArrayAttr>("shape"))
        v.assign(a.asArrayRef().begin(), a.asArrayRef().end());
      return v;
    };
    for (size_t d = 0; d < dists.size(); ++d) {
      const DistInfo &di = dists[d];
      os << "    { \"name\": \"" << di.name << "\", \"shape\": [";
      // The manifest carries the whole (global) tensor shape; the host
      // splits a "rows" tensor into T slabs. The dtensor shape already is
      // the global one (rowsOf divides it by T for the per-band rows), so
      // it is emitted verbatim. Only the rows × cols fallback (shape not
      // tracked) holds a per-band row count and is scaled back up.
      SmallVector<int64_t> gsh;
      if (di.spmd)
        gsh = globalShape(di.spmd);
      if (!gsh.empty()) {
        for (size_t i = 0; i < gsh.size(); ++i)
          os << (i ? ", " : "") << gsh[i];
      } else if (di.shape.empty()) {
        int64_t fullR = di.rowTiled ? di.r * T : di.r;
        os << fullR;
        if (di.c) os << ", " << di.c;
      } else {
        for (size_t i = 0; i < di.shape.size(); ++i) {
          if (i) os << ", ";
          os << di.shape[i];
        }
      }
      os << "], \"dtype\": \"" << di.dtype << "\", ";
      if (di.spmd)
        os << spmdJson(di.pe, di.spmd);
      place(di.pe, di.rowTiled);
      os << (d + 1 < dists.size() ? "," : "") << "\n";
    }
    os << "  ],\n  \"outputs\": [\n";
    for (size_t oi = 0; oi < outputs.size(); ++oi) {
      const OutputInfo &o = outputs[oi];
      // Use the collect's recorded shape; outShape[o.pe] would only
      // be correct if every output came from a different PE.
      SmallVector<int64_t> gsh;
      if (o.spmd)
        gsh = globalShape(o.spmd);
      const auto &osh = !gsh.empty()        ? ArrayRef<int64_t>(gsh)
                        : !o.shape.empty() ? ArrayRef<int64_t>(o.shape)
                                           : ArrayRef<int64_t>(outShape[o.pe]);
      os << "    { \"name\": \"" << o.name << "\", \"shape\": [";
      // The collect's dtensor shape is global, like the inputs' (above).
      for (size_t i = 0; i < osh.size(); ++i) {
        if (i) os << ", ";
        os << osh[i];
      }
      os << "], \"dtype\": \"" << o.dtype << "\", ";
      if (o.spmd)
        os << spmdJson(o.pe, o.spmd);
      place(o.pe, o.sharded);
      os << (oi + 1 < outputs.size() ? "," : "") << "\n";
    }
    os << "  ]\n}\n";
  }

  EmitResult result;
  result.layoutCsl = layout;
  result.peCsl = pe;
  result.manifestJson = manifest;
  result.sourcemapJson =
      std::string("{\n  \"entries\": [\n    { \"file\": \"pe.csl\", "
                  "\"line\": 1, \"fabric_op\": \"fabric.program\", "
                  "\"fabric_loc\": \"") +
      jsonEscape(locStr(program)) + "\", \"detail\": \"graph " +
      std::to_string(n) + " rects, " + std::to_string(R) +
      " routes\" }\n  ]\n}\n";
  return result;
}

/// Inspect a program's dtensor shard layouts for the row-replicated composer
/// (DESIGN.md §17.5 step 5). Returns 0 when nothing is sharded; T >= 2 when
/// every sharded dtensor is uniformly row-sharded `shard [T,1]`; -1 when the
/// sharding is something the row-replicated composer cannot handle — a
/// trailing-dimension shard, or two different row factors in one program.
int uniformRowTiles(ProgramOp program) {
  int tiles = 0;
  bool bad = false;
  program.walk([&](Operation *op) {
    for (Value v : op->getResults()) {
      auto d = dyn_cast<DTensorType>(v.getType());
      if (!d || d.getLayout().empty())
        continue;
      int64_t prod = 1;
      for (int64_t s : d.getLayout())
        prod *= s;
      if (prod == 1)
        continue; // an explicit `[1,...,1]` layout is just unsharded
      int rf = rowShardFactor(d);
      if (rf != prod) {
        bad = true; // sharded on a trailing dimension
        return;
      }
      if (tiles == 0)
        tiles = rf;
      else if (tiles != rf)
        bad = true; // two different row factors in one program
    }
  });
  return bad ? -1 : tiles;
}

/// Dispatch a multi-rectangle Fabric program to the right composer by
/// inspecting its route topology: a linear chain, fan-out, fan-in, or a
/// residual diamond — anything else falls through to the generic graph
/// composer. DESIGN.md §12.6.
FailureOr<EmitResult> emitPipeline(ProgramOp program) {
  SmallVector<RectOp> rects;
  program.getBody().walk([&](RectOp r) { rects.push_back(r); });
  int n = static_cast<int>(rects.size());
  if (n < 2) {
    program.emitOpError("pipeline emitter needs at least two rectangles");
    return failure();
  }
  auto kernelOf = [](RectOp r) -> KernelOp {
    KernelOp found;
    for (Operation &op : r.getBody().front())
      if (auto k = dyn_cast<KernelOp>(op))
        found = k;
    return found;
  };
  SmallVector<KernelOp> ks;
  for (RectOp r : rects) {
    KernelOp k = kernelOf(r);
    if (!k) {
      program.emitOpError("each rectangle of a pipeline must contain a kernel");
      return failure();
    }
    ks.push_back(k);
  }
  // Row-replicated composition (DESIGN.md §17.5 step 5). When a program's
  // dtensors are uniformly row-sharded `shard [T,1]`, each stage occupies a
  // T-PE column and the whole chain runs on T independent PE rows. The
  // row-replicated path supports a linear chain; other topologies and other
  // shardings are a typed error until later step-5 increments.
  int tiles = uniformRowTiles(program);
  if (tiles < 0) {
    program.emitOpError("composer: dtensor sharding the row-replicated "
                        "composer cannot handle — a trailing-dimension shard, "
                        "or mixed row factors (DESIGN.md §17.5 step 5)");
    return failure();
  }
  if (tiles >= 2) {
    // A uniformly row-sharded program composes onto T replica bands. A linear
    // chain takes the streamlined linear composer; any other topology —
    // fan-out, fan-in, residual, an arbitrary DAG — takes the generic graph
    // composer, which row-replicates its boustrophedon placement.
    auto resolveR = [](Value v) -> Value {
      if (auto r = v.getDefiningOp<RouteOp>())
        return r.getSource();
      return v;
    };
    auto rectRes = [](RectOp r) -> Value {
      return r.getOperation()->getNumResults() ? r.getOperation()->getResult(0)
                                               : Value();
    };
    bool linear = true;
    for (int i = 1; i < n; ++i) {
      Value in0 = ks[i].getInputs().empty() ? Value()
                                            : resolveR(ks[i].getInputs()[0]);
      if (in0 != rectRes(rects[i - 1]))
        linear = false;
    }
    // The linear composer's stage model is binary (a streamed intermediate +
    // a host parameter); a unary @gelu stage only the generic composer
    // handles — so a chain containing one takes the graph path, exactly as
    // the non-row-replicated dispatch below does.
    for (KernelOp k : ks)
      if (k.getCallee() == "gelu")
        linear = false;
    if (linear)
      return emitLinearPipeline(rects, ks, program, tiles);
    return emitGraphPipeline(rects, ks, program, tiles);
  }
  // @gelu (a unary kernel) is handled only by the generic composer — the
  // specialised composers' stage models assume binary kernels. Any
  // non-root kernel that's not @gemm or @rmsnorm also can't ride the
  // linear chain — emitLinearPipeline gates pipeline stages 1..N-1 to
  // those two callees only, so e.g. a `gemm -> add` chain has to go to
  // the graph composer here.
  for (KernelOp k : ks)
    if (k.getCallee() == "gelu")
      return emitGraphPipeline(rects, ks, program);
  for (int i = 1; i < n; ++i) {
    StringRef c = ks[i].getCallee();
    if (c != "gemm" && c != "rmsnorm")
      return emitGraphPipeline(rects, ks, program);
  }
  // A bf16 tensor anywhere routes the program to the generic composer — the
  // specialised composers validate f32-only operands. (The device computes
  // f32 regardless; bf16 is a host-boundary dtype, DESIGN §5.4.)
  {
    bool bf16 = false;
    program.walk([&](Operation *op) {
      for (Type t : op->getResultTypes())
        if (auto d = dyn_cast<DTensorType>(t))
          if (d.getElementType().isBF16())
            bf16 = true;
    });
    if (bf16)
      return emitGraphPipeline(rects, ks, program);
  }
  // A graph input shared by ops on different rectangles (the same dist name
  // appearing in more than one rectangle) is handled only by the generic
  // composer — the specialised composers assume each rectangle's host inputs
  // are independent.
  {
    SmallVector<std::pair<std::string, int>> distRect;
    bool shared = false;
    for (int i = 0; i < n; ++i)
      for (Operation &op : rects[i].getBody().front())
        if (auto d = dyn_cast<DistOp>(op)) {
          std::string nm = d.getName().str();
          for (auto &pr : distRect)
            if (pr.first == nm && pr.second != i)
              shared = true;
          distRect.push_back({nm, i});
        }
    if (shared)
      return emitGraphPipeline(rects, ks, program);
  }
  // Classify the topology from the dataflow: which value feeds each stage.
  // Cross-rectangle uses pass through fabric.route ops (inserted before the
  // emitter runs) — resolve a kernel input back to the producing rectangle.
  auto resolve = [](Value v) -> Value {
    if (auto r = v.getDefiningOp<RouteOp>())
      return r.getSource();
    return v;
  };
  auto rectResult = [](RectOp r) -> Value {
    return r.getOperation()->getNumResults() ? r.getOperation()->getResult(0)
                                             : Value();
  };
  bool allFromPrev = true, allFromRoot = true;
  Value root = rectResult(rects[0]);
  for (int i = 1; i < n; ++i) {
    Value in0 = ks[i].getInputs().empty() ? Value()
                                          : resolve(ks[i].getInputs()[0]);
    if (in0 != rectResult(rects[i - 1]))
      allFromPrev = false;
    if (in0 != root)
      allFromRoot = false;
  }
  // A converging @add join is the most specific shape — check it first (its
  // root-feeding `add` would otherwise read as a fan-out leaf). It is a
  // residual (y = x + f(x)) when one joined rectangle is the sublayer of the
  // other (rect 1 consumes rect 0), and a fan-in when the two are independent.
  if (n >= 3 && ks[n - 1].getCallee() == "add" &&
      ks[n - 1].getInputs().size() == 2) {
    Value j0 = resolve(ks[n - 1].getInputs()[0]);
    Value j1 = resolve(ks[n - 1].getInputs()[1]);
    Value p0 = rectResult(rects[0]), pl = rectResult(rects[n - 2]);
    if ((j0 == p0 && j1 == pl) || (j0 == pl && j1 == p0)) {
      // A residual when rects 1..n-2 form a sublayer chain rooted at rect 0;
      // a fan-in when the two joined rectangles are independent producers.
      bool chain = true;
      for (int i = 1; i <= n - 2; ++i) {
        Value in0 = ks[i].getInputs().empty()
                        ? Value()
                        : resolve(ks[i].getInputs()[0]);
        if (in0 != rectResult(rects[i - 1]))
          chain = false;
      }
      if (chain)
        return emitResidualPipeline(rects, ks, program);
      if (n == 3)
        return emitFaninPipeline(rects, ks, program);
    }
  }
  if (allFromPrev)
    return emitLinearPipeline(rects, ks, program);
  if (allFromRoot)
    return emitFanoutPipeline(rects, ks, program);
  // Anything else — arbitrary route DAG — goes to the generic graph composer.
  return emitGraphPipeline(rects, ks, program);
}

//===----------------------------------------------------------------------===//
// Passthrough emitter — a single 1x1 rect made of only `fabric.dist` +
// `fabric.collect` pairs (no `fabric.kernel`). It is the literal "host buffer
// in, host buffer out" program: each collect's value comes directly from a
// dist of the same shape and dtype. The emitted CSL allocates one buffer
// per (in, out) pair and copies in -> out on `main()`. The launch path
// (h2d -> launch -> d2h) round-trips host data through the device.
//
// CerebrasStableHLO uses this for its S0 runtime gate (DESIGN.md §6 in
// CerebrasStableHLO): a `jax.jit(lambda x: x)` lowers to a fabric.program
// with no kernel, and this is the smallest CSL artifact that still
// exercises the full cslc + SdkRuntime path on the simulator.
//===----------------------------------------------------------------------===//

struct PassthroughPair {
  std::string inName;
  std::string outName;
  std::string hostDtype;   // "f32" or "bf16"
  std::vector<int64_t> shape;
  std::string distLoc;
  std::string collectLoc;
};

struct PassthroughSpec {
  std::vector<PassthroughPair> pairs;
  std::vector<int64_t> fabricDims;     // wafer geometry
  std::vector<int64_t> fabricOffsets;  // rect origin
};

FailureOr<PassthroughSpec> matchPassthrough(ProgramOp program) {
  SmallVector<RectOp> rects;
  program.getBody().walk([&](RectOp r) { rects.push_back(r); });
  if (rects.size() != 1)
    return failure();
  RectOp rect = rects.front();
  ArrayRef<int64_t> rshape = rect.getShape();
  if (rshape.size() != 2 || rshape[0] != 1 || rshape[1] != 1)
    return failure();

  // The body must consist only of dist + collect + yield. Any other op
  // (kernel, route, relayout, …) means this isn't a passthrough.
  SmallVector<DistOp> dists;
  SmallVector<CollectOp> collects;
  for (Operation &op : rect.getBody().front()) {
    if (isa<DistOp>(op)) { dists.push_back(cast<DistOp>(op)); continue; }
    if (isa<CollectOp>(op)) {
      collects.push_back(cast<CollectOp>(op));
      continue;
    }
    if (isa<YieldOp>(op)) continue;
    return failure();
  }
  if (dists.empty() || dists.size() != collects.size())
    return failure();

  PassthroughSpec spec;
  for (CollectOp c : collects) {
    auto dist = c.getValue().getDefiningOp<DistOp>();
    if (!dist) return failure();
    auto dt = dyn_cast<DTensorType>(c.getValue().getType());
    if (!dt) return failure();
    std::string hd = hostDtypeOf(dt.getElementType());
    if (hd.empty()) return failure();
    PassthroughPair p;
    p.inName = dist.getName().str();
    p.outName = c.getName().str();
    p.hostDtype = hd;
    p.shape.assign(dt.getShape().begin(), dt.getShape().end());
    p.distLoc = locStr(dist);
    p.collectLoc = locStr(c);
    spec.pairs.push_back(std::move(p));
  }

  // Geometry comes off the program + placed rect. The placement pass sets
  // `origin`; if it didn't run, fall back to [0, 0] so a hand-rolled lit
  // test (no placement) still emits a well-formed manifest.
  ArrayRef<int64_t> pd = program.getFabricDims();
  spec.fabricDims.assign(pd.begin(), pd.end());
  if (auto origin = rect.getOrigin())
    spec.fabricOffsets.assign(origin->begin(), origin->end());
  else
    spec.fabricOffsets = {0, 0};
  return spec;
}

// Total elements per PE for one tensor. The rect is [1, 1] in v1 so a
// tensor of shape [d0, d1, ...] lives on one PE entirely.
int64_t flatElems(ArrayRef<int64_t> shape) {
  int64_t n = 1;
  for (int64_t d : shape) n *= d;
  return n;
}

std::string buildPePassthroughCsl(const PassthroughSpec &spec,
                                  std::vector<SrcEntry> &smap) {
  std::string out;
  llvm::raw_string_ostream os(out);
  auto mark = [&](StringRef op, StringRef loc, StringRef detail) {
    os.flush();
    smap.push_back({"pe.csl", lineOf(out), op.str(), loc.str(), detail.str()});
  };

  os << "// CerebrasHLO passthrough emit — generated, do not edit.\n"
     << "// Source: a fabric.rect with only fabric.dist + fabric.collect\n"
     << "// (no kernel). main() copies each in -> out so h2d -> launch ->\n"
     << "// d2h reads back the same bytes the host wrote.\n\n"
     << "param memcpy_params;\n\n"
     << "const sys_mod = @import_module(\"<memcpy/memcpy>\", "
        "memcpy_params);\n\n";

  for (const auto &p : spec.pairs) {
    int64_t n = flatElems(p.shape);
    mark("fabric.dist", p.distLoc, p.inName);
    os << "// fabric.dist \"" << p.inName << "\"  (host dtype " << p.hostDtype
       << ")\n"
       << "var " << p.inName << ": [" << n << "]f32;\n";
    mark("fabric.collect", p.collectLoc, p.outName);
    os << "// fabric.collect \"" << p.outName << "\"  (host dtype "
       << p.hostDtype << ")\n"
       << "var " << p.outName << ": [" << n << "]f32;\n";
    os << "var " << p.inName << "_ptr: [*]f32 = &" << p.inName << ";\n"
       << "var " << p.outName << "_ptr: [*]f32 = &" << p.outName << ";\n";
  }
  os << "\nfn main() void {\n";
  for (const auto &p : spec.pairs) {
    int64_t n = flatElems(p.shape);
    os << "  for (@range(i16, " << n << ")) |i| {\n"
       << "    " << p.outName << "[i] = " << p.inName << "[i];\n"
       << "  }\n";
  }
  os << "  sys_mod.unblock_cmd_stream();\n"
     << "}\n\n"
     << "comptime {\n";
  for (const auto &p : spec.pairs) {
    os << "  @export_symbol(" << p.inName << "_ptr, \"" << p.inName << "\");\n"
       << "  @export_symbol(" << p.outName << "_ptr, \"" << p.outName
       << "\");\n";
  }
  os << "  @export_symbol(main);\n"
     << "}\n";
  os.flush();
  return out;
}

std::string buildLayoutPassthroughCsl(const PassthroughSpec &spec) {
  std::string out;
  llvm::raw_string_ostream os(out);
  os << "// CerebrasHLO passthrough layout — generated, do not edit.\n"
     << "// Single PE, host-visible buffer per dist/collect pair.\n\n"
     << "const memcpy = @import_module(\"<memcpy/get_params>\", .{\n"
     << "  .width = 1,\n"
     << "  .height = 1,\n"
     << "});\n\n"
     << "layout {\n"
     << "  @set_rectangle(1, 1);\n"
     << "  @set_tile_code(0, 0, \"pe.csl\", .{\n"
     << "    .memcpy_params = memcpy.get_params(0),\n"
     << "  });\n\n";
  for (const auto &p : spec.pairs) {
    os << "  @export_name(\"" << p.inName << "\", [*]f32, true);\n";
    os << "  @export_name(\"" << p.outName << "\", [*]f32, true);\n";
  }
  os << "  @export_name(\"main\", fn()void);\n"
     << "}\n";
  return out;
}

std::string buildPassthroughManifest(const PassthroughSpec &spec) {
  std::string out;
  llvm::raw_string_ostream os(out);
  auto shapeJson = [&](ArrayRef<int64_t> shape) {
    os << "[";
    for (size_t i = 0; i < shape.size(); ++i) {
      if (i) os << ", ";
      os << shape[i];
    }
    os << "]";
  };
  auto io = [&](const PassthroughPair &p, const std::string &name) {
    os << "    { \"name\": \"" << name << "\", \"shape\": ";
    shapeJson(p.shape);
    os << ", \"dtype\": \"" << p.hostDtype << "\" }";
  };
  // fabric_dims / fabric_offsets are what the runtime hands to cslc on
  // the command line — they describe the FULL simulator including reserved
  // I/O columns, not the IR's "effective fabric region" attribute. For a
  // 1x1 rect the WSE3 minimum is [8, 3] with the kernel offset at [4, 1]
  // (the four left-edge columns are reserved). Matches the GEMM P1
  // emitter's hardcoded values so consumers can drive both kernels
  // through one cslc invocation pattern.
  os << "{\n"
     << "  \"arch\": \"wse3\",\n"
     << "  \"kernel\": \"passthrough\",\n"
     << "  \"launch\": \"main\",\n"
     << "  \"rectangle\": { \"shape\": [1, 1], \"origin\": [4, 1] },\n"
     << "  \"fabric_dims\": [8, 3],\n"
     << "  \"fabric_offsets\": [4, 1],\n"
     << "  \"device_dtype\": \"f32\",\n"
     << "  \"inputs\": [\n";
  for (size_t i = 0; i < spec.pairs.size(); ++i) {
    io(spec.pairs[i], spec.pairs[i].inName);
    os << (i + 1 < spec.pairs.size() ? ",\n" : "\n");
  }
  os << "  ],\n"
     << "  \"outputs\": [\n";
  for (size_t i = 0; i < spec.pairs.size(); ++i) {
    io(spec.pairs[i], spec.pairs[i].outName);
    os << (i + 1 < spec.pairs.size() ? ",\n" : "\n");
  }
  os << "  ]\n}\n";
  return out;
}

//===----------------------------------------------------------------------===//
// Single-rect elementwise binary emitter — `fabric.kernel @{add, multiply,
// subtract, maximum, minimum, divide}(A, B) -> C` on a 1x1 PE rectangle.
// Mirrors emitGemm's structure: one CSL buffer per dist + collect, a
// `main()` that walks each element and applies the op. The N-D operand
// shape is flattened to a single contiguous f32 array (CSL doesn't care
// about shape semantics beyond the total element count — same as how the
// gemm emitter treats M*K and K*N).
//
// CerebrasStableHLO's S1 importer (its DESIGN.md §6) lowers a function
// of the shape `f(a, b) = a OP b` to `fabric.kernel @OP(a, b) -> y` on a
// [1, 1] rect; this is the emitter side of that path.
//===----------------------------------------------------------------------===//

struct EwiseSpec {
  std::string op;                  // "add" / "multiply" / "subtract" / ...
  std::string opSymbol;            // "+" / "*" / "-" / "/" / "@max" / "@min"
  Tensor a, b, c;
  std::vector<int64_t> shape;
  std::string kernelLoc;
  std::vector<int64_t> fabricDims;
  std::vector<int64_t> fabricOffsets;
};

FailureOr<EwiseSpec> matchEwiseSingle(ProgramOp program) {
  SmallVector<RectOp> rects;
  program.getBody().walk([&](RectOp r) { rects.push_back(r); });
  if (rects.size() != 1) return failure();
  RectOp rect = rects.front();
  ArrayRef<int64_t> rshape = rect.getShape();
  if (rshape.size() != 2 || rshape[0] != 1 || rshape[1] != 1) return failure();

  KernelOp kernel;
  for (Operation &op : rect.getBody().front())
    if (auto k = dyn_cast<KernelOp>(op))
      kernel = k;
  if (!kernel) return failure();

  // Accept both StableHLO long names (multiply/subtract/divide) and the
  // Fabric composer's short names (mul/sub/div). The CerebrasStableHLO
  // import side now emits short names to keep multi-rect chains
  // accepted by the composer's allow-list, but hand-written lit tests
  // sometimes use the StableHLO long form.
  EwiseSpec spec;
  spec.op = kernel.getCallee().str();
  if (spec.op == "add")        spec.opSymbol = "+";
  else if (spec.op == "multiply" || spec.op == "mul") spec.opSymbol = "*";
  else if (spec.op == "subtract" || spec.op == "sub") spec.opSymbol = "-";
  else if (spec.op == "divide"   || spec.op == "div") spec.opSymbol = "/";
  // maximum / minimum are handled as a per-element conditional below
  // because CSL doesn't have an infix operator for them.
  else if (spec.op == "maximum") spec.opSymbol = "max";
  else if (spec.op == "minimum") spec.opSymbol = "min";
  else return failure();

  if (kernel.getInputs().size() != 2 || kernel.getOutputs().size() != 1)
    return failure();
  auto dt = [](Value v) { return dyn_cast<DTensorType>(v.getType()); };
  DTensorType ta = dt(kernel.getInputs()[0]);
  DTensorType tb = dt(kernel.getInputs()[1]);
  DTensorType tc = dt(kernel.getOutputs()[0]);
  for (DTensorType t : {ta, tb, tc}) {
    if (!t || !t.getElementType().isF32()) return failure();
  }
  if (ta.getShape() != tb.getShape() || ta.getShape() != tc.getShape())
    return failure();

  auto distA = kernel.getInputs()[0].getDefiningOp<DistOp>();
  auto distB = kernel.getInputs()[1].getDefiningOp<DistOp>();
  if (!distA || !distB) return failure();
  CollectOp collect;
  for (Operation *user : kernel.getOutputs()[0].getUsers())
    if (auto c = dyn_cast<CollectOp>(user)) collect = c;
  if (!collect) return failure();

  spec.a = {distA.getName().str(), hostDtypeOf(ta.getElementType()),
            locStr(distA)};
  spec.b = {distB.getName().str(), hostDtypeOf(tb.getElementType()),
            locStr(distB)};
  spec.c = {collect.getName().str(), hostDtypeOf(tc.getElementType()),
            locStr(collect)};
  spec.shape.assign(tc.getShape().begin(), tc.getShape().end());
  spec.kernelLoc = locStr(kernel);
  ArrayRef<int64_t> pd = program.getFabricDims();
  spec.fabricDims.assign(pd.begin(), pd.end());
  if (auto origin = rect.getOrigin())
    spec.fabricOffsets.assign(origin->begin(), origin->end());
  else
    spec.fabricOffsets = {0, 0};
  return spec;
}

std::string buildPeEwiseCsl(const EwiseSpec &spec,
                            std::vector<SrcEntry> &smap) {
  std::string out;
  llvm::raw_string_ostream os(out);
  auto mark = [&](StringRef op, StringRef loc, StringRef detail) {
    os.flush();
    smap.push_back({"pe.csl", lineOf(out), op.str(), loc.str(), detail.str()});
  };
  int64_t N = flatElems(spec.shape);
  const std::string &A = spec.a.name, &B = spec.b.name, &C = spec.c.name;

  os << "// CerebrasHLO single-rect @" << spec.op << " — generated.\n"
     << "// y[i] = a[i] " << spec.opSymbol << " b[i],  N = " << N << "\n\n"
     << "param memcpy_params;\n\n"
     << "const sys_mod = @import_module(\"<memcpy/memcpy>\", "
        "memcpy_params);\n\n"
     << "const N: i16 = " << N << ";\n\n";

  // Same dist feeding both operands (e.g. `x * x`) gives A == B; only
  // declare/export the buffer once.
  const bool sameInput = A == B;
  mark("fabric.dist", spec.a.loc, A);
  os << "var " << A << ": [N]f32;\n";
  if (!sameInput) {
    mark("fabric.dist", spec.b.loc, B);
    os << "var " << B << ": [N]f32;\n";
  }
  mark("fabric.collect", spec.c.loc, C);
  os << "var " << C << ": [N]f32;\n\n"
     << "var " << A << "_ptr: [*]f32 = &" << A << ";\n";
  if (!sameInput)
    os << "var " << B << "_ptr: [*]f32 = &" << B << ";\n";
  os << "var " << C << "_ptr: [*]f32 = &" << C << ";\n\n";

  mark("fabric.kernel", spec.kernelLoc, spec.op);
  os << "fn main() void {\n"
     << "  for (@range(i16, N)) |i| {\n";
  if (spec.op == "maximum" || spec.op == "minimum") {
    StringRef cmp = spec.op == "maximum" ? ">" : "<";
    os << "    if (" << A << "[i] " << cmp << " " << B << "[i]) {\n"
       << "      " << C << "[i] = " << A << "[i];\n"
       << "    } else {\n"
       << "      " << C << "[i] = " << B << "[i];\n"
       << "    }\n";
  } else {
    os << "    " << C << "[i] = " << A << "[i] " << spec.opSymbol << " "
       << B << "[i];\n";
  }
  os << "  }\n"
     << "  sys_mod.unblock_cmd_stream();\n"
     << "}\n\n"
     << "comptime {\n"
     << "  @export_symbol(" << A << "_ptr, \"" << A << "\");\n";
  if (!sameInput)
    os << "  @export_symbol(" << B << "_ptr, \"" << B << "\");\n";
  os << "  @export_symbol(" << C << "_ptr, \"" << C << "\");\n"
     << "  @export_symbol(main);\n"
     << "}\n";
  os.flush();
  return out;
}

std::string buildLayoutEwiseCsl(const EwiseSpec &spec) {
  std::string out;
  llvm::raw_string_ostream os(out);
  os << "// CerebrasHLO single-rect @" << spec.op << " layout — generated.\n\n"
     << "const memcpy = @import_module(\"<memcpy/get_params>\", "
        ".{ .width = 1, .height = 1 });\n\n"
     << "layout {\n"
     << "  @set_rectangle(1, 1);\n"
     << "  @set_tile_code(0, 0, \"pe.csl\", .{\n"
     << "    .memcpy_params = memcpy.get_params(0),\n"
     << "  });\n\n"
     << "  @export_name(\"" << spec.a.name << "\", [*]f32, true);\n";
  if (spec.a.name != spec.b.name)
    os << "  @export_name(\"" << spec.b.name << "\", [*]f32, true);\n";
  os << "  @export_name(\"" << spec.c.name << "\", [*]f32, true);\n"
     << "  @export_name(\"main\", fn()void);\n"
     << "}\n";
  return out;
}

std::string buildEwiseManifest(const EwiseSpec &spec) {
  std::string out;
  llvm::raw_string_ostream os(out);
  auto shapeJson = [&](ArrayRef<int64_t> shape) {
    os << "[";
    for (size_t i = 0; i < shape.size(); ++i) {
      if (i) os << ", ";
      os << shape[i];
    }
    os << "]";
  };
  auto io = [&](const Tensor &t) {
    os << "    { \"name\": \"" << t.name << "\", \"shape\": ";
    shapeJson(spec.shape);
    os << ", \"dtype\": \"" << t.hostDtype << "\" }";
  };
  os << "{\n"
     << "  \"arch\": \"wse3\",\n"
     << "  \"kernel\": \"" << spec.op << "\",\n"
     << "  \"launch\": \"main\",\n"
     << "  \"rectangle\": { \"shape\": [1, 1], \"origin\": [4, 1] },\n"
     << "  \"fabric_dims\": [8, 3],\n"
     << "  \"fabric_offsets\": [4, 1],\n"
     << "  \"device_dtype\": \"f32\",\n"
     << "  \"inputs\": [\n";
  io(spec.a);
  if (spec.a.name != spec.b.name) {
    os << ",\n";
    io(spec.b);
  }
  os << "\n  ],\n"
     << "  \"outputs\": [\n";
  io(spec.c);
  os << "\n  ]\n}\n";
  return out;
}

FailureOr<EmitResult> emitEwiseSingle(ProgramOp program,
                                      const EwiseSpec &spec) {
  EmitResult r;
  std::vector<SrcEntry> smap;
  r.peCsl = buildPeEwiseCsl(spec, smap);
  r.layoutCsl = buildLayoutEwiseCsl(spec);
  r.manifestJson = buildEwiseManifest(spec);
  r.sourcemapJson = buildSourcemap(smap);
  return r;
}

//===----------------------------------------------------------------------===//
// Single-rect unary kernels — `fabric.kernel @gelu(X) -> Y` on a 1x1 PE
// rectangle. Mirrors the elementwise emitter; differs in operand arity
// (1 in, 1 out) and in carrying the kernel body as inline CSL (the @gelu
// formula is the tanh approximation Google's BERT uses, exactly the same
// shape JAX emits for jax.nn.gelu(_, approximate=True)).
//
// CerebrasStableHLO's S2 pattern matcher recognizes that 17-op StableHLO
// chain and lowers it here. Extending to other unary kernels (tanh, exp,
// log, etc.) is a one-line addition to the dispatch.
//===----------------------------------------------------------------------===//

struct UnarySpec {
  std::string op;        // "gelu" | "softmax" | "activation"
  std::string actKind;   // when op == "activation": "relu" | "sigmoid" | "tanh" |
                         //   "silu" | "exp" | "neg" | "sqrt" | "rsqrt" |
                         //   "scalar_{add,mul,sub_rhs,sub_lhs,div_rhs,div_lhs,max,min}"
  std::optional<float> scalarVal;  // for scalar_* kinds
  Tensor x, y;
  std::vector<int64_t> shape;
  std::string kernelLoc;
};

FailureOr<UnarySpec> matchUnarySingle(ProgramOp program) {
  SmallVector<RectOp> rects;
  program.getBody().walk([&](RectOp r) { rects.push_back(r); });
  if (rects.size() != 1) return failure();
  RectOp rect = rects.front();
  ArrayRef<int64_t> rshape = rect.getShape();
  if (rshape.size() != 2 || rshape[0] != 1 || rshape[1] != 1) return failure();

  KernelOp kernel;
  for (Operation &op : rect.getBody().front())
    if (auto k = dyn_cast<KernelOp>(op)) kernel = k;
  if (!kernel) return failure();

  UnarySpec spec;
  spec.op = kernel.getCallee().str();
  if (spec.op != "gelu" && spec.op != "softmax" &&
      spec.op != "log_softmax" && spec.op != "activation")
    return failure();
  if (spec.op == "activation") {
    auto k = kernel->getAttrOfType<StringAttr>("op_kind");
    if (!k) {
      kernel.emitOpError("@activation kernel needs an op_kind attribute "
                         "(relu | sigmoid | tanh | silu)");
      return failure();
    }
    spec.actKind = k.getValue().str();
    static constexpr StringRef kSupported[] = {
        "relu", "sigmoid", "tanh", "silu", "elu", "leaky_relu",
        "log", "softplus", "log_sigmoid",
        "exp", "neg", "sqrt", "rsqrt",
        "scalar_add", "scalar_mul", "scalar_max", "scalar_min",
        "scalar_sub_rhs", "scalar_sub_lhs",
        "scalar_div_rhs", "scalar_div_lhs"};
    bool ok = false;
    for (StringRef s : kSupported) if (s == spec.actKind) { ok = true; break; }
    if (!ok) {
      kernel.emitOpError(
          "@activation op_kind '" + spec.actKind + "' not supported "
          "in single-PE mode");
      return failure();
    }
    // Scalar binops + leaky_relu need the value (slope, in leaky_relu's
    // case) baked in via `scalar_val`.
    if (StringRef(spec.actKind).starts_with("scalar_") ||
        spec.actKind == "leaky_relu") {
      auto sv = kernel->getAttrOfType<FloatAttr>("scalar_val");
      if (!sv) {
        kernel.emitOpError(
            "@activation op_kind '" + spec.actKind + "' requires a "
            "`scalar_val` float attribute");
        return failure();
      }
      spec.scalarVal = (float)sv.getValueAsDouble();
    }
  }
  // @softmax operates row-wise so it needs a 2-D operand; @gelu and
  // @activation are shape-agnostic (flattened to a 1-D PE buffer).
  if (spec.op == "softmax" || spec.op == "log_softmax") {
    auto t = dyn_cast<DTensorType>(kernel.getInputs()[0].getType());
    if (!t || t.getShape().size() != 2) return failure();
  }
  if (kernel.getInputs().size() != 1 || kernel.getOutputs().size() != 1)
    return failure();
  auto dt = [](Value v) { return dyn_cast<DTensorType>(v.getType()); };
  DTensorType tx = dt(kernel.getInputs()[0]);
  DTensorType ty = dt(kernel.getOutputs()[0]);
  for (DTensorType t : {tx, ty}) {
    if (!t || !t.getElementType().isF32()) return failure();
  }
  if (tx.getShape() != ty.getShape()) return failure();

  auto distX = kernel.getInputs()[0].getDefiningOp<DistOp>();
  if (!distX) return failure();
  CollectOp collect;
  for (Operation *user : kernel.getOutputs()[0].getUsers())
    if (auto c = dyn_cast<CollectOp>(user)) collect = c;
  if (!collect) return failure();

  spec.x = {distX.getName().str(), hostDtypeOf(tx.getElementType()),
            locStr(distX)};
  spec.y = {collect.getName().str(), hostDtypeOf(ty.getElementType()),
            locStr(collect)};
  spec.shape.assign(tx.getShape().begin(), tx.getShape().end());
  spec.kernelLoc = locStr(kernel);
  return spec;
}

std::string buildPeUnaryCsl(const UnarySpec &spec,
                            std::vector<SrcEntry> &smap) {
  std::string out;
  llvm::raw_string_ostream os(out);
  auto mark = [&](StringRef op, StringRef loc, StringRef detail) {
    os.flush();
    smap.push_back({"pe.csl", lineOf(out), op.str(), loc.str(), detail.str()});
  };
  int64_t N = 1;
  for (int64_t d : spec.shape) N *= d;
  const std::string &X = spec.x.name, &Y = spec.y.name;

  os << "// CerebrasHLO single-rect @" << spec.op;
  if (spec.op == "activation") os << " kind=" << spec.actKind;
  os << " — generated.\n";
  if (spec.op == "gelu") {
    os << "// y[i] = gelu_tanh(x[i]),  N = " << N << "\n"
       << "// gelu_tanh(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * "
          "(x + 0.044715 * x^3)))\n\n";
  } else if (spec.op == "activation") {
    os << "// y[i] = " << spec.actKind << "(x[i]),  N = " << N << "\n\n";
  } else {
    int64_t rows = spec.shape[0], cols = spec.shape[1];
    os << "// y[r, c] = exp(x[r, c] - max(x[r])) / sum(exp(x[r] - max(x[r])))\n"
       << "// shape = [" << rows << ", " << cols
       << "] — softmax along the last axis\n\n";
  }
  os << "param memcpy_params;\n\n"
     << "const sys_mod = @import_module(\"<memcpy/memcpy>\", "
        "memcpy_params);\n\n"
     << "const math_lib = @import_module(\"<math>\");\n\n"
     << "const N: i16 = " << N << ";\n\n";

  mark("fabric.dist", spec.x.loc, X);
  os << "var " << X << ": [N]f32;\n";
  mark("fabric.collect", spec.y.loc, Y);
  os << "var " << Y << ": [N]f32;\n\n"
     << "var " << X << "_ptr: [*]f32 = &" << X << ";\n"
     << "var " << Y << "_ptr: [*]f32 = &" << Y << ";\n\n";

  mark("fabric.kernel", spec.kernelLoc, spec.op);
  if (spec.op == "gelu") {
    os << "const SQRT_2_OVER_PI: f32 = 0.79788456;\n"
       << "const GELU_C: f32 = 0.044715;\n\n"
       << "fn main() void {\n"
       << "  for (@range(i16, N)) |i| {\n"
       << "    const xv: f32 = " << X << "[i];\n"
       << "    const x2: f32 = xv * xv;\n"
       << "    const x3: f32 = x2 * xv;\n"
       << "    const inner: f32 = SQRT_2_OVER_PI * (xv + GELU_C * x3);\n"
       << "    const t: f32 = math_lib.tanh_f32(inner);\n"
       << "    " << Y << "[i] = 0.5 * xv * (1.0 + t);\n"
       << "  }\n"
       << "  sys_mod.unblock_cmd_stream();\n"
       << "}\n\n";
  } else if (spec.op == "activation") {
    os << "fn main() void {\n"
       << "  for (@range(i16, N)) |i| {\n"
       << "    const xv: f32 = " << X << "[i];\n";
    if (spec.actKind == "relu") {
      os << "    " << Y << "[i] = if (xv > 0.0) xv else 0.0;\n";
    } else if (spec.actKind == "tanh") {
      os << "    " << Y << "[i] = math_lib.tanh_f32(xv);\n";
    } else if (spec.actKind == "sigmoid") {
      os << "    " << Y
         << "[i] = 1.0 / (1.0 + math_lib.exp_f32(-xv));\n";
    } else if (spec.actKind == "silu") {
      os << "    const s: f32 = 1.0 / (1.0 + math_lib.exp_f32(-xv));\n"
         << "    " << Y << "[i] = xv * s;\n";
    } else if (spec.actKind == "exp") {
      os << "    " << Y << "[i] = math_lib.exp_f32(xv);\n";
    } else if (spec.actKind == "neg") {
      os << "    " << Y << "[i] = -xv;\n";
    } else if (spec.actKind == "sqrt") {
      os << "    " << Y << "[i] = math_lib.sqrt_f32(xv);\n";
    } else if (spec.actKind == "rsqrt") {
      os << "    " << Y << "[i] = math_lib.invsqrt_f32(xv);\n";
    } else if (spec.actKind == "log") {
      os << "    " << Y << "[i] = math_lib.log_f32(xv);\n";
    } else if (spec.actKind == "softplus") {
      // softplus(x) = max(x, 0) + log(1 + exp(-|x|))
      os << "    const ax: f32 = if (xv < 0.0) -xv else xv;\n"
         << "    const mx: f32 = if (xv > 0.0) xv else 0.0;\n"
         << "    " << Y << "[i] = mx + math_lib.log_f32(1.0 + "
            "math_lib.exp_f32(-ax));\n";
    } else if (spec.actKind == "log_sigmoid") {
      // log(sig(x)) = min(0, x) - log(1 + exp(-|x|))
      os << "    const ax: f32 = if (xv < 0.0) -xv else xv;\n"
         << "    const mn: f32 = if (xv < 0.0) xv else 0.0;\n"
         << "    " << Y << "[i] = mn - math_lib.log_f32(1.0 + "
            "math_lib.exp_f32(-ax));\n";
    } else if (spec.actKind == "elu") {
      os << "    " << Y << "[i] = if (xv > 0.0) xv else "
            "math_lib.exp_f32(xv) - 1.0;\n";
    } else if (spec.actKind == "leaky_relu") {
      float sv = *spec.scalarVal;
      std::string c;
      llvm::raw_string_ostream csOs(c);
      csOs << llvm::format("%.9e", sv);
      csOs.flush();
      os << "    " << Y << "[i] = if (xv >= 0.0) xv else " << c
         << " * xv;\n";
    } else {
      // scalar_* kinds with a baked constant
      float sv = *spec.scalarVal;
      std::string c;
      llvm::raw_string_ostream csOs(c);
      csOs << llvm::format("%.9e", sv);
      csOs.flush();
      if (spec.actKind == "scalar_add") {
        os << "    " << Y << "[i] = xv + " << c << ";\n";
      } else if (spec.actKind == "scalar_mul") {
        os << "    " << Y << "[i] = xv * " << c << ";\n";
      } else if (spec.actKind == "scalar_sub_rhs") {
        os << "    " << Y << "[i] = xv - " << c << ";\n";
      } else if (spec.actKind == "scalar_sub_lhs") {
        os << "    " << Y << "[i] = " << c << " - xv;\n";
      } else if (spec.actKind == "scalar_div_rhs") {
        os << "    " << Y << "[i] = xv / " << c << ";\n";
      } else if (spec.actKind == "scalar_div_lhs") {
        os << "    " << Y << "[i] = " << c << " / xv;\n";
      } else if (spec.actKind == "scalar_max") {
        os << "    " << Y << "[i] = if (xv > " << c
           << ") xv else " << c << ";\n";
      } else { // scalar_min
        os << "    " << Y << "[i] = if (xv < " << c
           << ") xv else " << c << ";\n";
      }
    }
    os << "  }\n"
       << "  sys_mod.unblock_cmd_stream();\n"
       << "}\n\n";
  } else if (spec.op == "log_softmax") {
    // log_softmax[r, c] = (x[r, c] - max) - log(sum(exp(x[r, :] - max))).
    int64_t rows = spec.shape[0], cols = spec.shape[1];
    os << "const ROWS: i16 = " << rows << ";\n"
       << "const COLS: i16 = " << cols << ";\n\n"
       << "fn main() void {\n"
       << "  for (@range(i16, ROWS)) |r| {\n"
       << "    var m: f32 = " << X << "[r * COLS];\n"
       << "    for (@range(i16, 1, COLS, 1)) |c| {\n"
       << "      const v: f32 = " << X << "[r * COLS + c];\n"
       << "      if (v > m) { m = v; }\n"
       << "    }\n"
       << "    var s: f32 = 0.0;\n"
       << "    for (@range(i16, COLS)) |c| {\n"
       << "      s += math_lib.exp_f32(" << X
       << "[r * COLS + c] - m);\n"
       << "    }\n"
       << "    const lse: f32 = m + math_lib.log_f32(s);\n"
       << "    for (@range(i16, COLS)) |c| {\n"
       << "      " << Y << "[r * COLS + c] = " << X
       << "[r * COLS + c] - lse;\n"
       << "    }\n"
       << "  }\n"
       << "  sys_mod.unblock_cmd_stream();\n"
       << "}\n\n";
  } else {
    // @softmax — per-row, numerically-stable softmax over a 2-D tensor.
    int64_t rows = spec.shape[0], cols = spec.shape[1];
    os << "const ROWS: i16 = " << rows << ";\n"
       << "const COLS: i16 = " << cols << ";\n\n"
       << "fn main() void {\n"
       << "  for (@range(i16, ROWS)) |r| {\n"
       << "    var m: f32 = " << X << "[r * COLS];\n"
       << "    for (@range(i16, 1, COLS, 1)) |c| {\n"
       << "      const v: f32 = " << X << "[r * COLS + c];\n"
       << "      if (v > m) { m = v; }\n"
       << "    }\n"
       << "    var s: f32 = 0.0;\n"
       << "    for (@range(i16, COLS)) |c| {\n"
       << "      const e: f32 = math_lib.exp_f32(" << X
       << "[r * COLS + c] - m);\n"
       << "      " << Y << "[r * COLS + c] = e;\n"
       << "      s += e;\n"
       << "    }\n"
       << "    const inv: f32 = 1.0 / s;\n"
       << "    for (@range(i16, COLS)) |c| {\n"
       << "      " << Y << "[r * COLS + c] *= inv;\n"
       << "    }\n"
       << "  }\n"
       << "  sys_mod.unblock_cmd_stream();\n"
       << "}\n\n";
  }
  os << "comptime {\n"
     << "  @export_symbol(" << X << "_ptr, \"" << X << "\");\n"
     << "  @export_symbol(" << Y << "_ptr, \"" << Y << "\");\n"
     << "  @export_symbol(main);\n"
     << "}\n";
  os.flush();
  return out;
}

std::string buildLayoutUnaryCsl(const UnarySpec &spec) {
  std::string out;
  llvm::raw_string_ostream os(out);
  os << "// CerebrasHLO single-rect @" << spec.op << " layout — generated.\n\n"
     << "const memcpy = @import_module(\"<memcpy/get_params>\", "
        ".{ .width = 1, .height = 1 });\n\n"
     << "layout {\n"
     << "  @set_rectangle(1, 1);\n"
     << "  @set_tile_code(0, 0, \"pe.csl\", .{\n"
     << "    .memcpy_params = memcpy.get_params(0),\n"
     << "  });\n\n"
     << "  @export_name(\"" << spec.x.name << "\", [*]f32, true);\n"
     << "  @export_name(\"" << spec.y.name << "\", [*]f32, true);\n"
     << "  @export_name(\"main\", fn()void);\n"
     << "}\n";
  return out;
}

std::string buildUnaryManifest(const UnarySpec &spec) {
  std::string out;
  llvm::raw_string_ostream os(out);
  auto shapeJson = [&](ArrayRef<int64_t> shape) {
    os << "[";
    for (size_t i = 0; i < shape.size(); ++i) {
      if (i) os << ", ";
      os << shape[i];
    }
    os << "]";
  };
  auto io = [&](const Tensor &t) {
    os << "    { \"name\": \"" << t.name << "\", \"shape\": ";
    shapeJson(spec.shape);
    os << ", \"dtype\": \"" << t.hostDtype << "\" }";
  };
  os << "{\n"
     << "  \"arch\": \"wse3\",\n"
     << "  \"kernel\": \"" << spec.op << "\",\n"
     << "  \"launch\": \"main\",\n"
     << "  \"rectangle\": { \"shape\": [1, 1], \"origin\": [4, 1] },\n"
     << "  \"fabric_dims\": [8, 3],\n"
     << "  \"fabric_offsets\": [4, 1],\n"
     << "  \"device_dtype\": \"f32\",\n"
     << "  \"inputs\": [\n";
  io(spec.x);
  os << "\n  ],\n"
     << "  \"outputs\": [\n";
  io(spec.y);
  os << "\n  ]\n}\n";
  return out;
}

FailureOr<EmitResult> emitUnarySingle(ProgramOp program,
                                      const UnarySpec &spec) {
  EmitResult r;
  std::vector<SrcEntry> smap;
  r.peCsl = buildPeUnaryCsl(spec, smap);
  r.layoutCsl = buildLayoutUnaryCsl(spec);
  r.manifestJson = buildUnaryManifest(spec);
  r.sourcemapJson = buildSourcemap(smap);
  return r;
}

//===-- Single-rect shape ops -------------------------------------------===//
//
// @reshape / @transpose / @broadcast / @reduce / @slice on a 1x1 rect.
// The compute body for each kind already exists as `emit<Op>ComputeFn`
// (the graph composer uses it for its multi-rect stages); here we just
// wrap it in the 1-rect dist/collect boilerplate the simulator runs.
//
// Concat is variadic (2 or 3 inputs) and doesn't fit this 1-input shape
// — handle separately if/when needed.

struct ShapeOpSpec {
  std::string op;                 // "reshape" | "transpose" | "broadcast" |
                                  //   "reduce" | "slice"
  Tensor x, y;
  std::vector<int64_t> inShape, outShape;
  std::string kernelLoc;

  // Per-op extras, populated by matchShapeOpSingle:
  SmallVector<int64_t> transposePerm;    // @transpose
  int64_t bcastMode = 0;                  // @broadcast (0 = tile, 1 = repeat)
  std::string reduceKind;                 // @reduce ("sum" | "max" | "min")
  SmallVector<int64_t> sliceWindow;       // @slice (r0, rs, c0, cs, inCols)
};

FailureOr<ShapeOpSpec> matchShapeOpSingle(ProgramOp program) {
  SmallVector<RectOp> rects;
  program.getBody().walk([&](RectOp r) { rects.push_back(r); });
  if (rects.size() != 1) return failure();
  RectOp rect = rects.front();
  ArrayRef<int64_t> rshape = rect.getShape();
  if (rshape.size() != 2 || rshape[0] != 1 || rshape[1] != 1) return failure();

  KernelOp kernel;
  for (Operation &op : rect.getBody().front())
    if (auto k = dyn_cast<KernelOp>(op)) kernel = k;
  if (!kernel) return failure();

  StringRef callee = kernel.getCallee();
  if (callee != "reshape" && callee != "transpose" && callee != "broadcast" &&
      callee != "reduce" && callee != "slice")
    return failure();
  if (kernel.getInputs().size() != 1 || kernel.getOutputs().size() != 1)
    return failure();
  auto dt = [](Value v) { return dyn_cast<DTensorType>(v.getType()); };
  DTensorType tx = dt(kernel.getInputs()[0]);
  DTensorType ty = dt(kernel.getOutputs()[0]);
  for (DTensorType t : {tx, ty})
    if (!t || !t.getElementType().isF32()) return failure();

  auto distX = kernel.getInputs()[0].getDefiningOp<DistOp>();
  if (!distX) return failure();
  CollectOp collect;
  for (Operation *user : kernel.getOutputs()[0].getUsers())
    if (auto c = dyn_cast<CollectOp>(user)) collect = c;
  if (!collect) return failure();

  ShapeOpSpec s;
  s.op = callee.str();
  s.x = {distX.getName().str(), hostDtypeOf(tx.getElementType()),
         locStr(distX)};
  s.y = {collect.getName().str(), hostDtypeOf(ty.getElementType()),
         locStr(collect)};
  s.inShape.assign(tx.getShape().begin(), tx.getShape().end());
  s.outShape.assign(ty.getShape().begin(), ty.getShape().end());
  s.kernelLoc = locStr(kernel);

  // Per-op attributes.
  if (callee == "transpose") {
    auto p = kernel->getAttrOfType<DenseI64ArrayAttr>("transpose_perm");
    if (!p || (int)p.size() != (int)s.inShape.size()) {
      kernel.emitOpError("@transpose needs a transpose_perm attribute "
                         "matching the input rank");
      return failure();
    }
    s.transposePerm.assign(p.asArrayRef().begin(), p.asArrayRef().end());
  } else if (callee == "broadcast") {
    auto m = kernel->getAttrOfType<IntegerAttr>("bcast_mode");
    s.bcastMode = m ? m.getInt() : 0;
  } else if (callee == "reduce") {
    auto k = kernel->getAttrOfType<StringAttr>("reduce_kind");
    if (!k) {
      kernel.emitOpError("@reduce needs a reduce_kind attribute "
                         "(sum | max | min)");
      return failure();
    }
    s.reduceKind = k.getValue().str();
    // The kernel reduces the last axis, flattening any leading axes into
    // rows. So [R0,R1,...,Rn-1,D] -> [R0,R1,...,Rn-1]: rank-N input with
    // rank N-1 output, both shapes matching except for the dropped tail.
    if (s.inShape.size() < 2 ||
        s.outShape.size() + 1 != s.inShape.size()) {
      kernel.emitOpError("@reduce single-rect expects rank-≥2 input with "
                         "rank-(N-1) output (reduces the last axis; "
                         "leading axes flatten to rows)");
      return failure();
    }
    for (size_t k = 0; k < s.outShape.size(); ++k) {
      if (s.outShape[k] != s.inShape[k]) {
        kernel.emitOpError("@reduce single-rect input/output leading "
                           "shape mismatch (only the last axis is "
                           "reduced)");
        return failure();
      }
    }
  } else if (callee == "slice") {
    auto w = kernel->getAttrOfType<DenseI64ArrayAttr>("slice_window");
    if (!w || w.size() != 5) {
      kernel.emitOpError("@slice needs a 5-entry slice_window "
                         "(rowStart, rowStride, colStart, colStride, inCols)");
      return failure();
    }
    s.sliceWindow.assign(w.asArrayRef().begin(), w.asArrayRef().end());
  }
  // @reshape needs no attributes; the shape change is metadata-only.

  return s;
}

std::string buildPeShapeOpCsl(const ShapeOpSpec &s,
                              std::vector<SrcEntry> &smap) {
  std::string out;
  llvm::raw_string_ostream os(out);
  auto mark = [&](StringRef op, StringRef loc, StringRef detail) {
    os.flush();
    smap.push_back({"pe.csl", lineOf(out), op.str(), loc.str(), detail.str()});
  };
  int64_t inN = 1, outN = 1;
  for (int64_t d : s.inShape) inN *= d;
  for (int64_t d : s.outShape) outN *= d;
  const std::string &X = s.x.name, &Y = s.y.name;

  os << "// CerebrasHLO single-rect @" << s.op << " — generated.\n"
     << "// in[" << s.inShape.size() << "D] " << inN
     << " elems → out[" << s.outShape.size() << "D] " << outN << " elems\n\n"
     << "param memcpy_params;\n\n"
     << "const sys_mod = @import_module(\"<memcpy/memcpy>\", "
        "memcpy_params);\n";
  // <math> only needed for kinds that might emit math.* — keep it harmless.
  os << "const math = @import_module(\"<math>\");\n\n";

  mark("fabric.dist", s.x.loc, X);
  os << "var " << X << ": [" << inN << "]f32;\n";
  mark("fabric.collect", s.y.loc, Y);
  os << "var " << Y << ": [" << outN << "]f32;\n\n"
     << "var " << X << "_ptr: [*]f32 = &" << X << ";\n"
     << "var " << Y << "_ptr: [*]f32 = &" << Y << ";\n\n";

  mark("fabric.kernel", s.kernelLoc, s.op);
  // Emit the compute body via the existing graph-composer helpers, then
  // call it from `main`.
  if (s.op == "reshape") {
    emitReshapeComputeFn(os, "compute", X, Y, std::to_string(outN));
  } else if (s.op == "transpose") {
    emitTransposeComputeFn(os, "compute", X, Y, s.inShape, s.transposePerm);
  } else if (s.op == "broadcast") {
    emitBroadcastComputeFn(os, "compute", X, Y, inN, outN, s.bcastMode);
  } else if (s.op == "reduce") {
    // rank-N input: collapse leading axes to rows, reduce last axis.
    int64_t rows = 1, trail = s.inShape.back();
    for (size_t k = 0; k + 1 < s.inShape.size(); ++k) rows *= s.inShape[k];
    emitReduceComputeFn(os, "compute", X, Y, s.reduceKind, rows, trail);
  } else { // slice
    // emitSliceComputeFn signature varies — wire via raw window for now.
    int64_t r0 = s.sliceWindow[0], rs = s.sliceWindow[1];
    int64_t c0 = s.sliceWindow[2], cs = s.sliceWindow[3];
    int64_t inCols = s.sliceWindow[4];
    int64_t outRows = s.outShape[0], outCols = s.outShape[1];
    os << "fn compute() void {\n"
       << "  for (@range(i16, " << outRows << ")) |r| {\n"
       << "    for (@range(i16, " << outCols << ")) |c| {\n"
       << "      const ir: i16 = " << r0 << " + r * " << rs << ";\n"
       << "      const ic: i16 = " << c0 << " + c * " << cs << ";\n"
       << "      " << Y << "[r * " << outCols << " + c] = "
       << X << "[ir * " << inCols << " + ic];\n"
       << "    }\n"
       << "  }\n"
       << "}\n";
  }
  os << "\nfn main() void {\n"
     << "  compute();\n"
     << "  sys_mod.unblock_cmd_stream();\n"
     << "}\n\n"
     << "comptime {\n"
     << "  @export_symbol(" << X << "_ptr, \"" << X << "\");\n"
     << "  @export_symbol(" << Y << "_ptr, \"" << Y << "\");\n"
     << "  @export_symbol(main);\n"
     << "}\n";
  os.flush();
  return out;
}

std::string buildLayoutShapeOpCsl(const ShapeOpSpec &s) {
  std::string out;
  llvm::raw_string_ostream os(out);
  os << "// CerebrasHLO single-rect @" << s.op << " layout — generated.\n\n"
     << "const memcpy = @import_module(\"<memcpy/get_params>\", "
        ".{ .width = 1, .height = 1 });\n\n"
     << "layout {\n"
     << "  @set_rectangle(1, 1);\n"
     << "  @set_tile_code(0, 0, \"pe.csl\", .{\n"
     << "    .memcpy_params = memcpy.get_params(0),\n"
     << "  });\n\n"
     << "  @export_name(\"" << s.x.name << "\", [*]f32, true);\n"
     << "  @export_name(\"" << s.y.name << "\", [*]f32, true);\n"
     << "  @export_name(\"main\", fn()void);\n"
     << "}\n";
  return out;
}

std::string buildShapeOpManifest(const ShapeOpSpec &s) {
  std::string out;
  llvm::raw_string_ostream os(out);
  auto shapeJson = [&](ArrayRef<int64_t> shape) {
    os << "[";
    for (size_t i = 0; i < shape.size(); ++i) {
      if (i) os << ", ";
      os << shape[i];
    }
    os << "]";
  };
  os << "{\n"
     << "  \"arch\": \"wse3\",\n"
     << "  \"kernel\": \"" << s.op << "\",\n"
     << "  \"launch\": \"main\",\n"
     << "  \"rectangle\": { \"shape\": [1, 1], \"origin\": [4, 1] },\n"
     << "  \"fabric_dims\": [8, 3],\n"
     << "  \"fabric_offsets\": [4, 1],\n"
     << "  \"device_dtype\": \"f32\",\n"
     << "  \"inputs\": [\n    { \"name\": \"" << s.x.name << "\", \"shape\": ";
  shapeJson(s.inShape);
  os << ", \"dtype\": \"" << s.x.hostDtype << "\" }\n  ],\n"
     << "  \"outputs\": [\n    { \"name\": \"" << s.y.name << "\", \"shape\": ";
  shapeJson(s.outShape);
  os << ", \"dtype\": \"" << s.y.hostDtype << "\" }\n  ]\n}\n";
  return out;
}

FailureOr<EmitResult> emitShapeOpSingle(ProgramOp program,
                                        const ShapeOpSpec &spec) {
  EmitResult r;
  std::vector<SrcEntry> smap;
  r.peCsl = buildPeShapeOpCsl(spec, smap);
  r.layoutCsl = buildLayoutShapeOpCsl(spec);
  r.manifestJson = buildShapeOpManifest(spec);
  r.sourcemapJson = buildSourcemap(smap);
  return r;
}

//===-- Single-rect @concat (variadic) ----------------------------------===//
struct ConcatSpec {
  SmallVector<Tensor> xs;
  SmallVector<SmallVector<int64_t>> inShapes;
  Tensor y;
  std::vector<int64_t> outShape;
  int64_t axis = 0;
  std::string kernelLoc;
};

FailureOr<ConcatSpec> matchConcatSingle(ProgramOp program) {
  SmallVector<RectOp> rects;
  program.getBody().walk([&](RectOp r) { rects.push_back(r); });
  if (rects.size() != 1) return failure();
  RectOp rect = rects.front();
  ArrayRef<int64_t> rshape = rect.getShape();
  if (rshape.size() != 2 || rshape[0] != 1 || rshape[1] != 1) return failure();
  KernelOp kernel;
  for (Operation &op : rect.getBody().front())
    if (auto k = dyn_cast<KernelOp>(op)) kernel = k;
  if (!kernel || kernel.getCallee() != "concat") return failure();
  auto inputs = kernel.getInputs();
  if (inputs.size() < 2 || inputs.size() > 3) return failure();
  if (kernel.getOutputs().size() != 1) return failure();
  auto axisAttr = kernel->getAttrOfType<IntegerAttr>("concat_axis");
  if (!axisAttr) {
    kernel.emitOpError("@concat needs a concat_axis attribute");
    return failure();
  }
  ConcatSpec s;
  s.axis = axisAttr.getInt();
  s.kernelLoc = locStr(kernel);
  auto dt = [](Value v) { return dyn_cast<DTensorType>(v.getType()); };
  for (Value in : inputs) {
    auto distOp = in.getDefiningOp<DistOp>();
    if (!distOp) return failure();
    DTensorType t = dt(in);
    if (!t || !t.getElementType().isF32() || t.getShape().size() != 2)
      return failure();
    s.xs.push_back({distOp.getName().str(), hostDtypeOf(t.getElementType()),
                    locStr(distOp)});
    SmallVector<int64_t> sh(t.getShape().begin(), t.getShape().end());
    s.inShapes.push_back(std::move(sh));
  }
  DTensorType ty = dt(kernel.getOutputs()[0]);
  if (!ty || ty.getShape().size() != 2) return failure();
  CollectOp collect;
  for (Operation *u : kernel.getOutputs()[0].getUsers())
    if (auto c = dyn_cast<CollectOp>(u)) collect = c;
  if (!collect) return failure();
  s.y = {collect.getName().str(), hostDtypeOf(ty.getElementType()),
         locStr(collect)};
  s.outShape.assign(ty.getShape().begin(), ty.getShape().end());
  return s;
}

FailureOr<EmitResult> emitConcatSingle(ProgramOp program,
                                       const ConcatSpec &s) {
  EmitResult r;
  std::vector<SrcEntry> smap;
  std::string out;
  llvm::raw_string_ostream os(out);
  auto mark = [&](StringRef op, StringRef loc, StringRef detail) {
    os.flush();
    smap.push_back({"pe.csl", lineOf(out), op.str(), loc.str(), detail.str()});
  };

  int64_t outN = 1;
  for (int64_t d : s.outShape) outN *= d;
  os << "// CerebrasHLO single-rect @concat axis=" << s.axis
     << " — generated.\n\n"
     << "param memcpy_params;\n\n"
     << "const sys_mod = @import_module(\"<memcpy/memcpy>\", "
        "memcpy_params);\n\n";
  SmallVector<std::string> inNames;
  SmallVector<int64_t> inElems;
  SmallVector<int64_t> inR, inC;
  for (size_t k = 0; k < s.xs.size(); ++k) {
    int64_t e = s.inShapes[k][0] * s.inShapes[k][1];
    inElems.push_back(e);
    inNames.push_back(s.xs[k].name);
    inR.push_back(s.inShapes[k][0]);
    inC.push_back(s.inShapes[k][1]);
    mark("fabric.dist", s.xs[k].loc, s.xs[k].name);
    os << "var " << s.xs[k].name << ": [" << e << "]f32;\n";
  }
  mark("fabric.collect", s.y.loc, s.y.name);
  os << "var " << s.y.name << ": [" << outN << "]f32;\n\n";
  for (const auto &n : inNames)
    os << "var " << n << "_ptr: [*]f32 = &" << n << ";\n";
  os << "var " << s.y.name << "_ptr: [*]f32 = &" << s.y.name << ";\n\n";

  mark("fabric.kernel", s.kernelLoc, "concat");
  emitConcatComputeFn(os, "compute", inNames, inR, inC, s.axis, s.y.name,
                      s.outShape[0], s.outShape[1]);

  os << "\nfn main() void {\n"
     << "  compute();\n"
     << "  sys_mod.unblock_cmd_stream();\n"
     << "}\n\n"
     << "comptime {\n";
  for (const auto &n : inNames)
    os << "  @export_symbol(" << n << "_ptr, \"" << n << "\");\n";
  os << "  @export_symbol(" << s.y.name << "_ptr, \"" << s.y.name << "\");\n"
     << "  @export_symbol(main);\n"
     << "}\n";
  os.flush();
  r.peCsl = out;

  // Layout.
  std::string layoutOut;
  llvm::raw_string_ostream lOs(layoutOut);
  lOs << "// CerebrasHLO single-rect @concat layout — generated.\n\n"
      << "const memcpy = @import_module(\"<memcpy/get_params>\", "
         ".{ .width = 1, .height = 1 });\n\n"
      << "layout {\n"
      << "  @set_rectangle(1, 1);\n"
      << "  @set_tile_code(0, 0, \"pe.csl\", .{\n"
      << "    .memcpy_params = memcpy.get_params(0),\n"
      << "  });\n\n";
  for (const auto &n : inNames)
    lOs << "  @export_name(\"" << n << "\", [*]f32, true);\n";
  lOs << "  @export_name(\"" << s.y.name << "\", [*]f32, true);\n"
      << "  @export_name(\"main\", fn()void);\n"
      << "}\n";
  r.layoutCsl = layoutOut;

  // Manifest.
  std::string mOut;
  llvm::raw_string_ostream mOs(mOut);
  auto shapeJson = [&](ArrayRef<int64_t> sh) {
    mOs << "[";
    for (size_t i = 0; i < sh.size(); ++i) {
      if (i) mOs << ", ";
      mOs << sh[i];
    }
    mOs << "]";
  };
  mOs << "{\n"
      << "  \"arch\": \"wse3\",\n"
      << "  \"kernel\": \"concat\",\n"
      << "  \"launch\": \"main\",\n"
      << "  \"rectangle\": { \"shape\": [1, 1], \"origin\": [4, 1] },\n"
      << "  \"fabric_dims\": [8, 3],\n"
      << "  \"fabric_offsets\": [4, 1],\n"
      << "  \"device_dtype\": \"f32\",\n"
      << "  \"inputs\": [\n";
  for (size_t k = 0; k < s.xs.size(); ++k) {
    mOs << "    { \"name\": \"" << s.xs[k].name << "\", \"shape\": ";
    shapeJson(s.inShapes[k]);
    mOs << ", \"dtype\": \"" << s.xs[k].hostDtype << "\" }"
        << (k + 1 < s.xs.size() ? "," : "") << "\n";
  }
  mOs << "  ],\n  \"outputs\": [\n    { \"name\": \"" << s.y.name
      << "\", \"shape\": ";
  shapeJson(s.outShape);
  mOs << ", \"dtype\": \"" << s.y.hostDtype << "\" }\n  ]\n}\n";
  r.manifestJson = mOut;
  r.sourcemapJson = buildSourcemap(smap);
  return r;
}

// Single-rect @gather: table[V, D] f32 + ids[..., N] i32 -> out[..., N, D] f32.
// The CerebrasStableHLO `tryMatchEmbed` matcher absorbs the JAX Embed
// 16-op decomposition (negative-index wrap, bounds check, NaN fill)
// down to a single fabric.kernel @gather(table, ids), so the kernel
// itself can assume ids are already valid in [0, V).
struct GatherSpec {
  Tensor table, ids, y;
  std::vector<int64_t> tableShape;  // [V, D]
  std::vector<int64_t> idsShape;    // [..., (optional trailing 1)]
  std::vector<int64_t> outShape;    // [..., D]
  int64_t V = 0, D = 0;
  int64_t N = 0;                    // product of leading idx dims
  std::string kernelLoc;
};

FailureOr<GatherSpec> matchGatherSingle(ProgramOp program) {
  SmallVector<RectOp> rects;
  program.getBody().walk([&](RectOp r) { rects.push_back(r); });
  if (rects.size() != 1) return failure();
  RectOp rect = rects.front();
  ArrayRef<int64_t> rshape = rect.getShape();
  if (rshape.size() != 2 || rshape[0] != 1 || rshape[1] != 1) return failure();
  KernelOp kernel;
  for (Operation &op : rect.getBody().front())
    if (auto k = dyn_cast<KernelOp>(op)) kernel = k;
  if (!kernel || kernel.getCallee() != "gather") return failure();
  if (kernel.getInputs().size() != 2 || kernel.getOutputs().size() != 1)
    return failure();
  auto dt = [](Value v) { return dyn_cast<DTensorType>(v.getType()); };
  DTensorType tt = dt(kernel.getInputs()[0]);
  DTensorType ti = dt(kernel.getInputs()[1]);
  DTensorType ty = dt(kernel.getOutputs()[0]);
  if (!tt || !ti || !ty) return failure();
  if (!tt.getElementType().isF32() ||
      !ti.getElementType().isInteger(32) ||
      !ty.getElementType().isF32())
    return failure();
  if (tt.getShape().size() != 2) {
    kernel.emitOpError("@gather: table must be rank-2 [V, D]");
    return failure();
  }
  auto tableDist = kernel.getInputs()[0].getDefiningOp<DistOp>();
  auto idsDist   = kernel.getInputs()[1].getDefiningOp<DistOp>();
  if (!tableDist || !idsDist) return failure();
  CollectOp collect;
  for (Operation *u : kernel.getOutputs()[0].getUsers())
    if (auto c = dyn_cast<CollectOp>(u)) collect = c;
  if (!collect) return failure();
  GatherSpec s;
  s.table = {tableDist.getName().str(), "f32", locStr(tableDist)};
  s.ids   = {idsDist.getName().str(),   "i32", locStr(idsDist)};
  s.y     = {collect.getName().str(),   "f32", locStr(collect)};
  s.tableShape.assign(tt.getShape().begin(), tt.getShape().end());
  s.idsShape.assign(ti.getShape().begin(), ti.getShape().end());
  s.outShape.assign(ty.getShape().begin(), ty.getShape().end());
  s.V = s.tableShape[0];
  s.D = s.tableShape[1];
  s.N = 1;
  for (int64_t d : s.idsShape) s.N *= d;
  s.kernelLoc = locStr(kernel);
  return s;
}

FailureOr<EmitResult> emitGatherSingle(ProgramOp program,
                                       const GatherSpec &s) {
  EmitResult r;
  std::vector<SrcEntry> smap;
  std::string out;
  llvm::raw_string_ostream os(out);
  auto mark = [&](StringRef op, StringRef loc, StringRef detail) {
    os.flush();
    smap.push_back({"pe.csl", lineOf(out), op.str(), loc.str(), detail.str()});
  };

  os << "// CerebrasHLO single-rect @gather — generated.\n"
     << "// out[..., d] = table[ids[...], d]\n\n"
     << "param memcpy_params;\n\n"
     << "const sys_mod = @import_module(\"<memcpy/memcpy>\", "
        "memcpy_params);\n\n"
     << "const N: i16 = " << s.N << ";\n"
     << "const D: i16 = " << s.D << ";\n"
     << "const V: i16 = " << s.V << ";\n\n";
  mark("fabric.dist", s.table.loc, s.table.name);
  os << "var " << s.table.name << ": [V*D]f32;\n";
  mark("fabric.dist", s.ids.loc, s.ids.name);
  os << "var " << s.ids.name << ": [N]i32;\n";
  mark("fabric.collect", s.y.loc, s.y.name);
  os << "var " << s.y.name << ": [N*D]f32;\n\n"
     << "var " << s.table.name << "_ptr: [*]f32 = &" << s.table.name << ";\n"
     << "var " << s.ids.name   << "_ptr: [*]i32 = &" << s.ids.name   << ";\n"
     << "var " << s.y.name     << "_ptr: [*]f32 = &" << s.y.name     << ";\n\n";

  mark("fabric.kernel", s.kernelLoc, "gather");
  os << "fn main() void {\n"
     << "  for (@range(i16, N)) |r| {\n"
     << "    const idx: i16 = @as(i16, " << s.ids.name << "[r]);\n"
     << "    for (@range(i16, D)) |d| {\n"
     << "      " << s.y.name << "[r*D + d] = " << s.table.name
     << "[idx*D + d];\n"
     << "    }\n"
     << "  }\n"
     << "  sys_mod.unblock_cmd_stream();\n"
     << "}\n\n"
     << "comptime {\n"
     << "  @export_symbol(" << s.table.name << "_ptr, \"" << s.table.name << "\");\n"
     << "  @export_symbol(" << s.ids.name   << "_ptr, \"" << s.ids.name   << "\");\n"
     << "  @export_symbol(" << s.y.name     << "_ptr, \"" << s.y.name     << "\");\n"
     << "  @export_symbol(main);\n"
     << "}\n";
  os.flush();
  r.peCsl = out;

  std::string lyOut;
  llvm::raw_string_ostream lOs(lyOut);
  lOs << "// CerebrasHLO single-rect @gather layout — generated.\n\n"
      << "const memcpy = @import_module(\"<memcpy/get_params>\", "
         ".{ .width = 1, .height = 1 });\n\n"
      << "layout {\n"
      << "  @set_rectangle(1, 1);\n"
      << "  @set_tile_code(0, 0, \"pe.csl\", .{\n"
      << "    .memcpy_params = memcpy.get_params(0),\n"
      << "  });\n\n"
      << "  @export_name(\"" << s.table.name << "\", [*]f32, true);\n"
      << "  @export_name(\"" << s.ids.name   << "\", [*]i32, true);\n"
      << "  @export_name(\"" << s.y.name     << "\", [*]f32, true);\n"
      << "  @export_name(\"main\", fn()void);\n"
      << "}\n";
  r.layoutCsl = lyOut;

  std::string mOut;
  llvm::raw_string_ostream mOs(mOut);
  auto shapeJson = [&](ArrayRef<int64_t> sh) {
    mOs << "[";
    for (size_t i = 0; i < sh.size(); ++i) {
      if (i) mOs << ", ";
      mOs << sh[i];
    }
    mOs << "]";
  };
  mOs << "{\n"
      << "  \"arch\": \"wse3\",\n"
      << "  \"kernel\": \"gather\",\n"
      << "  \"launch\": \"main\",\n"
      << "  \"rectangle\": { \"shape\": [1, 1], \"origin\": [4, 1] },\n"
      << "  \"fabric_dims\": [8, 3],\n"
      << "  \"fabric_offsets\": [4, 1],\n"
      << "  \"device_dtype\": \"f32\",\n"
      << "  \"inputs\": [\n"
      << "    { \"name\": \"" << s.table.name << "\", \"shape\": ";
  shapeJson(s.tableShape);
  mOs << ", \"dtype\": \"f32\" },\n"
      << "    { \"name\": \"" << s.ids.name << "\", \"shape\": ";
  shapeJson(s.idsShape);
  mOs << ", \"dtype\": \"i32\" }\n  ],\n"
      << "  \"outputs\": [\n    { \"name\": \"" << s.y.name
      << "\", \"shape\": ";
  shapeJson(s.outShape);
  mOs << ", \"dtype\": \"f32\" }\n  ]\n}\n";
  r.manifestJson = mOut;
  r.sourcemapJson = buildSourcemap(smap);
  return r;
}

FailureOr<EmitResult> emitPassthrough(ProgramOp program,
                                     const PassthroughSpec &spec) {
  EmitResult r;
  std::vector<SrcEntry> smap;
  r.peCsl = buildPePassthroughCsl(spec, smap);
  r.layoutCsl = buildLayoutPassthroughCsl(spec);
  r.manifestJson = buildPassthroughManifest(spec);
  r.sourcemapJson = buildSourcemap(smap);
  return r;
}

} // namespace

FailureOr<EmitResult> cerebrashlo::emit::emitCsl(ProgramOp program) {
  // A surviving non-identity fabric.relayout is an on-fabric re-shard
  // (DESIGN.md §17.5 step 5). A standalone `dist -> relayout -> collect`
  // program is lowered to on-fabric routing by emitRelayoutKernel; any other
  // relayout placement is not yet lowered — fail typed, never emit silently
  // wrong CSL.
  SmallVector<RelayoutOp> relayouts;
  program.walk([&](RelayoutOp r) { relayouts.push_back(r); });
  if (!relayouts.empty()) {
    int kernelCount = 0;
    program.walk([&](KernelOp) { ++kernelCount; });
    if (relayouts.size() == 1 && kernelCount == 0)
      return emitRelayoutKernel(program, relayouts[0]);
    // Slice 2d (DESIGN.md §17.5): the front-door pattern `[P,P] gemm +
    // shard[P,P] -> [] relayout + [1,1] add' lowers to the slice-2c.3
    // composed CSL — SUMMA + on-fabric gather + on-fabric route + add at
    // the consumer. Match the topology and dispatch.
    //
    // Slice 3 (stays-distributed) is a strict perf improvement over
    // slice 2d for the same IR pattern (2.77x at M=64 P=4). Opt in via
    // the `--prefer-distributed` cl::opt; default stays on slice 2d so
    // existing examples + runners (which expect snake output at a [1,1]
    // consumer) keep working. Slice 3 only supports add/mul today.
    SmallVector<RectOp> rects;
    program.getBody().walk([&](RectOp r) { rects.push_back(r); });
    if (relayouts.size() == 1 && rects.size() == 2 &&
        rects[0].getShape().size() == 2 && rects[0].getShape()[0] > 1 &&
        rects[0].getShape()[0] == rects[0].getShape()[1] &&
        rects[1].getShape().size() == 2 && rects[1].getShape()[0] == 1 &&
        rects[1].getShape()[1] == 1) {
      KernelOp gK, aK;
      rects[0].walk([&](KernelOp k) { gK = k; });
      rects[1].walk([&](KernelOp k) { aK = k; });
      if (gK && aK && gK.getCallee() == "gemm") {
        if (PreferDistributed &&
            (aK.getCallee() == "add" || aK.getCallee() == "gelu" ||
             aK.getCallee() == "mul" || aK.getCallee() == "sub" ||
             aK.getCallee() == "div" || aK.getCallee() == "rmsnorm" ||
             aK.getCallee() == "softmax")) {
          auto r = emitComposedSpatialDistributed(program);
          if (succeeded(r)) return r;
          // Distributed emission failed (e.g., shape not square) — fall
          // through to slice 2d. softmax has no slice 2d equivalent — if
          // we ever lose the distributed path we'll need one.
        }
        if (aK.getCallee() == "add" || aK.getCallee() == "gelu" ||
            aK.getCallee() == "mul" || aK.getCallee() == "sub" ||
            aK.getCallee() == "div" || aK.getCallee() == "rmsnorm")
          return emitComposedSpatial2Op(program);
      }
    }
    // Slice 2b.3 chained (DESIGN.md §17.5): the transformer FFN pattern.
    // 2N rects + (2N-1) relayouts, N>=2, alternating [P,P] gemm and
    // [1,1] consumer. Block 0's gemm has 2 host dists; blocks 1..N-1
    // each have 1 (A arrives via the inter route from the previous
    // consumer). The two-relayout-direction signature (shard↔unsharded
    // interleaved per stage) distinguishes the chained from the
    // K-parallel pattern (parallel has only shard→unsharded relayouts).
    //
    // With --prefer-distributed and a uniform supported consumer kind
    // across all stages, route through slice-3 multi-stage instead —
    // 2.16x faster than slice 2b.3 chained at M=64 N=2 because the
    // per-stage gather/route/scatter overhead is eliminated entirely.
    if (rects.size() >= 4 && rects.size() % 2 == 0 &&
        relayouts.size() == rects.size() - 1) {
      auto isSquarePxP = [](RectOp r) {
        auto s = r.getShape();
        return s.size() == 2 && s[0] > 1 && s[0] == s[1];
      };
      auto is11ch = [](RectOp r) {
        auto s = r.getShape();
        return s.size() == 2 && s[0] == 1 && s[1] == 1;
      };
      auto isSupportedConsumer = [](StringRef c) {
        return c == "add" || c == "gelu" || c == "mul" || c == "sub" ||
               c == "div" || c == "rmsnorm" || c == "softmax";
      };
      bool chainOk = true;
      for (size_t i = 0; i + 1 < rects.size() && chainOk; i += 2) {
        if (!isSquarePxP(rects[i]) || !is11ch(rects[i + 1])) {
          chainOk = false;
          break;
        }
        KernelOp g, c;
        rects[i].walk([&](KernelOp k) { g = k; });
        rects[i + 1].walk([&](KernelOp k) { c = k; });
        if (!g || !c || g.getCallee() != "gemm" ||
            !isSupportedConsumer(c.getCallee())) {
          chainOk = false;
          continue;
        }
      }
      // Slice-3 chained emission supports the full 6-kind set (including
      // rmsnorm) and mixed-kind chains as of the per-stage param work.
      // It caps the chain at 4 stages today; longer chains fall through.
      if (chainOk) {
        if (PreferDistributed) {
          auto r = emitComposedSpatialDistributedChain(program);
          if (succeeded(r)) return r;
          // Fall through to slice 2b.3 chained if slice-3 chain
          // declines (e.g., non-square shapes).
        }
        return emitComposedSpatialChain(program);
      }
    }
    // Slice-3 pre-norm chained: same as above but with a leading [1,1]
    // @rmsnorm that runs on A before stage 0's SUMMA. IR shape is
    // 2N+1 rects + 2N relayouts (N>=2 gemm/consumer pairs). Only the
    // slice-3 stays-distributed emitter knows how to fold the pre-op
    // in — no slice-2 fallback.
    if (PreferDistributed && rects.size() >= 5 &&
        rects.size() % 2 == 1 &&
        relayouts.size() == rects.size() - 1) {
      auto isSquarePxP = [](RectOp r) {
        auto s = r.getShape();
        return s.size() == 2 && s[0] > 1 && s[0] == s[1];
      };
      auto is11pn = [](RectOp r) {
        auto s = r.getShape();
        return s.size() == 2 && s[0] == 1 && s[1] == 1;
      };
      auto isSupportedConsumer = [](StringRef c) {
        return c == "add" || c == "gelu" || c == "mul" || c == "sub" ||
               c == "div" || c == "rmsnorm" || c == "softmax";
      };
      KernelOp k0;
      rects[0].walk([&](KernelOp k) { k0 = k; });
      bool prefixOk = is11pn(rects[0]) && k0 && k0.getCallee() == "rmsnorm";
      bool chainOk = prefixOk;
      for (size_t i = 1; i + 1 < rects.size() && chainOk; i += 2) {
        if (!isSquarePxP(rects[i]) || !is11pn(rects[i + 1])) {
          chainOk = false;
          break;
        }
        KernelOp g, c;
        rects[i].walk([&](KernelOp k) { g = k; });
        rects[i + 1].walk([&](KernelOp k) { c = k; });
        if (!g || !c || g.getCallee() != "gemm" ||
            !isSupportedConsumer(c.getCallee())) {
          chainOk = false;
          break;
        }
      }
      if (chainOk) {
        auto r = emitComposedSpatialDistributedChain(program);
        if (succeeded(r)) return r;
        // No slice-2 fallback for pre-norm chains.
      }
    }
    // Slice-3 mid-chain unary: optional leading [1,1] @rmsnorm + a
    // sequence of {gemm-stage (2 rects), unary stage (1 rect)} stages.
    // This is the full transformer block in one dispatch — collapses
    // pre-norm-attention + pre-norm-FFN into a single slice-3 chain.
    // The emitter does its own rect classification, so the dispatch
    // only enforces the high-level invariants: at least one [P,P], the
    // last rect carries a fabric.collect, all [P,P] share P, and
    // relayouts = rects - 1.
    if (PreferDistributed && rects.size() >= 3) {
      auto is11mc = [](RectOp r) {
        auto s = r.getShape();
        return s.size() == 2 && s[0] == 1 && s[1] == 1;
      };
      auto isPxPmc = [](RectOp r) {
        auto s = r.getShape();
        return s.size() == 2 && s[0] > 1 && s[0] == s[1];
      };
      bool seenGemm = false, allGood = true;
      int sharedP = 0;
      for (RectOp r : rects) {
        if (isPxPmc(r)) {
          int pi = static_cast<int>(r.getShape()[0]);
          if (sharedP == 0) sharedP = pi;
          else if (sharedP != pi) { allGood = false; break; }
          seenGemm = true;
        } else if (!is11mc(r)) {
          allGood = false;
          break;
        }
      }
      if (allGood && seenGemm) {
        CollectOp tail;
        rects.back().walk([&](CollectOp c) { tail = c; });
        if (tail) {
          auto r = emitComposedSpatialDistributedChain(program);
          if (succeeded(r)) return r;
          // No slice-2 fallback for mid-chain unary patterns.
        }
      }
    }
    // Slice 2b.3 multi-block (DESIGN.md §17.5): N parallel
    // Slice-3 shared-input multi-gemm (Q/K/V-style): N gemms all
    // sharing one host A, followed by a single [1,1] @add that fans the
    // N gather outputs in. IR shape: (N+1) rects + N relayouts, the
    // last rect is [1,1] @add with N routed inputs and no host dist,
    // and every [P,P] gemm's FIRST dist carries the same name (the
    // shared A). Lowered to one PxP block running N stages with
    // chain_mode=1 (A stays loaded, SUMMA's fmacs accumulates).
    if (PreferDistributed && rects.size() >= 3 &&
        relayouts.size() + 1 == rects.size()) {
      int nGemms = static_cast<int>(rects.size()) - 1;
      auto isSquarePxP = [](RectOp r) {
        auto s = r.getShape();
        return s.size() == 2 && s[0] > 1 && s[0] == s[1];
      };
      auto is11_si = [](RectOp r) {
        auto s = r.getShape();
        return s.size() == 2 && s[0] == 1 && s[1] == 1;
      };
      bool sharedOk = true;
      StringRef shared;
      for (int i = 0; i < nGemms && sharedOk; ++i) {
        if (!isSquarePxP(rects[i])) { sharedOk = false; break; }
        KernelOp gK;
        DistOp firstD;
        unsigned distCount = 0;
        rects[i].walk([&](Operation *op) {
          if (auto k = dyn_cast<KernelOp>(op)) gK = k;
          if (auto d = dyn_cast<DistOp>(op)) {
            if (distCount++ == 0) firstD = d;
          }
        });
        if (!gK || gK.getCallee() != "gemm" || distCount != 2 || !firstD) {
          sharedOk = false; break;
        }
        if (i == 0) shared = firstD.getName();
        else if (firstD.getName() != shared) sharedOk = false;
      }
      if (sharedOk && is11_si(rects[nGemms])) {
        KernelOp addK;
        unsigned addDists = 0;
        rects[nGemms].walk([&](Operation *op) {
          if (auto k = dyn_cast<KernelOp>(op)) addK = k;
          if (isa<DistOp>(op)) ++addDists;
        });
        if (addK && addK.getCallee() == "add" && addDists == 0) {
          auto r = emitComposedSpatialDistributedSharedInput(program);
          if (succeeded(r)) return r;
          // Fall through if the emitter declines (e.g., non-square).
        }
      }
    }
    // `[P,P] gemm + relayout + [1,1] consumer` chains (N = 2..4) —
    // dispatch to emitComposedSpatialNGemmsParallel. Detection: even
    // count of rects between 4 and 8, half that many relayouts, rects
    // alternate [P,P] / [1,1], and the kernels are gemm + supported
    // consumer.
    if (rects.size() >= 4 && rects.size() <= 8 &&
        rects.size() % 2 == 0 &&
        relayouts.size() * 2 == rects.size()) {
      auto isSquarePxP = [](RectOp r) {
        auto s = r.getShape();
        return s.size() == 2 && s[0] > 1 && s[0] == s[1];
      };
      auto is11 = [](RectOp r) {
        auto s = r.getShape();
        return s.size() == 2 && s[0] == 1 && s[1] == 1;
      };
      auto isSupportedConsumer = [](StringRef c) {
        return c == "add" || c == "gelu" || c == "mul" || c == "sub" ||
               c == "div" || c == "rmsnorm" || c == "softmax";
      };
      bool ok = true;
      for (size_t i = 0; i < rects.size() && ok; i += 2) {
        if (!isSquarePxP(rects[i]) || !is11(rects[i + 1])) {
          ok = false;
          break;
        }
        KernelOp gK, aK;
        rects[i].walk([&](KernelOp k) { gK = k; });
        rects[i + 1].walk([&](KernelOp k) { aK = k; });
        if (!gK || !aK || gK.getCallee() != "gemm" ||
            !isSupportedConsumer(aK.getCallee()))
          ok = false;
      }
      if (ok)
        return emitComposedSpatialNGemmsParallel(program);
    }
    relayouts[0].emitOpError("CSL emitter: this fabric.relayout placement is "
                             "not yet lowered (DESIGN.md §17.5 step 5)");
    return failure();
  }

  // A multi-rectangle program is a composed pipeline (B-2).
  int rectCount = 0;
  program.walk([&](RectOp) { ++rectCount; });
  // @fused rectangles (front-end-generated CSL) only ride the generic graph
  // composer, whatever the rectangle count or topology.
  {
    bool fused = false;
    program.walk([&](KernelOp k) {
      if (k.getCallee() == "fused")
        fused = true;
    });
    if (fused) {
      SmallVector<RectOp> rects;
      SmallVector<KernelOp> ks;
      program.getBody().walk([&](RectOp r) { rects.push_back(r); });
      for (RectOp r : rects) {
        KernelOp found;
        for (Operation &op : r.getBody().front())
          if (auto k = dyn_cast<KernelOp>(op))
            found = k;
        if (!found) {
          r.emitOpError("a program with @fused stages needs a kernel in "
                        "every rectangle");
          return failure();
        }
        ks.push_back(found);
      }
      return emitGraphPipeline(rects, ks, program);
    }
  }
  if (rectCount >= 2)
    return emitPipeline(program);

  // Single rectangle: dispatch on the kernel template named by fabric.kernel.
  KernelOp kernel;
  program.walk([&](KernelOp k) { kernel = k; });
  if (!kernel) {
    // Special case: a 1x1 rect made entirely of fabric.dist + fabric.collect
    // (the CerebrasStableHLO S0 identity shape, DESIGN.md §6) is the literal
    // "host buffer in, host buffer out" program — no compute at all. The
    // passthrough emitter copies each in -> out so the chain still produces
    // a valid CSL artifact and exercises cslc + SdkRuntime end-to-end.
    if (auto ps = matchPassthrough(program); succeeded(ps))
      return emitPassthrough(program, *ps);
    program.emitOpError("no fabric.kernel in the program");
    return failure();
  }
  // The row-tiled emitter (DESIGN §12.6, §17.5 step 3) splits the kernel's M
  // rows across a 1xT PE strip. It is selected by the *layout* on the
  // kernel's output dtensor — `shard [T,1]` — which is the §17 source of
  // truth; a non-square `[T,1]` rect shape is the legacy selector for an
  // unsharded program (the tiling examples predating the layout parameter).
  RectOp theRect;
  program.walk([&](RectOp r) { theRect = r; });
  int layoutT = 0;
  if (!kernel.getOutputs().empty())
    if (auto outT = dyn_cast<DTensorType>(kernel.getOutputs()[0].getType()))
      layoutT = rowShardFactor(outT);
  if (theRect) {
    ArrayRef<int64_t> rs = theRect.getShape();
    bool rectStrip = rs.size() == 2 && rs[0] > 1 && rs[1] == 1;
    if (layoutT > 0) {
      // A T-way row shard must occupy a matching [T,1] PE strip.
      if (!rectStrip || rs[0] != layoutT) {
        kernel.emitOpError("row-sharded output layout [")
            << layoutT << ",1] requires a [" << layoutT
            << ",1] fabric.rect";
        return failure();
      }
      if (kernel.getCallee() == "attention")
        return emitBatchedAttention(program, theRect, kernel, layoutT);
      return emitRowTiledKernel(program, theRect, kernel, layoutT);
    }
    if (rectStrip) {
      if (kernel.getCallee() == "attention")
        return emitBatchedAttention(program, theRect, kernel,
                                    static_cast<int>(rs[0]));
      return emitRowTiledKernel(program, theRect, kernel,
                                static_cast<int>(rs[0]));
    }
  }

  StringRef callee = kernel.getCallee();
  if (callee == "gemm") {
    // A spatial gemm carrying explicit `shard [P,P]` layout on its kernel
    // result is a slice-2a-produced IR — route it through the sub-rect
    // template (DESIGN.md §17.5 slice 2b). The legacy P3 standalone gemm
    // (no shard layout, just a [P,P] rect shape) stays on the SDK SUMMA
    // path so the existing p3_gemm example and bench tooling are unaffected.
    DTensorType resT;
    if (!kernel.getOutputs().empty())
      resT = dyn_cast<DTensorType>(kernel.getOutputs()[0].getType());
    if (resT && blockShardFactor(resT) > 1)
      return emitComposedSpatial(program);
    return emitGemm(program);
  }
  if (callee == "attention")
    return emitAttention(program);
  if (callee == "flash_attention")
    return emitFlashAttention(program);
  if (callee == "rmsnorm")
    return emitRmsNorm(program);
  if (callee == "layernorm")
    return emitLayerNorm(program);
  if (callee == "linear")
    return emitLinear(program);
  if (callee == "swiglu")
    return emitSwiglu(program);
  // Single-PE binary elementwise: @add / @multiply / @subtract / @divide /
  // @maximum / @minimum. The N-D operand shape is flattened; CSL only sees
  // the total element count, mirroring how @gemm is N-aware but not
  // shape-aware. CerebrasStableHLO's S1 importer lands here.
  if (auto es = matchEwiseSingle(program); succeeded(es))
    return emitEwiseSingle(program, *es);
  // Single-PE unary kernels: @gelu (tanh-approx). The S2 pattern matcher
  // on the CerebrasStableHLO side collapses JAX's 17-op GELU
  // decomposition to a fabric.kernel @gelu call that lands here.
  if (auto us = matchUnarySingle(program); succeeded(us))
    return emitUnarySingle(program, *us);
  // Single-PE shape ops: @reshape / @transpose / @broadcast / @reduce /
  // @slice. CerebrasStableHLO's S4 importer (and standalone `jit(x.T)`,
  // `x.sum(axis=-1)`, etc.) lands here.
  if (auto ss = matchShapeOpSingle(program); succeeded(ss))
    return emitShapeOpSingle(program, *ss);
  if (auto cs = matchConcatSingle(program); succeeded(cs))
    return emitConcatSingle(program, *cs);
  if (auto gs = matchGatherSingle(program); succeeded(gs))
    return emitGatherSingle(program, *gs);
  kernel.emitOpError("CSL emitter: unsupported kernel template @") << callee;
  return failure();
}
