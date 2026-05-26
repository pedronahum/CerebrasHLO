//===- XernToFabric.cpp - Xern MLIR -> Fabric dialect ---------------------===//
//
// The P2 front door (DESIGN.md §10). Consumes Xern MLIR — parsed generically
// via the import dialect (D12) — and lowers a `xern.kernel` of N operations
// into an N-rectangle Fabric program: one `fabric.rect` + `fabric.kernel` per
// op, with each op's result threaded into the rectangles that consume it.
// Route insertion and the composer then turn that into composed on-fabric CSL.
//
// Supported Xern ops (operand order preserved):
//   xern.contract           -> @gemm       (2 operands)
//   xern.rmsnorm            -> @rmsnorm    (2 operands)
//   xern.add                -> @add        (2 operands)
//   xern.gelu               -> @gelu       (1 operand)
//   xern.unary{op_kind=gelu} -> @gelu      (1 operand)
//   xern.attention          -> @attention  (3 operands)
//   xat.layernorm_reduce    -> @layernorm  (3 operands: X, gamma, beta)
//   xat.fused_matmul        -> @linear     (3 operands: A, W, bias)
//   xat.fused_swiglu        -> @swiglu     (4 operands: X, Wg, Wu, Wd)
//
// XERN emits activations as a single `xern.unary` op tagged with an `op_kind`
// (`gelu`, ...), not a distinct op per activation; the importer dispatches on
// `op_kind`. `gelu` is the only activation with a kernel template today.
//
// A `xern.collective` (FSDP all-gather, gradient all-reduce) is folded to
// identity: it is a cross-system orchestration op, and CerebrasHLO compiles
// one wafer where the tensor is already whole (DESIGN.md §10).
//
// A `xern.constant` becomes a host-ingest `fabric.dist` named k0, k1, ... —
// the WSE has no device-resident constant, weights stream from the host — and
// its value is recorded on the program as `xern.host_constants`.
//
// A `xern.call` is inlined: the callee kernel's body is spliced in at the call
// site, recursively, so a call-structured composite kernel (XERN's
// `megatron_ffn` -> `column_parallel`/`row_parallel` pattern) flattens to one
// graph of primitive ops. The `main` driver kernel is unwrapped to the
// compute kernel it calls.
//
// xat ingestion. XERN's `xat-decompose` runs before the interception point,
// so a real attention dump arrives as the `xat` dialect. `xat.quantize`
// (a host-boundary precision op — the device is f32) folds to identity; the
// `xat.qk_contract -> xat.softmax_reduce -> xat.sv_contract` triple fuses into
// one `xat.attention` -> the @attention kernel, carrying the QK^T `scale`.
// The fused ops `xat.fused_attention` / `xat.fused_attention_masked` collapse
// to `xat.attention` the same way (Q/K/V are operands 0..2; a masked op with
// `mask_pattern = "causal"` sets a `causal` flag, masking key > query).
// A batched attention — operands with a BatchHeads leading dimension > 1 —
// is N independent 2-D attentions, emitted on a `[T,1]` PE strip (one slice
// per PE); only BatchHeads == 1 stays a `[1,1]` rectangle. A 4-D attention
// (`[Batch,Seq,Heads,HeadDim]`) is `T = Batch*Heads` slices on the strip;
// `xat.batch_heads` on the kernel tells the runtime to transpose the inputs
// into the contiguous `[Batch,Heads,Seq,HeadDim]` batch first.
//
// `xat.layernorm_reduce` -> the @layernorm kernel (a 3-operand norm — X,
// gamma, beta — with its `epsilon` carried onto the kernel). The norm is
// per-row, so a 3-D `[BatchHeads,Seq,FeatureDim]` input collapses cleanly.
//
// `xat.fused_matmul` -> the @linear kernel: `Y = activation(A @ W + bias)`,
// a 3-operand fused matmul. The `activation_kind` is carried onto the kernel
// (`none`/`gelu`); the 1-D bias broadcasts over the rows in the epilogue.
//
// `xat.fused_swiglu` -> the @swiglu kernel: a 4-operand SwiGLU feed-forward,
// `Y = (silu(X @ W_gate) * (X @ W_up)) @ W_down`.
//
// A graph input (a `xern.kernel` block argument) becomes a `fabric.dist` in
// each rectangle that consumes it; an input shared by several ops yields one
// dist per consumer (same name) — the composer loads it onto each PE.
//
// Spatial lowering — automatic. The layout is re-decided here from the
// problem dimensions (DESIGN.md §17.2): a standalone matmul large enough to
// be worth it is emitted on a PxP PE rectangle running the SUMMA template
// rather than a scalar single-PE kernel; a composed (multi-op) graph is
// row-replicated — every activation dtensor gains a `shard [T,1]` layout and
// the §17 composer spreads the whole graph across T independent PE bands,
// each running it on rows/T rows (weights replicated, intermediates on-fabric
// within a band — batch parallelism, how the WSE scales). P and T are
// auto-selected (largest factor leaving each PE a >=16-wide slab of work);
// `--gemm-grid` / `--row-tiles` override them.
//
// Monomorphisation. A CSL kernel is fixed-size, so every named tensor index
// needs a concrete size. A dump from a program with a concrete entry point
// already carries them; a shape-polymorphic dump (XERN named indices left
// dynamic, size -1) is bound by the `--index-sizes=Name=Size,...` option.
// Indices resolve by name — one size per name program-wide — so the flag and
// any dump-concrete sizes must agree, and an unbound dynamic index is a typed
// error naming it.
//
// CSL kernels are 2-D. A tensor with batched leading dimensions
// (`[Batch, Seq, Dim]`) collapses to `[prod(leading), last]` — a contract or
// elementwise op on it is the same op on that 2-D view, the row-major element
// order unchanged. A `xern.contract` is thus a batched matmul: operand 0's
// leading dims fold into the gemm M, operand 1 is the 2-D weight.
//
// SDY ingestion (DESIGN.md §10). A real XERN dump keeps the full `sdy.mesh`
// op and the SDY sharding attributes — XERN feeds many backends and never
// strips sharding. CerebrasHLO does *not* transcribe a logical device mesh
// into a within-wafer `dtensor` layout: the mapping is semantic, not
// mechanical (see the execution-model note). Cerebras scales by weight
// streaming + pure data parallelism — one layer on the whole wafer, no
// tensor/model parallelism — so XERN's mesh axes live at a different
// abstraction level than CerebrasHLO's PE-grid layout. This pass therefore
// *classifies* each sharded graph input from XERN's native `arg_shardings`
// (plain builtin attrs, named indices; the friendlier source), records the
// classification as a `xern.sharding_intent` attribute on the program, and
// deliberately leaves every dtensor unsharded — `fabric-assign-layouts`
// re-decides the within-wafer layout from the PE rectangle.
//
//===----------------------------------------------------------------------===//
#include "cerebrashlo/Dialect/Fabric/IR/FabricOps.h"
#include "cerebrashlo/Dialect/Fabric/IR/FabricTypes.h"
#include "cerebrashlo/Dialect/Fabric/Transforms/Passes.h"
#include "cerebrashlo/Dialect/SdyImport/IR/SdyImport.h"
#include "cerebrashlo/Dialect/XernImport/IR/XernImport.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/IRMapping.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"

#include <random>
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringExtras.h"

#include <algorithm>
#include <numeric>

using namespace mlir;

namespace cerebrashlo {
namespace fabric {

#define GEN_PASS_DEF_XERNTOFABRIC
#include "cerebrashlo/Dialect/Fabric/Transforms/Passes.h.inc"

namespace {

/// An attribute of a generically-parsed Xern op — looked up in both the
/// `<{...}>` properties and the trailing discardable dictionary, since which
/// one a given attribute lands in depends on whether the op was registered.
Attribute opAttr(Operation *op, StringRef name) {
  if (Attribute a = op->getDiscardableAttr(name))
    return a;
  if (auto props =
          dyn_cast_or_null<DictionaryAttr>(op->getPropertiesAsAttribute()))
    return props.get(name);
  return {};
}

/// The Fabric kernel a Xern op lowers to, or "" if the op is unsupported.
/// `xern.unary` is dispatched on its `op_kind` — XERN emits activations as a
/// single `xern.unary` op, not a per-activation op.
StringRef calleeFor(Operation *op) {
  StringRef xernName = op->getName().getStringRef();
  if (xernName == "xern.contract")
    return "gemm";
  if (xernName == "xern.rmsnorm" || xernName == "xat.rms_reduce")
    return "rmsnorm";
  if (xernName == "xern.add")
    return "add";
  if (xernName == "xern.gelu")
    return "gelu";
  if (xernName == "xern.attention" || xernName == "xat.attention")
    return "attention";
  if (xernName == "xern.layernorm" || xernName == "xat.layernorm_reduce")
    return "layernorm";
  if (xernName == "xat.fused_matmul")
    return "linear";
  if (xernName == "xat.fused_swiglu")
    return "swiglu";
  // `xern.unary` is an elementwise activation tagged with `op_kind`. `gelu`
  // keeps its own `@gelu` kernel (every composer path uses it); the other
  // supported activations share one parametrised `@activation` kernel.
  if (xernName == "xern.unary") {
    auto kind = dyn_cast_or_null<StringAttr>(opAttr(op, "op_kind"));
    if (!kind)
      return "";
    StringRef k = kind.getValue();
    if (k == "gelu")
      return "gelu";
    if (k == "relu" || k == "silu" || k == "swish" || k == "sigmoid" ||
        k == "logistic" || k == "tanh" || k == "exp" || k == "neg" ||
        k == "abs" || k == "rsqrt" || k == "sqrt" || k == "sign")
      return "activation";
    return "";
  }
  // `xat.rope_apply` — rotary positional encoding (rotate-half).
  if (xernName == "xat.rope_apply")
    return "rope";
  // `xern.elementwise` is a binary op dispatched on `op_kind`: an `add`
  // reuses the @add kernel; sub/mul/div take the @sub/@mul/@div templates.
  if (xernName == "xern.elementwise") {
    auto kind = dyn_cast_or_null<StringAttr>(opAttr(op, "op_kind"));
    if (kind) {
      StringRef k = kind.getValue();
      if (k == "add" || k == "sub" || k == "mul" || k == "div")
        return k;
    }
    return "";
  }
  // `xern.reduce` over the trailing index: a shape-preserving softmax
  // (kind 4) takes @softmax; a rank-reducing sum/mean/max/min (kinds
  // 0/1/2/3) takes the @reduce kernel.
  if (xernName == "xern.reduce") {
    auto kind = dyn_cast_or_null<IntegerAttr>(opAttr(op, "kind"));
    if (!kind)
      return "";
    int64_t k = kind.getInt();
    if (k == 4 /* Softmax */)
      return "softmax";
    if (k >= 0 && k <= 3 /* Sum/Mean/Max/Min */)
      return "reduce";
    return "";
  }
  // The shape ops — each a single-PE buffer transform (DESIGN.md §10).
  if (xernName == "xern.reshape")
    return "reshape";
  if (xernName == "xern.transpose")
    return "transpose";
  if (xernName == "xern.broadcast")
    return "broadcast";
  if (xernName == "xern.slice")
    return "slice";
  if (xernName == "xern.concatenate")
    return "concat";
  if (xernName == "xern.gather")
    return "gather";
  if (xernName == "xern.scatter")
    return "scatter";
  // Ternary elementwise.
  if (xernName == "xern.select")
    return "select";
  if (xernName == "xern.clamp")
    return "clamp";
  // Padding / reversal / one-hot — small kernels for the shape ops that
  // didn't fit reshape/broadcast/transpose.
  if (xernName == "xern.pad")
    return "pad";
  if (xernName == "xern.reverse")
    return "reverse";
  if (xernName == "xern.one_hot")
    return "one_hot";
  // Extra xat fused ops that map cleanly onto new kernels.
  if (xernName == "xat.fused_qks")
    return "qks";
  if (xernName == "xat.fused_rms_scale")
    return "rms_scale";
  return "";
}

/// The name of a `xern.reduce` rank-reducing kind (0=sum, 1=mean, 2=max,
/// 3=min) — carried onto the @reduce kernel for the emitter to dispatch on.
StringRef reduceKindName(int64_t k) {
  return k == 0 ? "sum" : k == 1 ? "mean" : k == 2 ? "max" : "min";
}

/// Operand count of a Fabric kernel (gelu is unary; attention, layernorm
/// (X, gamma, beta) and linear (A, W, bias) are ternary; swiglu — X and three
/// weight matrices — is 4-ary).
unsigned arityFor(StringRef callee) {
  if (callee == "gelu" || callee == "softmax" || callee == "reshape" ||
      callee == "transpose" || callee == "broadcast" ||
      callee == "activation" || callee == "slice" || callee == "reduce" ||
      callee == "pad" || callee == "reverse" || callee == "one_hot")
    return 1;
  if (callee == "swiglu")
    return 4;
  if (callee == "attention" || callee == "layernorm" ||
      callee == "linear" || callee == "rope" || callee == "scatter" ||
      callee == "select" || callee == "clamp" || callee == "rms_scale")
    return 3;
  return 2; // gemm, rmsnorm, add/sub/mul/div, gather, qks
}

/// Whether operand `idx` of a Fabric kernel is a *row activation* — a tensor
/// whose leading dimension is the M (batch/sequence) axis, which a
/// row-replicated graph splits across PE bands. Operand 0 is the activation
/// for every kernel; a binary elementwise op's operand 1 is one too (both
/// sides share every index). Weights, a norm's gamma/beta, and attention's
/// K/V are replicated onto every band.
bool rowActivationOperand(StringRef callee, unsigned idx) {
  // @gather is the exception: operand 0 is the embedding table (replicated,
  // indexed by vocabulary), operand 1 is the per-row id vector.
  if (callee == "gather")
    return idx == 1;
  if (idx == 0)
    return true;
  // RoPE's cos/sin tables are per-position — row-aligned with the input.
  if (callee == "rope")
    return true;
  return idx == 1 && (callee == "add" || callee == "sub" ||
                      callee == "mul" || callee == "div");
}

/// Whether a kernel is safe to row-replicate — its output row r depends only
/// on input row r, so splitting the rows across PE bands is correct. The
/// shape ops (reshape/transpose/broadcast/slice/concat) re-arrange or
/// re-stride rows, and attention couples them; none can be row-replicated.
bool rowReplicableKernel(StringRef callee) {
  return callee != "attention" && callee != "reshape" &&
         callee != "transpose" && callee != "broadcast" &&
         callee != "slice" && callee != "concat" && callee != "scatter" &&
         callee != "reduce" && callee != "pad" && callee != "reverse" &&
         callee != "one_hot" && callee != "qks";
}

/// Auto layout selection (DESIGN.md §17.2 — the layout is re-decided here,
/// from the problem dimensions). A worthwhile spatial split leaves each PE a
/// real slab of work; below `kMinTile` the SUMMA / routing overhead dominates
/// (the bench learnings). `kGridCap` bounds the rectangle.
///
/// kGridCap=16 was validated end-to-end on the slice-3 substrate
/// (`bench/p_sweep_distributed.sh`): SDK c2d_subrect broadcasts and the
/// per-PE distributed kernel both scale to a 16×16 sub-rect (256 PEs) with
/// no code changes — only the standalone gather-snake path (slice 2c) is
/// limited by the 24-colour budget, and slice-3 doesn't use that snake.
/// At kMinTile=16 the auto-selector only picks P=16 for M,K,N >= 256, so
/// LLaMA-shape probes opt in via explicit `--gemm-grid=16`. Lowering
/// kMinTile globally would change every existing example's layout — kept
/// deliberately conservative; users who want bigger P at smaller shapes
/// set it explicitly.
constexpr int64_t kMinTile = 16;
constexpr int64_t kGridCap = 16;

/// The square SUMMA grid for a standalone M×K×N matmul: the largest P
/// (2..kGridCap) dividing all three dims with every per-PE tile >= kMinTile;
/// 1 = single-PE (not worth a spatial GEMM).
int64_t autoGemmGrid(int64_t M, int64_t K, int64_t N) {
  int64_t g = std::gcd(std::gcd(M, K), N), best = 1;
  for (int64_t p = 2; p <= kGridCap; ++p)
    if (g % p == 0 && M / p >= kMinTile && K / p >= kMinTile &&
        N / p >= kMinTile)
      best = p;
  return best;
}

/// The row-replication factor for a composed graph: the largest T
/// (2..kGridCap) dividing the leading dimension M with each band >= kMinTile
/// rows; 1 = a single band (not worth row-replicating).
int64_t autoRowTiles(int64_t M) {
  int64_t best = 1;
  for (int64_t t = 2; t <= kGridCap; ++t)
    if (M % t == 0 && M / t >= kMinTile)
      best = t;
  return best;
}

/// How XERN's `arg_shardings` `kind` classifies a mesh axis: an `fsdp` axis is
/// data-parallel (a cross-system / SwarmX orchestration concern); any other
/// `shard` is tensor/model-parallel. CerebrasHLO drops both from the layout
/// (DESIGN.md §10 — the mapping is semantic, not mechanical).
StringRef classifyKind(StringRef kind) {
  return kind == "fsdp" ? "data_parallel" : "tensor_parallel";
}

/// The single body block of a `xern.kernel`, or null if it has none.
Block *kernelBody(Operation *k) {
  if (k && k->getNumRegions() == 1 && !k->getRegion(0).empty())
    return &k->getRegion(0).front();
  return nullptr;
}

/// Inline the body of `target` (a `xern.kernel`) in place of `call` (a
/// `xern.call`): clone each callee op just before the call, with the callee's
/// block arguments mapped to the call operands, then forward the callee's
/// returned values onto the call's results. The caller erases `call`.
void inlineXernCall(Operation *call, Operation *target) {
  Block &tbody = *kernelBody(target);
  IRMapping map;
  for (auto [arg, val] :
       llvm::zip(tbody.getArguments(), call->getOperands()))
    map.map(arg, val);
  OpBuilder b(call); // insert the clones just before the call site
  Operation *tret = nullptr;
  for (Operation &top : tbody) {
    if (top.getName().getStringRef() == "xern.return") {
      tret = &top;
      continue;
    }
    b.insert(top.clone(map));
  }
  if (tret)
    for (auto [res, rv] :
         llvm::zip(call->getResults(), tret->getOperands()))
      res.replaceAllUsesWith(map.lookupOrDefault(rv));
}

struct XernToFabricPass : public impl::XernToFabricBase<XernToFabricPass> {
  using impl::XernToFabricBase<XernToFabricPass>::XernToFabricBase;

  void runOnOperation() override {
    ModuleOp module = getOperation();
    MLIRContext *ctx = module.getContext();

    // Index every kernel by symbol, and collect the symbols that are the
    // target of some `xern.call` anywhere in the module.
    DenseMap<StringRef, Operation *> kernelBySym;
    SmallVector<Operation *> kernels;
    DenseSet<StringRef> called;
    for (Operation &op : *module.getBody()) {
      if (op.getName().getStringRef() != "xern.kernel")
        continue;
      kernels.push_back(&op);
      if (auto sym = dyn_cast_or_null<StringAttr>(opAttr(&op, "sym_name")))
        kernelBySym[sym.getValue()] = &op;
    }
    module.walk([&](Operation *op) {
      if (op->getName().getStringRef() == "xern.call")
        if (auto c = dyn_cast_or_null<FlatSymbolRefAttr>(opAttr(op, "callee")))
          called.insert(c.getValue());
    });
    if (kernels.empty()) {
      module.emitError("P2 importer: no xern.kernel in the module");
      return signalPassFailure();
    }

    // Count the `xern.call`s directly in a kernel body.
    auto numCalls = [](Operation *k) {
      unsigned n = 0;
      if (Block *bb = kernelBody(k))
        for (Operation &o : *bb)
          if (o.getName().getStringRef() == "xern.call")
            ++n;
      return n;
    };

    // Select the compute kernel. An "entry" kernel is one no `xern.call`
    // targets. A xernc dump's entry is the `main` driver — argument-less, its
    // body just host constants plus one `xern.call`; the real compute kernel
    // is that call's callee, so a driver is unwrapped to it. Otherwise (a
    // dump with no `main`, or a hand-written single kernel) the entry with
    // block arguments and the highest `diff_order` — the forward/primal
    // kernel, over a `_vjp` backward kernel — is the compute kernel.
    SmallVector<Operation *> entries;
    for (Operation *k : kernels) {
      auto sym = dyn_cast_or_null<StringAttr>(opAttr(k, "sym_name"));
      if (!sym || !called.contains(sym.getValue()))
        entries.push_back(k);
    }
    Operation *kernelOp = nullptr;
    for (Operation *e : entries) {
      Block *bb = kernelBody(e);
      if (!bb || bb->getNumArguments() != 0 || numCalls(e) == 0)
        continue; // not a driver
      if (numCalls(e) == 1) {
        // Unwrap to the callee — its block args are the program's host
        // inputs (the driver only supplies host constants).
        for (Operation &o : *bb)
          if (o.getName().getStringRef() == "xern.call")
            if (auto c = dyn_cast_or_null<FlatSymbolRefAttr>(
                    opAttr(&o, "callee")))
              kernelOp = kernelBySym.lookup(c.getValue());
      } else {
        // A multi-call driver — pick `main` itself and let `xern.call`
        // inlining flatten the body. This is the common shape of dumps
        // that wire together several forward kernels.
        kernelOp = e;
      }
      if (kernelOp)
        break;
    }
    if (!kernelOp) {
      int bestDiff = -1;
      for (Operation *e : entries) {
        Block *bb = kernelBody(e);
        if (!bb || bb->getNumArguments() == 0)
          continue;
        int d = 0;
        if (auto da = dyn_cast_or_null<IntegerAttr>(opAttr(e, "diff_order")))
          d = static_cast<int>(da.getInt());
        if (d > bestDiff) {
          bestDiff = d;
          kernelOp = e;
        }
      }
    }
    // Last resort: any kernel with block arguments, else the first kernel.
    if (!kernelOp)
      for (Operation *k : kernels)
        if (Block *bb = kernelBody(k); bb && bb->getNumArguments() > 0) {
          kernelOp = k;
          break;
        }
    if (!kernelOp)
      kernelOp = kernels.front();
    if (!kernelBody(kernelOp)) {
      kernelOp->emitError("P2 importer: xern.kernel must have a body");
      return signalPassFailure();
    }
    Block &body = *kernelBody(kernelOp);

    // Inline `xern.call` recursively: a call-structured program — a composite
    // kernel calling primitive kernels (XERN's megatron_ffn -> column/row
    // parallel pattern) — flattens to one graph of primitive ops. Each call's
    // callee body is spliced in (DESIGN.md §10).
    {
      unsigned guard = 0;
      bool changed = true;
      while (changed) {
        changed = false;
        for (Operation &op : llvm::make_early_inc_range(body)) {
          if (op.getName().getStringRef() != "xern.call")
            continue;
          auto callee =
              dyn_cast_or_null<FlatSymbolRefAttr>(opAttr(&op, "callee"));
          Operation *target =
              callee ? kernelBySym.lookup(callee.getValue()) : nullptr;
          if (!target) {
            op.emitError("P2 importer: xern.call to an unknown kernel");
            return signalPassFailure();
          }
          if (target == kernelOp || !kernelBody(target)) {
            op.emitError("P2 importer: xern.call target is recursive or has "
                         "no body");
            return signalPassFailure();
          }
          inlineXernCall(&op, target);
          op.erase();
          changed = true;
          if (++guard > 100000) {
            kernelOp->emitError("P2 importer: xern.call inlining did not "
                                "converge (mutually recursive kernels?)");
            return signalPassFailure();
          }
        }
      }
    }

    // xat ingestion (DESIGN.md §10). XERN's `xat-decompose` pass runs before
    // the interception point, so a real attention dump arrives as `xat` ops.
    // Several rewrites fold the dialect into the existing kernel set:
    //   * Host-boundary precision ops — `xat.quantize`, `xern.quantize`,
    //     `xern.dequantize`, `xern.uniform_quantize`, `xern.uniform_dequantize`,
    //     and a same-element-type `xern.convert` — all fold to identity on
    //     this f32-only device.
    //   * `xat.qk_contract -> xat.softmax_reduce -> xat.sv_contract` — the
    //     decomposed attention triple — fuses into one `xat.attention(Q,K,V)`,
    //     which lowers to the @attention kernel; the QK^T `scale` is carried
    //     onto it.
    //   * `xat.flash_attention` / `xat.causal_flash_attention` — semantically
    //     identical to attention (tiled / mask-predicated, same math), so they
    //     rewrite to `xat.attention` with the appropriate scale / causal flag.
    //   * `xern.iota` — a deterministic sequence along one axis. The values
    //     are known at compile time, so the op rewrites to a `xern.constant`
    //     with the materialised dense tensor (the same host-ingest path).
    auto isShapePreserving = [](Operation *op) {
      if (op->getNumOperands() != 1 || op->getNumResults() != 1)
        return false;
      auto in = cast<xern::TensorType>(op->getOperand(0).getType());
      auto out = cast<xern::TensorType>(op->getResult(0).getType());
      if (in.getIndices().size() != out.getIndices().size())
        return false;
      for (size_t d = 0; d < in.getIndices().size(); ++d)
        if (in.getIndices()[d].getSize() != out.getIndices()[d].getSize())
          return false;
      return true;
    };
    for (Operation &op : llvm::make_early_inc_range(body)) {
      StringRef nm = op.getName().getStringRef();
      bool quantFamily = nm == "xat.quantize" || nm == "xern.quantize" ||
                         nm == "xern.dequantize" ||
                         nm == "xern.uniform_quantize" ||
                         nm == "xern.uniform_dequantize";
      // `xern.convert` is identity only when the source and result element
      // types agree (the device is f32, so a real f32 -> bf16 conversion
      // would need actual cast support; XERN dumps for this device emit
      // convert primarily as a no-op or as a tagging op around quant ops).
      bool sameTypeConvert =
          nm == "xern.convert" && op.getNumOperands() == 1 &&
          op.getNumResults() == 1 &&
          cast<xern::TensorType>(op.getOperand(0).getType())
                  .getElementType() ==
              cast<xern::TensorType>(op.getResult(0).getType())
                  .getElementType();
      if (!quantFamily && !sameTypeConvert)
        continue;
      if (!isShapePreserving(&op)) {
        op.emitError("P2 importer: ")
            << nm
            << " on an f32-only device requires matching operand and result "
               "shapes (precision-changing variants are not supported)";
        return signalPassFailure();
      }
      op.getResult(0).replaceAllUsesWith(op.getOperand(0));
      op.erase();
    }
    // `xat.flash_attention` and `xat.causal_flash_attention` — both fold to
    // `xat.attention`, the same math the @attention kernel already runs;
    // tile-loop predication (causal mask, sliding-window) is the kernel's
    // responsibility (today: causal supported, sliding-window is an error).
    for (Operation &op : llvm::make_early_inc_range(body)) {
      StringRef nm = op.getName().getStringRef();
      bool causal = nm == "xat.causal_flash_attention";
      if (nm != "xat.flash_attention" && !causal)
        continue;
      if (op.getNumOperands() != 3 || op.getNumResults() != 1) {
        op.emitError("P2 importer: ")
            << nm << " expects 3 operands (query, key, value) and 1 result";
        return signalPassFailure();
      }
      if (causal) {
        auto mt = dyn_cast_or_null<StringAttr>(opAttr(&op, "mask_type"));
        if (!mt || mt.getValue() != "causal") {
          op.emitError("P2 importer: xat.causal_flash_attention supports "
                       "only mask_type = \"causal\" (sliding-window is not "
                       "supported)");
          return signalPassFailure();
        }
      }
      OperationState st(op.getLoc(), "xat.attention");
      st.addOperands(
          {op.getOperand(0), op.getOperand(1), op.getOperand(2)});
      st.addTypes(op.getResult(0).getType());
      if (auto sc = dyn_cast_or_null<FloatAttr>(opAttr(&op, "scale")))
        st.addAttribute("scale", sc);
      if (causal)
        st.addAttribute("causal", UnitAttr::get(ctx));
      OpBuilder ab(&op);
      Operation *attn = ab.create(st);
      op.getResult(0).replaceAllUsesWith(attn->getResult(0));
      op.erase();
    }
    // Quant-aware / LoRA matmul decomposition. These xat ops expand into
    // small graphs of existing kernels (broadcast / elementwise / contract
    // / constant); the rewrites synthesise the intermediate xern ops so the
    // rest of the importer handles them uniformly.
    //   * `xat.scaled_matmul(lhs, rhs, ls, rs)`        ->
    //         contract(lhs * broadcast(ls), rhs * broadcast(rs))
    //   * `xat.dequant_matmul(lhs, W_q, scale, zp, group_size)` ->
    //         contract(lhs, (W_q - broadcast(zp)) * broadcast(scale))
    //   * `xat.fused_lora_matmul(x, W, A, B, alpha)`   ->
    //         x@W + α · (x@A) @ B    (3 contracts + scalar broadcast + mul + add)
    // The scales may be scalar (rank 0) or per-channel (rank 1) — the
    // existing `xern.broadcast` handles both cases (suffix = leading-axis
    // tile, prefix = trailing-axis repeat); a per-block (rank >= 2) scale
    // shape is a typed error.
    auto buildTensor = [&](ArrayRef<xern::IndexAttr> idx, Type elt) {
      return xern::TensorType::get(ctx, idx, elt);
    };
    // Build a `xern.broadcast` that widens `from` to match `toIdx`. The xern
    // type's index list must be a prefix or suffix of `toIdx`'s by name
    // (the broadcast validation enforces it later).
    auto buildBroadcast = [&](OpBuilder &ab, Location loc, Value from,
                              ArrayRef<xern::IndexAttr> toIdx, Type elt) {
      auto rTy = buildTensor(toIdx, elt);
      SmallVector<Attribute> addedNames;
      // "added_indices" lists the *new* index names — those in toIdx not
      // present in `from`'s. The kernel itself ignores this list (it uses
      // shape arithmetic), so an over-approximation is fine.
      auto fromTy = cast<xern::TensorType>(from.getType());
      DenseSet<StringRef> have;
      for (xern::IndexAttr fi : fromTy.getIndices())
        have.insert(fi.getName().getValue());
      for (xern::IndexAttr ti : toIdx)
        if (!have.count(ti.getName().getValue()))
          addedNames.push_back(ti.getName());
      OperationState st(loc, "xern.broadcast");
      st.addOperands({from});
      st.addTypes({rTy});
      st.addAttribute("added_indices", ArrayAttr::get(ctx, addedNames));
      return ab.create(st)->getResult(0);
    };
    // Build a `xern.elementwise` op for a given kind.
    auto buildElemwise = [&](OpBuilder &ab, Location loc, Value a, Value b,
                             StringRef kind) {
      OperationState st(loc, "xern.elementwise");
      st.addOperands({a, b});
      st.addTypes({a.getType()});
      st.addAttribute("op_kind", StringAttr::get(ctx, kind));
      return ab.create(st)->getResult(0);
    };
    // Build a `xern.contract` that contracts the trailing index of `a`
    // against the leading index of `b`. The shared index name is the one
    // both tensors agree on at that position.
    auto buildContract = [&](OpBuilder &ab, Location loc, Value a, Value b) {
      auto aTy = cast<xern::TensorType>(a.getType());
      auto bTy = cast<xern::TensorType>(b.getType());
      StringRef shared = aTy.getIndices().back().getName().getValue();
      // Result indices: a's leading dims + b's trailing index.
      SmallVector<xern::IndexAttr> rIdx;
      for (size_t i = 0; i + 1 < aTy.getIndices().size(); ++i)
        rIdx.push_back(aTy.getIndices()[i]);
      rIdx.push_back(bTy.getIndices().back());
      auto rTy = buildTensor(rIdx, aTy.getElementType());
      OperationState st(loc, "xern.contract");
      st.addOperands({a, b});
      st.addTypes({rTy});
      st.addAttribute("contracted_indices",
                      ArrayAttr::get(ctx, {StringAttr::get(ctx, shared)}));
      return ab.create(st)->getResult(0);
    };
    // `xat.scaled_matmul` decomposition.
    for (Operation &op : llvm::make_early_inc_range(body)) {
      if (op.getName().getStringRef() != "xat.scaled_matmul")
        continue;
      if (op.getNumOperands() != 4 || op.getNumResults() != 1) {
        op.emitError("P2 importer: xat.scaled_matmul expects 4 operands "
                     "(lhs, rhs, lhs_scale, rhs_scale) and 1 result");
        return signalPassFailure();
      }
      Value lhs = op.getOperand(0), rhs = op.getOperand(1);
      Value ls = op.getOperand(2), rs = op.getOperand(3);
      auto lsTy = cast<xern::TensorType>(ls.getType());
      auto rsTy = cast<xern::TensorType>(rs.getType());
      if (lsTy.getIndices().size() > 1 || rsTy.getIndices().size() > 1) {
        op.emitError("P2 importer: unsupported xat.scaled_matmul — only "
                     "scalar or per-channel (rank <= 1) scales are "
                     "supported (per-block / per-group scales would need "
                     "a more elaborate decomposition)");
        return signalPassFailure();
      }
      auto lhsTy = cast<xern::TensorType>(lhs.getType());
      auto rhsTy = cast<xern::TensorType>(rhs.getType());
      OpBuilder ab(&op);
      Value lsBc = buildBroadcast(ab, op.getLoc(), ls, lhsTy.getIndices(),
                                  lhsTy.getElementType());
      Value rsBc = buildBroadcast(ab, op.getLoc(), rs, rhsTy.getIndices(),
                                  rhsTy.getElementType());
      Value lhsS = buildElemwise(ab, op.getLoc(), lhs, lsBc, "mul");
      Value rhsS = buildElemwise(ab, op.getLoc(), rhs, rsBc, "mul");
      Value y = buildContract(ab, op.getLoc(), lhsS, rhsS);
      op.getResult(0).replaceAllUsesWith(y);
      op.erase();
    }
    // `xat.dequant_matmul` decomposition.
    for (Operation &op : llvm::make_early_inc_range(body)) {
      if (op.getName().getStringRef() != "xat.dequant_matmul")
        continue;
      if (op.getNumOperands() != 4 || op.getNumResults() != 1) {
        op.emitError("P2 importer: xat.dequant_matmul expects 4 operands "
                     "(lhs, weight_quant, scale, zero_point) and 1 result");
        return signalPassFailure();
      }
      Value lhs = op.getOperand(0), wq = op.getOperand(1);
      Value scale = op.getOperand(2), zp = op.getOperand(3);
      auto scaleTy = cast<xern::TensorType>(scale.getType());
      auto zpTy = cast<xern::TensorType>(zp.getType());
      if (scaleTy.getIndices().size() > 1 || zpTy.getIndices().size() > 1) {
        op.emitError("P2 importer: unsupported xat.dequant_matmul — only "
                     "scalar or per-channel (rank <= 1) scale and "
                     "zero_point are supported");
        return signalPassFailure();
      }
      auto wqTy = cast<xern::TensorType>(wq.getType());
      OpBuilder ab(&op);
      Value zpBc = buildBroadcast(ab, op.getLoc(), zp, wqTy.getIndices(),
                                  wqTy.getElementType());
      Value wSub = buildElemwise(ab, op.getLoc(), wq, zpBc, "sub");
      Value sBc = buildBroadcast(ab, op.getLoc(), scale, wqTy.getIndices(),
                                 wqTy.getElementType());
      Value w = buildElemwise(ab, op.getLoc(), wSub, sBc, "mul");
      Value y = buildContract(ab, op.getLoc(), lhs, w);
      op.getResult(0).replaceAllUsesWith(y);
      op.erase();
    }
    // `xat.fused_lora_matmul` decomposition: y = x@W + α · (x@A)@B.
    for (Operation &op : llvm::make_early_inc_range(body)) {
      if (op.getName().getStringRef() != "xat.fused_lora_matmul")
        continue;
      if (op.getNumOperands() != 4 || op.getNumResults() != 1) {
        op.emitError("P2 importer: xat.fused_lora_matmul expects 4 operands "
                     "(lhs, rhs, lora_a, lora_b) and 1 result");
        return signalPassFailure();
      }
      auto alphaA = dyn_cast_or_null<FloatAttr>(opAttr(&op, "alpha"));
      if (!alphaA) {
        op.emitError("P2 importer: xat.fused_lora_matmul needs an `alpha` "
                     "f32 attribute");
        return signalPassFailure();
      }
      Value x = op.getOperand(0), W = op.getOperand(1);
      Value A = op.getOperand(2), B = op.getOperand(3);
      auto resTy = cast<xern::TensorType>(op.getResult(0).getType());
      OpBuilder ab(&op);
      // The three matmuls: main = x@W, xa = x@A, xab = xa@B.
      Value main = buildContract(ab, op.getLoc(), x, W);
      Value xa = buildContract(ab, op.getLoc(), x, A);
      Value xab = buildContract(ab, op.getLoc(), xa, B);
      // The α scale — materialise as a rank-0 `xern.constant`, broadcast to
      // the result shape, elementwise-mul.
      auto scalarTy = buildTensor({}, resTy.getElementType());
      auto denseTy =
          RankedTensorType::get({}, resTy.getElementType());
      Attribute alphaDense =
          DenseElementsAttr::get(denseTy, ArrayRef<float>(
                                              {static_cast<float>(
                                                  alphaA.getValueAsDouble())}));
      OperationState cst(op.getLoc(), "xern.constant");
      cst.addTypes({scalarTy});
      cst.addAttribute("value", alphaDense);
      Value alphaC = ab.create(cst)->getResult(0);
      Value alphaBc = buildBroadcast(ab, op.getLoc(), alphaC,
                                     resTy.getIndices(),
                                     resTy.getElementType());
      Value scaledLora = buildElemwise(ab, op.getLoc(), xab, alphaBc, "mul");
      Value y = buildElemwise(ab, op.getLoc(), main, scaledLora, "add");
      op.getResult(0).replaceAllUsesWith(y);
      op.erase();
    }
    // `xat.fused_geglu(x, w_g, w_v, w_d)` -> (gelu(x@w_g) * (x@w_v)) @ w_d.
    // Five existing ops: contract(x, w_g), gelu, contract(x, w_v),
    // elementwise mul, contract(gate, w_d).
    for (Operation &op : llvm::make_early_inc_range(body)) {
      if (op.getName().getStringRef() != "xat.fused_geglu")
        continue;
      if (op.getNumOperands() != 4 || op.getNumResults() != 1) {
        op.emitError("P2 importer: xat.fused_geglu expects 4 operands "
                     "(x, w_g, w_v, w_d) and 1 result");
        return signalPassFailure();
      }
      Value x = op.getOperand(0), wg = op.getOperand(1);
      Value wv = op.getOperand(2), wd = op.getOperand(3);
      OpBuilder ab(&op);
      Value g = buildContract(ab, op.getLoc(), x, wg);
      // gelu via the existing xern.gelu op (lowers to @gelu in the composer).
      OperationState gst(op.getLoc(), "xern.gelu");
      gst.addOperands({g});
      gst.addTypes({g.getType()});
      Value gAct = ab.create(gst)->getResult(0);
      Value v = buildContract(ab, op.getLoc(), x, wv);
      Value gate = buildElemwise(ab, op.getLoc(), gAct, v, "mul");
      Value y = buildContract(ab, op.getLoc(), gate, wd);
      op.getResult(0).replaceAllUsesWith(y);
      op.erase();
    }
    // `xat.fused_norm_residual_matmul(x, residual, gamma, beta, weight)
    // {norm_kind, epsilon}` -> add + norm + contract. norm_kind == "rmsnorm"
    // uses rms_reduce (beta dropped, an RMSNorm has no shift); "layernorm"
    // uses layernorm_reduce. Any other kind is a typed error.
    for (Operation &op : llvm::make_early_inc_range(body)) {
      if (op.getName().getStringRef() != "xat.fused_norm_residual_matmul")
        continue;
      if (op.getNumOperands() != 5 || op.getNumResults() != 1) {
        op.emitError("P2 importer: xat.fused_norm_residual_matmul expects 5 "
                     "operands (x, residual, gamma, beta, weight) and 1 "
                     "result");
        return signalPassFailure();
      }
      auto nk = dyn_cast_or_null<StringAttr>(opAttr(&op, "norm_kind"));
      if (!nk || (nk.getValue() != "rmsnorm" && nk.getValue() != "layernorm")) {
        op.emitError("P2 importer: xat.fused_norm_residual_matmul needs "
                     "norm_kind = \"rmsnorm\" or \"layernorm\"");
        return signalPassFailure();
      }
      auto eps = dyn_cast_or_null<FloatAttr>(opAttr(&op, "epsilon"));
      Value x = op.getOperand(0), residual = op.getOperand(1);
      Value gamma = op.getOperand(2), beta = op.getOperand(3);
      Value weight = op.getOperand(4);
      OpBuilder ab(&op);
      Value pre = buildElemwise(ab, op.getLoc(), x, residual, "add");
      Value norm;
      if (nk.getValue() == "rmsnorm") {
        // xat.rms_reduce(input, weight) {epsilon} -> @rmsnorm
        OperationState rst(op.getLoc(), "xat.rms_reduce");
        rst.addOperands({pre, gamma});
        rst.addTypes({pre.getType()});
        if (eps)
          rst.addAttribute("epsilon", eps);
        norm = ab.create(rst)->getResult(0);
      } else {
        // xat.layernorm_reduce(input, gamma, beta) {epsilon} -> @layernorm
        OperationState lst(op.getLoc(), "xat.layernorm_reduce");
        lst.addOperands({pre, gamma, beta});
        lst.addTypes({pre.getType()});
        if (eps)
          lst.addAttribute("epsilon", eps);
        norm = ab.create(lst)->getResult(0);
      }
      Value y = buildContract(ab, op.getLoc(), norm, weight);
      op.getResult(0).replaceAllUsesWith(y);
      op.erase();
    }
    // `xat.matmul_with_index_lookup_add(lhs, rhs, table, indices)` ->
    // y = (lhs @ rhs) + table[indices]. Three existing ops: a contract, the
    // embedding-pattern gather, and an elementwise add.
    for (Operation &op : llvm::make_early_inc_range(body)) {
      if (op.getName().getStringRef() != "xat.matmul_with_index_lookup_add")
        continue;
      if (op.getNumOperands() != 4 || op.getNumResults() != 1) {
        op.emitError("P2 importer: xat.matmul_with_index_lookup_add expects "
                     "4 operands (lhs, rhs, lookup_table, indices) and 1 "
                     "result");
        return signalPassFailure();
      }
      Value lhs = op.getOperand(0), rhs = op.getOperand(1);
      Value table = op.getOperand(2), indices = op.getOperand(3);
      auto resTy = cast<xern::TensorType>(op.getResult(0).getType());
      OpBuilder ab(&op);
      Value main = buildContract(ab, op.getLoc(), lhs, rhs);
      // Build a `xern.gather` with the embedding-lookup attrs the importer's
      // gather validation expects.
      auto tableTy = cast<xern::TensorType>(table.getType());
      int64_t D = tableTy.getIndices().back().getSize();
      OperationState gst(op.getLoc(), "xern.gather");
      gst.addOperands({table, indices});
      gst.addTypes({resTy});
      auto i64 = IntegerType::get(ctx, 64);
      gst.addAttribute(
          "offset_dims",
          ArrayAttr::get(ctx, {IntegerAttr::get(i64, resTy.getIndices().size() - 1)}));
      gst.addAttribute(
          "collapsed_slice_dims",
          ArrayAttr::get(ctx, {IntegerAttr::get(i64, 0)}));
      gst.addAttribute(
          "start_index_map",
          ArrayAttr::get(ctx, {IntegerAttr::get(i64, 0)}));
      gst.addAttribute("index_vector_dim", IntegerAttr::get(i64, 1));
      gst.addAttribute(
          "slice_sizes",
          ArrayAttr::get(ctx, {IntegerAttr::get(i64, 1),
                               IntegerAttr::get(i64, D)}));
      Value emb = ab.create(gst)->getResult(0);
      Value y = buildElemwise(ab, op.getLoc(), main, emb, "add");
      op.getResult(0).replaceAllUsesWith(y);
      op.erase();
    }
    // `xat.groupnorm_reduce(x, gamma, beta) {num_groups, epsilon}` —
    // channels-last GroupNorm. Reshape `[..., C]` into `[M*G, C/G]` (a
    // free relabel — same flat buffer in row-major), normalise per group
    // via mean/var/rsqrt over the trailing dim (using the rank-reducing
    // @reduce kernel + trailing broadcast), reshape back, then apply
    // `gamma`/`beta` per-channel via the suffix broadcast.
    unsigned gnCounter = 0;
    for (Operation &op : llvm::make_early_inc_range(body)) {
      if (op.getName().getStringRef() != "xat.groupnorm_reduce")
        continue;
      if (op.getNumOperands() != 3 || op.getNumResults() != 1) {
        op.emitError("P2 importer: xat.groupnorm_reduce expects 3 operands "
                     "(input, gamma, beta) and 1 result");
        return signalPassFailure();
      }
      auto ngA = dyn_cast_or_null<IntegerAttr>(opAttr(&op, "num_groups"));
      auto epsA = dyn_cast_or_null<FloatAttr>(opAttr(&op, "epsilon"));
      auto xTy = cast<xern::TensorType>(op.getOperand(0).getType());
      ArrayRef<xern::IndexAttr> xIdx = xTy.getIndices();
      if (!ngA || xIdx.empty()) {
        op.emitError("P2 importer: xat.groupnorm_reduce needs `num_groups` "
                     "and a non-scalar input");
        return signalPassFailure();
      }
      int64_t G = ngA.getInt();
      int64_t C = xIdx.back().getSize();
      int64_t M = 1;
      for (size_t d = 0; d + 1 < xIdx.size(); ++d)
        M *= xIdx[d].getSize();
      if (G <= 0 || C % G != 0) {
        op.emitError("P2 importer: xat.groupnorm_reduce — num_groups must "
                     "divide the trailing channel dimension");
        return signalPassFailure();
      }
      Value x = op.getOperand(0), gamma = op.getOperand(1);
      Value beta = op.getOperand(2);
      Type elt = xTy.getElementType();
      unsigned tag = gnCounter++;
      auto mkIdx = [&](StringRef base, int64_t size) {
        return xern::IndexAttr::get(
            ctx, StringAttr::get(ctx, base.str() + "_" + std::to_string(tag)),
            size);
      };
      xern::IndexAttr mgIdx = mkIdx("__gn_mg", M * G);
      xern::IndexAttr cgIdx = mkIdx("__gn_cg", C / G);
      SmallVector<xern::IndexAttr> mgcg = {mgIdx, cgIdx};
      auto mgcgTy = buildTensor(mgcg, elt);
      OpBuilder ab(&op);
      // 1. reshape input [..., C] -> [M*G, C/G] (free buffer relabel).
      auto buildReshape = [&](Value from, xern::TensorType toTy) {
        OperationState st(op.getLoc(), "xern.reshape");
        st.addOperands({from});
        st.addTypes({toTy});
        return ab.create(st)->getResult(0);
      };
      Value xr = buildReshape(x, mgcgTy);
      // 2. mu = mean(xr, over cg)  -> [M*G]
      auto buildReduce = [&](Value from, StringRef kind, int kindEnum,
                             xern::IndexAttr droppedIdx,
                             ArrayRef<xern::IndexAttr> resIdx) {
        OperationState st(op.getLoc(), "xern.reduce");
        st.addOperands({from});
        st.addTypes({buildTensor(resIdx, elt)});
        st.addAttribute(
            "kind", IntegerAttr::get(IntegerType::get(ctx, 32), kindEnum));
        st.addAttribute(
            "over_indices",
            ArrayAttr::get(ctx, {droppedIdx.getName()}));
        (void)kind;
        return ab.create(st)->getResult(0);
      };
      Value mu = buildReduce(xr, "mean", /*Mean=*/1, cgIdx, {mgIdx});
      // 3. broadcast mu to [M*G, C/G] (trailing axis added — prefix mode).
      Value muBc = buildBroadcast(ab, op.getLoc(), mu, mgcg, elt);
      // 4. centered = xr - muBc
      Value centered = buildElemwise(ab, op.getLoc(), xr, muBc, "sub");
      // 5. sq = centered * centered
      Value sq = buildElemwise(ab, op.getLoc(), centered, centered, "mul");
      // 6. var = mean(sq, over cg) -> [M*G]
      Value var = buildReduce(sq, "mean", 1, cgIdx, {mgIdx});
      // 7. var + eps, then rsqrt.
      float epsVal = epsA ? static_cast<float>(epsA.getValueAsDouble())
                          : 1e-5f;
      auto scalarTy = buildTensor({}, elt);
      auto denseTy = RankedTensorType::get({}, elt);
      Attribute epsDense =
          DenseElementsAttr::get(denseTy, ArrayRef<float>({epsVal}));
      OperationState cst(op.getLoc(), "xern.constant");
      cst.addTypes({scalarTy});
      cst.addAttribute("value", epsDense);
      Value epsC = ab.create(cst)->getResult(0);
      Value epsBc = buildBroadcast(ab, op.getLoc(), epsC, {mgIdx}, elt);
      Value varE = buildElemwise(ab, op.getLoc(), var, epsBc, "add");
      // rsqrt via xern.unary {op_kind = "rsqrt"}.
      OperationState ru(op.getLoc(), "xern.unary");
      ru.addOperands({varE});
      ru.addTypes({varE.getType()});
      ru.addAttribute("op_kind", StringAttr::get(ctx, "rsqrt"));
      Value rsig = ab.create(ru)->getResult(0);
      // 8. broadcast rsig to [M*G, C/G], multiply with centered.
      Value rsigBc = buildBroadcast(ab, op.getLoc(), rsig, mgcg, elt);
      Value normedR = buildElemwise(ab, op.getLoc(), centered, rsigBc, "mul");
      // 9. reshape back to the original shape, then apply gamma and beta.
      Value normed = buildReshape(normedR, xTy);
      Value gammaBc = buildBroadcast(ab, op.getLoc(), gamma, xIdx, elt);
      Value scaled = buildElemwise(ab, op.getLoc(), normed, gammaBc, "mul");
      Value betaBc = buildBroadcast(ab, op.getLoc(), beta, xIdx, elt);
      Value y = buildElemwise(ab, op.getLoc(), scaled, betaBc, "add");
      op.getResult(0).replaceAllUsesWith(y);
      op.erase();
    }
    for (Operation &op : llvm::make_early_inc_range(body)) {
      if (op.getName().getStringRef() != "xat.sv_contract")
        continue;
      Operation *sv = &op;
      Operation *softmax = sv->getNumOperands() >= 1
                               ? sv->getOperand(0).getDefiningOp()
                               : nullptr;
      Operation *qk = (softmax && softmax->getNumOperands() >= 1)
                          ? softmax->getOperand(0).getDefiningOp()
                          : nullptr;
      if (!softmax ||
          softmax->getName().getStringRef() != "xat.softmax_reduce" || !qk ||
          qk->getName().getStringRef() != "xat.qk_contract" ||
          sv->getNumOperands() != 2 || qk->getNumOperands() != 2) {
        sv->emitError("P2 importer: xat.sv_contract must complete a "
                      "qk_contract -> softmax_reduce -> sv_contract attention "
                      "chain");
        return signalPassFailure();
      }
      OperationState st(sv->getLoc(), "xat.attention");
      st.addOperands({qk->getOperand(0), qk->getOperand(1), sv->getOperand(1)});
      st.addTypes(sv->getResult(0).getType());
      if (auto sc = dyn_cast_or_null<FloatAttr>(opAttr(qk, "scale")))
        st.addAttribute("scale", sc);
      OpBuilder ab(sv);
      Operation *attn = ab.create(st);
      sv->getResult(0).replaceAllUsesWith(attn->getResult(0));
      sv->erase();
      if (softmax->use_empty())
        softmax->erase();
      if (qk->use_empty())
        qk->erase();
    }
    // The *fused* attention ops — `xat.fused_attention` and
    // `xat.fused_attention_masked` — collapse to `xat.attention` directly:
    // Q/K/V are operands 0..2 (a masked op's mask/bias operands 3..4 are
    // redundant for a `causal` pattern, the only one supported), and only
    // result #0 (the attention output) is used by a forward kernel — the
    // `lse`/`max` stats feed only the backward pass.
    for (Operation &op : llvm::make_early_inc_range(body)) {
      StringRef nm = op.getName().getStringRef();
      bool masked = nm == "xat.fused_attention_masked";
      if (nm != "xat.fused_attention" && !masked)
        continue;
      if (op.getNumOperands() < 3 || op.getNumResults() < 1) {
        op.emitError("P2 importer: ")
            << nm << " expects >= 3 operands and >= 1 result";
        return signalPassFailure();
      }
      for (unsigned r = 1; r < op.getNumResults(); ++r)
        if (!op.getResult(r).use_empty()) {
          op.emitError("P2 importer: ")
              << nm << " stats outputs (lse/max) must be unused — only the "
                       "attention output is supported";
          return signalPassFailure();
        }
      bool causal = false;
      if (masked) {
        auto mp = dyn_cast_or_null<StringAttr>(opAttr(&op, "mask_pattern"));
        if (!mp || mp.getValue() != "causal") {
          op.emitError("P2 importer: xat.fused_attention_masked supports "
                       "only mask_pattern = \"causal\"");
          return signalPassFailure();
        }
        causal = true;
      }
      OperationState st(op.getLoc(), "xat.attention");
      st.addOperands(
          {op.getOperand(0), op.getOperand(1), op.getOperand(2)});
      st.addTypes(op.getResult(0).getType());
      if (auto sc = dyn_cast_or_null<FloatAttr>(opAttr(&op, "scale")))
        st.addAttribute("scale", sc);
      if (causal)
        st.addAttribute("causal", UnitAttr::get(ctx));
      OpBuilder ab(&op);
      Operation *attn = ab.create(st);
      op.getResult(0).replaceAllUsesWith(attn->getResult(0));
      op.erase();
    }

    // Monomorphisation. A CSL kernel is fixed-size, so every tensor index
    // needs a concrete size. A dump produced from a program with a concrete
    // entry already carries them; a shape-polymorphic dump (XERN named
    // indices left dynamic, size -1) is bound here from `--index-sizes`.
    // Indices resolve by *name* — a name carries one size across the whole
    // program — so dump-concrete sizes and flag values must agree.
    DenseMap<StringRef, int64_t> indexBinding;
    auto bindIndex = [&](StringRef name, int64_t size, Operation *site,
                         StringRef src) -> LogicalResult {
      auto it = indexBinding.find(name);
      if (it != indexBinding.end() && it->second != size) {
        (site ? site->emitError() : module.emitError())
            << "P2 importer: tensor index '" << name
            << "' has conflicting sizes " << it->second << " and " << size
            << " (" << src << ")";
        return failure();
      }
      indexBinding[name] = size;
      return success();
    };
    // 1. the --index-sizes flag: a comma-separated list of Name=Size.
    {
      SmallVector<StringRef> entries;
      StringRef(indexSizes).split(entries, ',', /*MaxSplit=*/-1,
                                  /*KeepEmpty=*/false);
      for (StringRef e : entries) {
        auto [name, sizeStr] = e.split('=');
        int64_t size = 0;
        if (name.trim().empty() || sizeStr.trim().getAsInteger(10, size) ||
            size <= 0) {
          module.emitError("P2 importer: bad --index-sizes entry '")
              << e << "' (expected Name=PositiveInteger)";
          return signalPassFailure();
        }
        if (failed(bindIndex(name.trim(), size, nullptr, "--index-sizes")))
          return signalPassFailure();
      }
    }
    // Visit every tensor type in the compute kernel (block args + op results
    // covers every value).
    auto eachTensorType = [&](llvm::function_ref<void(xern::TensorType,
                                                      Operation *)>
                                  fn) {
      for (BlockArgument a : body.getArguments())
        if (auto t = dyn_cast<xern::TensorType>(a.getType()))
          fn(t, kernelOp);
      for (Operation &op : body)
        for (Type rt : op.getResultTypes())
          if (auto t = dyn_cast<xern::TensorType>(rt))
            fn(t, &op);
    };
    // 2. concrete index sizes already present in the dump.
    {
      LogicalResult ok = success();
      eachTensorType([&](xern::TensorType t, Operation *site) {
        for (xern::IndexAttr idx : t.getIndices())
          if (idx.getSize() >= 0 && succeeded(ok))
            ok = bindIndex(idx.getName().getValue(), idx.getSize(), site,
                           "the dump");
      });
      if (failed(ok))
        return signalPassFailure();
    }
    // 3. every dynamic index must now resolve to a bound size.
    {
      llvm::SetVector<StringRef> unbound;
      eachTensorType([&](xern::TensorType t, Operation *) {
        for (xern::IndexAttr idx : t.getIndices())
          if (idx.getSize() < 0 &&
              !indexBinding.count(idx.getName().getValue()))
            unbound.insert(idx.getName().getValue());
      });
      if (!unbound.empty()) {
        auto d = kernelOp->emitError(
            "P2 importer: the dump is shape-polymorphic — no concrete size "
            "for tensor ");
        d << (unbound.size() > 1 ? "indices " : "index ");
        llvm::interleaveComma(unbound, d,
                              [&](StringRef n) { d << '\'' << n << '\''; });
        d << "; pass --index-sizes=";
        llvm::interleaveComma(unbound, d,
                              [&](StringRef n) { d << n << "=<n>"; });
        return signalPassFailure();
      }
    }
    // The concrete shape of a Xern tensor: a named index's own size, or its
    // bound size where the dump left it dynamic.
    auto resolvedShape = [&](xern::TensorType t) {
      SmallVector<int64_t> shape;
      for (xern::IndexAttr idx : t.getIndices())
        shape.push_back(idx.getSize() >= 0
                            ? idx.getSize()
                            : indexBinding.lookup(idx.getName().getValue()));
      return shape;
    };

    // Materialise compile-time-deterministic tensors as `xern.constant`s.
    // `xern.iota` and `xern.rng` produce data that depends only on attrs
    // (plus, for rng, scalar `xern.constant` bounds); the importer evaluates
    // them at compile time and emits a `xern.constant` with the same shape.
    // The rest of the pipeline then handles it like any host-supplied input.
    // Both rewrites run *after* monomorphisation so polymorphic sizes are
    // already bound by `--index-sizes`.
    //
    // The xern type may carry any element type (commonly i32 for iota /
    // labels); the kernels operate on f32, so the materialised constant
    // is f32 — small integer values are exact in f32.
    auto rebuildAsF32 = [&](xern::TensorType orig, ArrayRef<int64_t> shape) {
      SmallVector<xern::IndexAttr> idxs;
      for (size_t d = 0; d < shape.size(); ++d)
        idxs.push_back(xern::IndexAttr::get(
            ctx, orig.getIndices()[d].getName(), shape[d]));
      return xern::TensorType::get(ctx, idxs, Float32Type::get(ctx));
    };
    auto allConcrete = [](ArrayRef<int64_t> s) {
      for (int64_t v : s)
        if (v <= 0)
          return false;
      return !s.empty() || true; // a rank-0 result is also concrete
    };
    unsigned rngSeedCounter = 0;
    for (Operation &op : llvm::make_early_inc_range(body)) {
      StringRef nm = op.getName().getStringRef();
      bool isIota = nm == "xern.iota";
      bool isRng = nm == "xern.rng";
      if (!isIota && !isRng)
        continue;
      auto rt = dyn_cast<xern::TensorType>(op.getResult(0).getType());
      if (!rt) {
        op.emitError("P2 importer: ") << nm << " must produce !xern.tensor";
        return signalPassFailure();
      }
      SmallVector<int64_t> shape = resolvedShape(rt);
      if (!allConcrete(shape)) {
        op.emitError("P2 importer: ")
            << nm << " result is shape-polymorphic — every index must bind "
                     "to a concrete size (pass --index-sizes=…)";
        return signalPassFailure();
      }
      int64_t total = 1;
      for (int64_t d : shape)
        total *= d;
      SmallVector<float> vals(total);
      if (isIota) {
        auto dimA =
            dyn_cast_or_null<IntegerAttr>(opAttr(&op, "iota_dimension"));
        int64_t rank = shape.size();
        if (!dimA || dimA.getInt() < 0 || dimA.getInt() >= rank) {
          op.emitError("P2 importer: xern.iota needs an iota_dimension in "
                       "[0, rank)");
          return signalPassFailure();
        }
        int64_t dim = dimA.getInt(), inner = 1;
        for (int64_t d = dim + 1; d < rank; ++d)
          inner *= shape[d];
        for (int64_t i = 0; i < total; ++i)
          vals[i] = static_cast<float>((i / inner) % shape[dim]);
      } else {
        // `xern.rng(a, b) {distribution}` — operands 0 and 1 must be scalar
        // `xern.constant`s (uniform: min/max; normal: mean/std). The seed
        // is a per-op counter so two rngs in one program differ.
        if (op.getNumOperands() != 2) {
          op.emitError("P2 importer: xern.rng expects 2 scalar bounds");
          return signalPassFailure();
        }
        auto distA = dyn_cast_or_null<StringAttr>(opAttr(&op, "distribution"));
        // Read a scalar bound from a `xern.constant` — the value may be a
        // float (most rng) or an integer (e.g. id-range rng for sparse
        // batches). Both convert to f32 since the materialised buffer is
        // f32 (the gather kernel reads ids as f32).
        auto readScalar = [&](Value v, float &out) {
          Operation *d = v.getDefiningOp();
          if (!d || d->getName().getStringRef() != "xern.constant")
            return false;
          auto va = dyn_cast_or_null<DenseElementsAttr>(opAttr(d, "value"));
          if (!va || !va.isSplat())
            return false;
          Type et = va.getElementType();
          if (et.isIntOrIndex()) {
            out = static_cast<float>(va.getSplatValue<APInt>().getSExtValue());
            return true;
          }
          if (isa<FloatType>(et)) {
            APFloat fp = va.getSplatValue<APFloat>();
            bool lost = false;
            fp.convert(APFloat::IEEEsingle(), APFloat::rmNearestTiesToEven,
                       &lost);
            out = fp.convertToFloat();
            return true;
          }
          return false;
        };
        float a = 0.0f, c = 1.0f;
        if (!distA || !readScalar(op.getOperand(0), a) ||
            !readScalar(op.getOperand(1), c)) {
          op.emitError("P2 importer: xern.rng needs a `distribution` attr "
                       "and two scalar `xern.constant` bounds");
          return signalPassFailure();
        }
        std::mt19937 rng(/*seed=*/42 + rngSeedCounter++);
        if (distA.getValue() == "uniform") {
          std::uniform_real_distribution<float> u(a, c);
          for (int64_t i = 0; i < total; ++i)
            vals[i] = u(rng);
        } else if (distA.getValue() == "normal") {
          std::normal_distribution<float> n(a, c);
          for (int64_t i = 0; i < total; ++i)
            vals[i] = n(rng);
        } else {
          op.emitError("P2 importer: xern.rng — unsupported distribution '")
              << distA.getValue() << "' (uniform / normal)";
          return signalPassFailure();
        }
      }
      auto newTy = rebuildAsF32(rt, shape);
      auto denseTy =
          RankedTensorType::get(shape, Float32Type::get(ctx));
      auto value = DenseElementsAttr::get(denseTy, ArrayRef<float>(vals));
      OperationState st(op.getLoc(), "xern.constant");
      st.addTypes({newTy});
      st.addAttribute("value", value);
      OpBuilder ab(&op);
      Value c = ab.create(st)->getResult(0);
      op.getResult(0).replaceAllUsesWith(c);
      op.erase();
    }

    // Multi-axis trailing reduce -> reshape + single-axis reduce. The
    // @reduce kernel handles only a single trailing axis; XERN's groupnorm
    // decomposition (and others) reduces over several. Flatten them with a
    // free `xern.reshape` first — the row-major flat buffer is unchanged.
    unsigned reduceSynthCounter = 0;
    for (Operation &op : llvm::make_early_inc_range(body)) {
      if (op.getName().getStringRef() != "xern.reduce")
        continue;
      auto oi = dyn_cast_or_null<ArrayAttr>(opAttr(&op, "over_indices"));
      if (!oi || oi.size() <= 1)
        continue;
      auto t0 = cast<xern::TensorType>(op.getOperand(0).getType());
      ArrayRef<xern::IndexAttr> idx = t0.getIndices();
      unsigned k = oi.size();
      if (idx.size() < k)
        continue; // let the main validation error
      bool trailing = true;
      for (unsigned d = 0; d < k; ++d)
        if (cast<StringAttr>(oi[d]).getValue() !=
            idx[idx.size() - k + d].getName().getValue())
          trailing = false;
      if (!trailing)
        continue; // not strictly trailing — leave for the main validation
      int64_t synthSize = 1;
      bool concrete = true;
      for (unsigned d = idx.size() - k; d < idx.size(); ++d) {
        int64_t s = idx[d].getSize() >= 0
                        ? idx[d].getSize()
                        : indexBinding.lookup(idx[d].getName().getValue());
        if (s <= 0) {
          concrete = false;
          break;
        }
        synthSize *= s;
      }
      if (!concrete)
        continue; // polymorphic — let the main validation error
      SmallVector<xern::IndexAttr> rsIdx(idx.begin(),
                                         idx.begin() + (idx.size() - k));
      auto synthName = StringAttr::get(
          ctx, "__rd_flat_" + std::to_string(reduceSynthCounter++));
      rsIdx.push_back(xern::IndexAttr::get(ctx, synthName, synthSize));
      auto rsTy =
          xern::TensorType::get(ctx, rsIdx, t0.getElementType());
      OpBuilder ab(&op);
      OperationState rst(op.getLoc(), "xern.reshape");
      rst.addOperands({op.getOperand(0)});
      rst.addTypes({rsTy});
      Value reshaped = ab.create(rst)->getResult(0);
      OperationState redSt(op.getLoc(), "xern.reduce");
      redSt.addOperands({reshaped});
      redSt.addTypes({op.getResult(0).getType()});
      if (auto kAttr = opAttr(&op, "kind"))
        redSt.addAttribute("kind", kAttr);
      redSt.addAttribute("over_indices",
                         ArrayAttr::get(ctx, {synthName}));
      Value newRed = ab.create(redSt)->getResult(0);
      op.getResult(0).replaceAllUsesWith(newRed);
      op.erase();
    }

    // Interior-axis `xern.broadcast` (input is a contiguous middle slice of
    // the output's index list — e.g. gamma `[C]` broadcast to `[B, C, S]`
    // for groupnorm). Split into two existing-mode broadcasts: first add
    // the trailing axes (trailing mode), then the leading axes (leading
    // mode). Both intermediate types reuse the original output's index
    // names, so no synthetic indices leak.
    for (Operation &op : llvm::make_early_inc_range(body)) {
      if (op.getName().getStringRef() != "xern.broadcast")
        continue;
      auto t0 = cast<xern::TensorType>(op.getOperand(0).getType());
      auto tr = cast<xern::TensorType>(op.getResult(0).getType());
      ArrayRef<xern::IndexAttr> in = t0.getIndices(), out = tr.getIndices();
      if (in.empty() || in.size() >= out.size())
        continue;
      // Find input's first index in output.
      int firstInOut = -1;
      for (size_t d = 0; d < out.size(); ++d)
        if (out[d].getName() == in[0].getName()) {
          firstInOut = static_cast<int>(d);
          break;
        }
      if (firstInOut < 0)
        continue;
      bool contig = firstInOut + (int)in.size() <= (int)out.size();
      for (size_t d = 0; contig && d < in.size(); ++d)
        if (out[firstInOut + d].getName() != in[d].getName())
          contig = false;
      if (!contig)
        continue;
      int L = firstInOut;
      int T = (int)out.size() - L - (int)in.size();
      if (L == 0 || T == 0)
        continue; // existing single-mode path handles these cleanly
      // Step 1: input -> intermediate (input + T trailing output axes).
      SmallVector<xern::IndexAttr> midIdx(in.begin(), in.end());
      for (int d = 0; d < T; ++d)
        midIdx.push_back(out[L + (int)in.size() + d]);
      auto midTy =
          xern::TensorType::get(ctx, midIdx, t0.getElementType());
      OpBuilder ab(&op);
      OperationState bc1(op.getLoc(), "xern.broadcast");
      bc1.addOperands({op.getOperand(0)});
      bc1.addTypes({midTy});
      // added_indices on bc1 is the trailing-T axes.
      SmallVector<Attribute> add1;
      for (int d = 0; d < T; ++d)
        add1.push_back(out[L + (int)in.size() + d].getName());
      bc1.addAttribute("added_indices", ArrayAttr::get(ctx, add1));
      Value mid = ab.create(bc1)->getResult(0);
      // Step 2: intermediate -> output (leading L axes added).
      OperationState bc2(op.getLoc(), "xern.broadcast");
      bc2.addOperands({mid});
      bc2.addTypes({tr});
      SmallVector<Attribute> add2;
      for (int d = 0; d < L; ++d)
        add2.push_back(out[d].getName());
      bc2.addAttribute("added_indices", ArrayAttr::get(ctx, add2));
      Value y = ab.create(bc2)->getResult(0);
      op.getResult(0).replaceAllUsesWith(y);
      op.erase();
    }

    // `xern.custom_call` — only the Sparsecore embedding-lookup pattern is
    // recognised. `sc_embedding_lookup(table, sparse_batch)` looks up each
    // id, then combines (mean / sum / max) across the per-sample id slot:
    //   gathered    = table[ids]              [B, MaxIds, D]
    //   transposed  = gathered.transpose      [B, D, MaxIds]
    //   y           = reduce_<combiner>       [B, D]
    // The combiner is the leading token of `backend_config`. Other call
    // targets are typed errors. Runs after monomorphisation so
    // `indexBinding` is available for the slice_sizes' `D` extraction.
    for (Operation &op : llvm::make_early_inc_range(body)) {
      if (op.getName().getStringRef() != "xern.custom_call")
        continue;
      auto target =
          dyn_cast_or_null<StringAttr>(opAttr(&op, "call_target_name"));
      if (!target || target.getValue() != "sc_embedding_lookup") {
        op.emitError("P2 importer: unsupported xern.custom_call '")
            << (target ? target.getValue() : "?")
            << "' — only sc_embedding_lookup is implemented";
        return signalPassFailure();
      }
      if (op.getNumOperands() != 2 || op.getNumResults() != 1) {
        op.emitError("P2 importer: sc_embedding_lookup expects 2 operands "
                     "(table, sparse_batch) and 1 result");
        return signalPassFailure();
      }
      auto bcA = dyn_cast_or_null<StringAttr>(opAttr(&op, "backend_config"));
      StringRef combiner = bcA ? bcA.getValue().split('|').first : "mean";
      int32_t redKind = 1; // default to Mean
      if (combiner == "sum")
        redKind = 0;
      else if (combiner == "mean")
        redKind = 1;
      else if (combiner == "max")
        redKind = 2;
      else {
        op.emitError("P2 importer: sc_embedding_lookup combiner '")
            << combiner << "' is unsupported (sum / mean / max)";
        return signalPassFailure();
      }
      Value table = op.getOperand(0);
      Value ids = op.getOperand(1);
      auto tableTy = cast<xern::TensorType>(table.getType());
      auto idsTy = cast<xern::TensorType>(ids.getType());
      auto resTy = cast<xern::TensorType>(op.getResult(0).getType());
      if (tableTy.getIndices().size() != 2 || idsTy.getIndices().size() != 2 ||
          resTy.getIndices().size() != 2) {
        op.emitError("P2 importer: sc_embedding_lookup needs rank-2 table, "
                     "rank-2 sparse_batch, rank-2 result");
        return signalPassFailure();
      }
      Type f32 = Float32Type::get(ctx);
      OpBuilder ab(&op);
      // 1. gather: table [V, D], ids [B, MaxIds] -> [B, MaxIds, D].
      SmallVector<xern::IndexAttr> gIdx = {idsTy.getIndices()[0],
                                           idsTy.getIndices()[1],
                                           tableTy.getIndices()[1]};
      auto gTy = xern::TensorType::get(ctx, gIdx, f32);
      int64_t D = tableTy.getIndices()[1].getSize() >= 0
                      ? tableTy.getIndices()[1].getSize()
                      : indexBinding.lookup(
                            tableTy.getIndices()[1].getName().getValue());
      OperationState gst(op.getLoc(), "xern.gather");
      gst.addOperands({table, ids});
      gst.addTypes({gTy});
      auto i64 = IntegerType::get(ctx, 64);
      gst.addAttribute(
          "offset_dims",
          ArrayAttr::get(ctx, {IntegerAttr::get(i64, 2)}));
      gst.addAttribute(
          "collapsed_slice_dims",
          ArrayAttr::get(ctx, {IntegerAttr::get(i64, 0)}));
      gst.addAttribute(
          "start_index_map",
          ArrayAttr::get(ctx, {IntegerAttr::get(i64, 0)}));
      gst.addAttribute("index_vector_dim", IntegerAttr::get(i64, 1));
      gst.addAttribute(
          "slice_sizes",
          ArrayAttr::get(ctx, {IntegerAttr::get(i64, 1),
                               IntegerAttr::get(i64, D)}));
      Value gathered = ab.create(gst)->getResult(0);
      // 2. transpose [B, MaxIds, D] -> [B, D, MaxIds] (perm = [0, 2, 1]).
      SmallVector<xern::IndexAttr> tIdx = {gIdx[0], gIdx[2], gIdx[1]};
      auto tTy = xern::TensorType::get(ctx, tIdx, f32);
      OperationState trSt(op.getLoc(), "xern.transpose");
      trSt.addOperands({gathered});
      trSt.addTypes({tTy});
      trSt.addAttribute(
          "permutation",
          ArrayAttr::get(ctx, {IntegerAttr::get(i64, 0),
                               IntegerAttr::get(i64, 2),
                               IntegerAttr::get(i64, 1)}));
      Value transposed = ab.create(trSt)->getResult(0);
      // 3. reduce_<combiner> over the trailing (MaxIds) index -> [B, D].
      SmallVector<xern::IndexAttr> redIdx = {gIdx[0], gIdx[2]};
      auto redTy = xern::TensorType::get(ctx, redIdx, f32);
      OperationState redSt(op.getLoc(), "xern.reduce");
      redSt.addOperands({transposed});
      redSt.addTypes({redTy});
      redSt.addAttribute("kind",
                         IntegerAttr::get(IntegerType::get(ctx, 32), redKind));
      redSt.addAttribute("over_indices",
                         ArrayAttr::get(ctx, {tIdx.back().getName()}));
      Value reduced = ab.create(redSt)->getResult(0);
      op.getResult(0).replaceAllUsesWith(reduced);
      op.erase();
    }

    // The op graph, in program order, plus the xern.return.
    //
    // A `xern.collective` is folded out here. FSDP collectives (all-gather of
    // a sharded weight, gradient all-reduce) are cross-system orchestration
    // ops — a SwarmX-level concern, the same classification SDY ingestion
    // applies to data-parallel sharding (DESIGN.md §10). CerebrasHLO compiles
    // one wafer, where the tensor is whole, so a shape-preserving collective
    // is identity: its result is aliased to its operand and the op vanishes.
    SmallVector<Operation *> ops;
    SmallVector<Operation *> constants; // xern.constant ops, in program order
    DenseMap<Value, Value> aliased; // a folded op's result -> its source value
    Operation *retOp = nullptr;
    for (Operation &op : body) {
      StringRef nm = op.getName().getStringRef();
      if (nm == "xern.return") {
        retOp = &op;
        continue;
      }
      if (nm == "xern.constant") {
        // A compile-time-known tensor. CerebrasHLO has no device-resident
        // constant — on the WSE, weights stream from the host (DESIGN.md
        // §10). So a constant becomes a host-ingested input: a `fabric.dist`
        // named k0, k1, ...; the host supplies its data like any input.
        if (op.getNumOperands() != 0 || op.getNumResults() != 1 ||
            !isa<xern::TensorType>(op.getResult(0).getType())) {
          op.emitError("P2 importer: xern.constant must have 0 operands and "
                       "one !xern.tensor result");
          return signalPassFailure();
        }
        constants.push_back(&op);
        continue;
      }
      if (nm == "xern.collective") {
        if (op.getNumOperands() != 1 || op.getNumResults() != 1 ||
            op.getOperand(0).getType() != op.getResult(0).getType()) {
          op.emitError("P2 importer: only a shape-preserving xern.collective "
                       "(e.g. an FSDP all-gather) is supported — it folds to "
                       "identity on a single wafer");
          return signalPassFailure();
        }
        aliased[op.getResult(0)] = op.getOperand(0);
        continue;
      }
      // `builtin.unrealized_conversion_cast` between CerebrasHLO-side xern
      // tensor types (the import dialect parses `xern.tensor`,
      // `xern.embedding_table` and `xern.sparse_batch` as the same internal
      // `TensorType`) is a no-op marker that the rest of the pipeline
      // shouldn't see. Fold to identity if the operand and result are both
      // `xern.tensor` with the same resolved shape — element types may
      // differ (the rng/iota fold normalises to f32; the device is f32
      // only, so a bf16/i32 cast is also identity at the buffer level).
      if (nm == "builtin.unrealized_conversion_cast") {
        if (op.getNumOperands() == 1 && op.getNumResults() == 1) {
          auto inTy = dyn_cast<xern::TensorType>(op.getOperand(0).getType());
          auto outTy = dyn_cast<xern::TensorType>(op.getResult(0).getType());
          if (inTy && outTy &&
              resolvedShape(inTy) == resolvedShape(outTy)) {
            aliased[op.getResult(0)] = op.getOperand(0);
            continue;
          }
        }
      }
      ops.push_back(&op);
    }
    // Chase the alias chain: a value, past any folded collectives, to its
    // real producer (a block argument or a surviving op result).
    auto resolve = [&](Value v) {
      while (Value next = aliased.lookup(v))
        v = next;
      return v;
    };
    if (ops.empty()) {
      kernelOp->emitError("P2 importer: xern.kernel has no operations");
      return signalPassFailure();
    }
    if (!retOp || retOp->getNumOperands() < 1) {
      kernelOp->emitError("P2 importer: xern.kernel must xern.return a value");
      return signalPassFailure();
    }
    Value returnedVal = resolve(retOp->getOperand(0));

    // Validate every op: a known kernel, the right arity, all-tensor operands.
    // A `xern.slice` records its collapsed [r0,rs,c0,cs] strided window, and
    // a `xern.concatenate` its collapsed axis (0 = stack rows, 1 = per-row),
    // for the rect builder to carry onto the kernel.
    DenseMap<Operation *, SmallVector<int64_t, 4>> sliceWindow;
    DenseMap<Operation *, int64_t> concatAxis;
    // A `xern.transpose` records its permutation and original input shape.
    DenseMap<Operation *, SmallVector<int64_t, 6>> transposePerm;
    DenseMap<Operation *, SmallVector<int64_t, 6>> transposeInShape;
    // A `xern.broadcast` records its tiling mode (0 = leading, 1 = trailing).
    DenseMap<Operation *, int64_t> broadcastMode;
    // A `xern.pad` records its 2-D collapsed pads + scalar pad value.
    DenseMap<Operation *, SmallVector<int64_t, 4>> padParams;
    DenseMap<Operation *, FloatAttr> padValue;
    // A `xern.reverse` records its original shape and per-axis flip flags.
    DenseMap<Operation *, SmallVector<int64_t, 6>> reverseShape;
    DenseMap<Operation *, SmallVector<int8_t, 6>> reverseFlip;
    // A `xern.one_hot` records its class count.
    DenseMap<Operation *, int64_t> oneHotClasses;
    for (Operation *o : ops) {
      StringRef callee = calleeFor(o);
      if (callee.empty()) {
        StringRef xn = o->getName().getStringRef();
        if (xn == "xern.unary") {
          auto kind = dyn_cast_or_null<StringAttr>(opAttr(o, "op_kind"));
          o->emitError("P2 importer: unsupported xern.unary op_kind '")
              << (kind ? kind.getValue() : "?") << "' (only gelu has a kernel)";
        } else if (xn == "xern.elementwise") {
          auto kind = dyn_cast_or_null<StringAttr>(opAttr(o, "op_kind"));
          o->emitError("P2 importer: unsupported xern.elementwise op_kind '")
              << (kind ? kind.getValue() : "?")
              << "' (only add/sub/mul/div have a kernel)";
        } else if (xn == "xern.reduce") {
          o->emitError("P2 importer: unsupported xern.reduce — only "
                       "sum/mean/max/min (rank-reducing) and softmax "
                       "(shape-preserving) reductions have a kernel");
        } else {
          o->emitError("P2 importer: unsupported Xern op '")
              << xn << "' (expected contract/rmsnorm/add/gelu/unary/"
                       "elementwise/reduce/reshape/transpose/broadcast/"
                       "slice/concatenate/gather/scatter/attention)";
        }
        return signalPassFailure();
      }
      // `xern.concatenate` is variadic; the graph composer routes at most 3
      // inputs into a rectangle, so 2 or 3 operands are accepted. `xern.pad`
      // is 2-operand at the xern level (input + padding_value), but the
      // padding_value is baked into a kernel attribute so the kernel arity
      // is 1.
      if (callee == "concat") {
        if (o->getNumOperands() < 2 || o->getNumOperands() > 3 ||
            o->getNumResults() != 1) {
          o->emitError("P2 importer: concatenate expects 2 or 3 inputs and "
                       "1 result");
          return signalPassFailure();
        }
      } else if (callee == "pad") {
        if (o->getNumOperands() != 2 || o->getNumResults() != 1) {
          o->emitError("P2 importer: pad expects 2 operands (input, "
                       "padding_value) and 1 result");
          return signalPassFailure();
        }
      } else {
        unsigned arity = arityFor(callee);
        if (o->getNumOperands() != arity || o->getNumResults() != 1) {
          o->emitError("P2 importer: ")
              << callee << " expects " << arity << " operands and 1 result";
          return signalPassFailure();
        }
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

      // A `xern.contract` lowers to @gemm, a 2-D matmul. Operand 0 may carry
      // batched leading dimensions (they collapse into the gemm M); operand 1
      // is the 2-D weight [K, N]. The contraction must be over operand 0's
      // trailing index against operand 1's leading index — one shared index.
      if (o->getName().getStringRef() == "xern.contract") {
        auto t0 = cast<xern::TensorType>(o->getOperand(0).getType());
        auto t1 = cast<xern::TensorType>(o->getOperand(1).getType());
        auto ci = dyn_cast_or_null<ArrayAttr>(opAttr(o, "contracted_indices"));
        bool ok = ci && ci.size() == 1 && t0.getIndices().size() >= 2 &&
                  t1.getIndices().size() == 2;
        if (ok) {
          StringRef cn = cast<StringAttr>(ci[0]).getValue();
          ok = cn == t0.getIndices().back().getName().getValue() &&
               cn == t1.getIndices().front().getName().getValue();
        }
        if (!ok) {
          o->emitError("P2 importer: unsupported xern.contract — @gemm needs "
                       "a matmul contracting operand 0's trailing index "
                       "against a 2-D operand 1's leading index (operand 0 "
                       "may carry batched leading dimensions)");
          return signalPassFailure();
        }
      }
      // Attention operands are 2-D `[Seq,HeadDim]`, 3-D `[BatchHeads,Seq,
      // HeadDim]` (a contiguous batch, stage 1b) or 4-D `[Batch,Seq,Heads,
      // HeadDim]` (heads at dim 2 — non-contiguous; the host transposes to
      // `[Batch,Heads,Seq,HeadDim]` so (Batch x Heads) becomes a contiguous
      // batch). Rank above 4 is unsupported.
      if (callee == "attention")
        for (Value v : o->getOperands())
          if (resolvedShape(cast<xern::TensorType>(v.getType())).size() > 4) {
            o->emitError("P2 importer: attention operand rank > 4 is not "
                         "supported");
            return signalPassFailure();
          }

      // A `xern.reduce` lowers to @softmax — a row-wise softmax. It must be
      // shape-preserving (the result keeps every index) and reduce over the
      // operand's trailing index, the one a row-major 2-D view normalises.
      if (callee == "softmax") {
        auto t0 = cast<xern::TensorType>(o->getOperand(0).getType());
        auto tr = cast<xern::TensorType>(o->getResult(0).getType());
        auto oi = dyn_cast_or_null<ArrayAttr>(opAttr(o, "over_indices"));
        bool ok = oi && oi.size() == 1 && !t0.getIndices().empty() &&
                  t0 == tr;
        if (ok)
          ok = cast<StringAttr>(oi[0]).getValue() ==
               t0.getIndices().back().getName().getValue();
        if (!ok) {
          o->emitError("P2 importer: unsupported xern.reduce — @softmax needs "
                       "a shape-preserving softmax over the tensor's trailing "
                       "index");
          return signalPassFailure();
        }
      }

      // The shape ops lower to single-PE buffer transforms. Each is validated
      // against the row-major flat-buffer view a CSL kernel operates on:
      auto elemCount = [&](Value v) {
        int64_t n = 1;
        for (int64_t d : resolvedShape(cast<xern::TensorType>(v.getType())))
          n *= d;
        return n;
      };
      // A rank-reducing `xern.reduce` (sum/mean/max/min) — @reduce produces
      // one scalar per row, reducing the operand's trailing index. The result
      // is that index dropped; every leading index is kept, in order.
      if (callee == "reduce") {
        auto t0 = cast<xern::TensorType>(o->getOperand(0).getType());
        auto tr = cast<xern::TensorType>(o->getResult(0).getType());
        ArrayRef<xern::IndexAttr> in = t0.getIndices(), out = tr.getIndices();
        auto oi = dyn_cast_or_null<ArrayAttr>(opAttr(o, "over_indices"));
        bool ok = in.size() >= 2 && out.size() == in.size() - 1 && oi &&
                  oi.size() == 1 &&
                  cast<StringAttr>(oi[0]).getValue() ==
                      in.back().getName().getValue();
        for (size_t d = 0; ok && d < out.size(); ++d)
          ok = out[d].getName() == in[d].getName();
        if (!ok) {
          o->emitError("P2 importer: unsupported xern.reduce — @reduce drops "
                       "the operand's trailing index, keeping every leading "
                       "index");
          return signalPassFailure();
        }
      }
      // @reshape — a free relabel: the flat buffer is unchanged, so the only
      // requirement is that the element count is preserved.
      if (callee == "reshape" &&
          elemCount(o->getOperand(0)) != elemCount(o->getResult(0))) {
        o->emitError("P2 importer: unsupported xern.reshape — input and "
                     "result must have the same element count");
        return signalPassFailure();
      }
      // @transpose — an N-D permutation (rank 2..6). The kernel walks the
      // result's coordinates and re-strides into the input, so any valid
      // permutation is supported; the per-op permutation and original input
      // shape are recorded for the rect builder.
      if (callee == "transpose") {
        auto t0 = cast<xern::TensorType>(o->getOperand(0).getType());
        SmallVector<int64_t> si = resolvedShape(t0),
                             so = resolvedShape(
                                 cast<xern::TensorType>(
                                     o->getResult(0).getType()));
        auto perm = dyn_cast_or_null<ArrayAttr>(opAttr(o, "permutation"));
        unsigned rank = si.size();
        bool ok = rank >= 2 && rank <= 6 && so.size() == rank && perm &&
                  perm.size() == rank;
        SmallVector<int64_t> p(ok ? rank : 0);
        if (ok) {
          SmallVector<bool> seen(rank, false);
          for (unsigned d = 0; d < rank && ok; ++d) {
            int64_t pv = cast<IntegerAttr>(perm[d]).getInt();
            if (pv < 0 || pv >= (int64_t)rank || seen[pv] || so[d] != si[pv])
              ok = false;
            else {
              seen[pv] = true;
              p[d] = pv;
            }
          }
        }
        if (!ok) {
          o->emitError("P2 importer: unsupported xern.transpose — @transpose "
                       "needs a valid permutation of a rank-2..6 tensor with "
                       "result dimension d == input dimension permutation[d]");
          return signalPassFailure();
        }
        transposePerm[o] = p;
        transposeInShape[o].assign(si.begin(), si.end());
      }
      // @broadcast — the input's indices are a contiguous run of the
      // result's, either the trailing suffix (new *leading* axes — the flat
      // buffer tiles, result[i] = input[i % inCount], mode 0) or the leading
      // prefix (new *trailing* axes — each element repeats, result[i] =
      // input[i / repeat], mode 1, the shape a reduce result broadcasts back
      // through). A rank-0 (scalar) input is the degenerate case — the empty
      // index list trivially matches both suffix and prefix; mode 0's modulo
      // by 1 produces the broadcast scalar. An interior run is unsupported.
      if (callee == "broadcast") {
        auto t0 = cast<xern::TensorType>(o->getOperand(0).getType());
        auto tr = cast<xern::TensorType>(o->getResult(0).getType());
        ArrayRef<xern::IndexAttr> in = t0.getIndices(), out = tr.getIndices();
        bool divides =
            in.size() <= out.size() &&
            elemCount(o->getResult(0)) % elemCount(o->getOperand(0)) == 0;
        bool suffix = divides, prefix = divides;
        for (size_t i = 0; i < in.size(); ++i) {
          if (in[in.size() - 1 - i].getName() !=
              out[out.size() - 1 - i].getName())
            suffix = false;
          if (in[i].getName() != out[i].getName())
            prefix = false;
        }
        if (!suffix && !prefix) {
          o->emitError("P2 importer: unsupported xern.broadcast — the input's "
                       "indices must be the result's leading prefix (new "
                       "trailing axes) or trailing suffix (new leading axes)");
          return signalPassFailure();
        }
        // a suffix match adds leading axes (mode 0); a prefix-only match
        // adds trailing axes (mode 1).
        broadcastMode[o] = suffix ? 0 : 1;
      }
      // @rope — rotate-half RoPE. The input and the cos/sin tables share a
      // shape, and the rotated head dimension (the trailing index) is even.
      if (callee == "rope") {
        SmallVector<int64_t> si =
            resolvedShape(cast<xern::TensorType>(o->getOperand(0).getType()));
        bool ok = !si.empty() && si.back() % 2 == 0;
        for (unsigned k = 1; k < 3 && ok; ++k)
          ok = resolvedShape(
                   cast<xern::TensorType>(o->getOperand(k).getType())) == si;
        if (ok)
          ok = resolvedShape(
                   cast<xern::TensorType>(o->getResult(0).getType())) == si;
        if (!ok) {
          o->emitError("P2 importer: unsupported xat.rope_apply — input, cos, "
                       "sin and the result must share a shape whose trailing "
                       "(head) dimension is even");
          return signalPassFailure();
        }
      }

      // @slice — a strided window on the 2-D collapsed [R,C] view. The
      // per-dimension start/limit/stride attrs must reduce to a window on
      // that view: either the input is rank-2 (an arbitrary row+column
      // window), or every leading dimension is taken whole (the window is
      // then purely on the trailing/column axis — e.g. a fused-QKV split).
      if (callee == "slice") {
        auto t0 = cast<xern::TensorType>(o->getOperand(0).getType());
        SmallVector<int64_t> si = resolvedShape(t0),
                             so = resolvedShape(
                                 cast<xern::TensorType>(
                                     o->getResult(0).getType()));
        auto starts = dyn_cast_or_null<ArrayAttr>(opAttr(o, "start_indices"));
        auto limits = dyn_cast_or_null<ArrayAttr>(opAttr(o, "limit_indices"));
        auto strides = dyn_cast_or_null<ArrayAttr>(opAttr(o, "strides"));
        unsigned rank = si.size();
        bool ok = rank >= 2 && so.size() == rank && starts &&
                  limits && strides && starts.size() == rank &&
                  limits.size() == rank && strides.size() == rank;
        SmallVector<int64_t> st(rank), li(rank), sd(rank);
        if (ok)
          for (unsigned d = 0; d < rank; ++d) {
            st[d] = cast<IntegerAttr>(starts[d]).getInt();
            li[d] = cast<IntegerAttr>(limits[d]).getInt();
            sd[d] = cast<IntegerAttr>(strides[d]).getInt();
            // the window must stay in bounds, advance, and yield so[d].
            if (sd[d] < 1 || st[d] < 0 || li[d] > si[d] || st[d] >= li[d] ||
                so[d] != (li[d] - st[d] + sd[d] - 1) / sd[d])
              ok = false;
          }
        // leading dims: rank-2 takes dim 0 directly; rank>2 needs them whole.
        if (ok && rank > 2)
          for (unsigned d = 0; d + 1 < rank; ++d)
            if (st[d] != 0 || li[d] != si[d] || sd[d] != 1)
              ok = false;
        if (!ok) {
          o->emitError("P2 importer: unsupported xern.slice — @slice needs a "
                       "rank-2 window, or a rank-N slice taking every "
                       "leading dimension whole (a trailing-axis window)");
          return signalPassFailure();
        }
        int64_t C = si.back();
        int64_t r0 = rank == 2 ? st[0] : 0, rs = rank == 2 ? sd[0] : 1;
        sliceWindow[o] = {r0, rs, st[rank - 1], sd[rank - 1]};
        sliceWindow[o].push_back(C); // operand-0 column count
      }

      // @concat — concatenation along the collapsed [R,C] view's row axis
      // (a flat buffer stack) or its column axis (a per-row interleave).
      if (callee == "concat") {
        auto dimA = dyn_cast_or_null<IntegerAttr>(opAttr(o, "dimension"));
        auto tr = cast<xern::TensorType>(o->getResult(0).getType());
        SmallVector<int64_t> sr = resolvedShape(tr);
        int64_t rank = sr.size();
        // the collapsed axis: dim 0 -> row stack, last dim -> column join.
        int64_t dim = dimA ? dimA.getInt() : -1;
        int64_t axis = (dim == 0) ? 0 : (dim == rank - 1) ? 1 : -1;
        bool ok = rank >= 2 && axis >= 0;
        int64_t sum = 0;
        for (Value v : o->getOperands()) {
          SmallVector<int64_t> sv =
              resolvedShape(cast<xern::TensorType>(v.getType()));
          if (!ok || sv.size() != (size_t)rank) {
            ok = false;
            break;
          }
          for (int64_t d = 0; d < rank; ++d)
            if (d != dim && sv[d] != sr[d])
              ok = false;
          sum += sv[dim];
        }
        if (ok && sum != sr[dim])
          ok = false;
        if (!ok) {
          o->emitError("P2 importer: unsupported xern.concatenate — @concat "
                       "joins along the first or the last dimension, with "
                       "every other dimension matching across the inputs");
          return signalPassFailure();
        }
        concatAxis[o] = axis;
      }

      // @gather — the embedding-lookup pattern: a rank-2 table [V,D] indexed
      // row-wise by an integer id vector, result[t,:] = table[ids[t],:].
      // That is `slice_sizes = [1, D]`, `collapsed_slice_dims = [0]`; the
      // general StableHLO gather is not supported.
      if (callee == "gather") {
        SmallVector<int64_t> tab =
            resolvedShape(cast<xern::TensorType>(o->getOperand(0).getType()));
        SmallVector<int64_t> res =
            resolvedShape(cast<xern::TensorType>(o->getResult(0).getType()));
        int64_t ids = elemCount(o->getOperand(1));
        auto ss = dyn_cast_or_null<ArrayAttr>(opAttr(o, "slice_sizes"));
        auto cs = dyn_cast_or_null<ArrayAttr>(opAttr(o, "collapsed_slice_dims"));
        bool ok = tab.size() == 2 && !res.empty() && res.back() == tab[1] &&
                  ss && ss.size() == 2 &&
                  cast<IntegerAttr>(ss[0]).getInt() == 1 &&
                  cast<IntegerAttr>(ss[1]).getInt() == tab[1] && cs &&
                  cs.size() == 1 && cast<IntegerAttr>(cs[0]).getInt() == 0;
        // the result's leading dimensions collapse to one id per output row.
        int64_t resRows = 1;
        for (size_t d = 0; ok && d + 1 < res.size(); ++d)
          resRows *= res[d];
        if (ok && resRows != ids)
          ok = false;
        if (!ok) {
          o->emitError("P2 importer: unsupported xern.gather — @gather "
                       "supports only the embedding-lookup pattern (a "
                       "rank-2 table [V,D] indexed by a row-wise id vector, "
                       "slice_sizes [1,D], collapsed_slice_dims [0])");
          return signalPassFailure();
        }
      }

      // @scatter — the row-scatter pattern (the mirror of the gather): a
      // rank-2 base [V,D] with whole rows overwritten at indexed positions,
      // result[v,:] = operand[v,:] except result[ids[t],:] = updates[t,:].
      // That is `inserted_window_dims = [0]`, `scatter_dims_to_operand_dims
      // = [0]`; an accumulating or windowed scatter is not supported.
      if (callee == "scatter") {
        SmallVector<int64_t> base =
            resolvedShape(cast<xern::TensorType>(o->getOperand(0).getType()));
        SmallVector<int64_t> upd =
            resolvedShape(cast<xern::TensorType>(o->getOperand(2).getType()));
        SmallVector<int64_t> res =
            resolvedShape(cast<xern::TensorType>(o->getResult(0).getType()));
        int64_t ids = elemCount(o->getOperand(1));
        auto iw = dyn_cast_or_null<ArrayAttr>(opAttr(o, "inserted_window_dims"));
        auto sd = dyn_cast_or_null<ArrayAttr>(
            opAttr(o, "scatter_dims_to_operand_dims"));
        bool ok = base.size() == 2 && res == base && !upd.empty() &&
                  upd.back() == base[1] && iw && iw.size() == 1 &&
                  cast<IntegerAttr>(iw[0]).getInt() == 0 && sd &&
                  sd.size() == 1 && cast<IntegerAttr>(sd[0]).getInt() == 0;
        // the updates' leading dimensions collapse to one id per update row.
        int64_t updRows = 1;
        for (size_t d = 0; ok && d + 1 < upd.size(); ++d)
          updRows *= upd[d];
        if (ok && updRows != ids)
          ok = false;
        if (!ok) {
          o->emitError("P2 importer: unsupported xern.scatter — @scatter "
                       "supports only the row-scatter pattern (a rank-2 base "
                       "[V,D] with whole rows overwritten at indexed "
                       "positions, inserted_window_dims [0], "
                       "scatter_dims_to_operand_dims [0])");
          return signalPassFailure();
        }
      }

      // @select / @clamp — ternary elementwise. All three operands and the
      // result share an identical shape (no broadcasting in the kernel; an
      // earlier `xern.broadcast` is the way to widen a scalar).
      if (callee == "select" || callee == "clamp") {
        SmallVector<int64_t> sr = resolvedShape(
            cast<xern::TensorType>(o->getResult(0).getType()));
        bool ok = true;
        for (Value v : o->getOperands())
          if (resolvedShape(cast<xern::TensorType>(v.getType())) != sr)
            ok = false;
        if (!ok) {
          o->emitError("P2 importer: unsupported ")
              << (callee == "select" ? "xern.select" : "xern.clamp")
              << " — all operands and the result must share a shape";
          return signalPassFailure();
        }
      }
      // @pad — a constant-value pad on a 2-D collapsed view. interior_padding
      // must be zero (no dilation); padding_value must be a `xern.constant`
      // scalar (its value is baked into the kernel). The lo/hi pads collapse
      // to the [R,C] view as (rowsLo,rowsHi,colsLo,colsHi).
      if (callee == "pad") {
        auto t0 = cast<xern::TensorType>(o->getOperand(0).getType());
        SmallVector<int64_t> si = resolvedShape(t0), so = resolvedShape(
            cast<xern::TensorType>(o->getResult(0).getType()));
        auto lo = dyn_cast_or_null<ArrayAttr>(opAttr(o, "edge_padding_low"));
        auto hi = dyn_cast_or_null<ArrayAttr>(opAttr(o, "edge_padding_high"));
        auto inter =
            dyn_cast_or_null<ArrayAttr>(opAttr(o, "interior_padding"));
        unsigned rank = si.size();
        bool ok = rank >= 1 && so.size() == rank && lo && hi && inter &&
                  lo.size() == rank && hi.size() == rank &&
                  inter.size() == rank;
        for (unsigned d = 0; d < rank && ok; ++d) {
          int64_t li = cast<IntegerAttr>(lo[d]).getInt();
          int64_t hg = cast<IntegerAttr>(hi[d]).getInt();
          if (cast<IntegerAttr>(inter[d]).getInt() != 0 || li < 0 ||
              hg < 0 || so[d] != si[d] + li + hg)
            ok = false;
        }
        // Operand 1 must be a `xern.constant` rank-0 scalar — the pad value.
        Operation *pv = o->getOperand(1).getDefiningOp();
        FloatAttr valAttr;
        if (ok) {
          if (!pv || pv->getName().getStringRef() != "xern.constant")
            ok = false;
          else if (auto v = dyn_cast_or_null<DenseElementsAttr>(
                       opAttr(pv, "value")))
            valAttr =
                v.getSplatValue<FloatAttr>(); // a scalar dense splat
          if (!valAttr)
            ok = false;
        }
        if (!ok) {
          o->emitError("P2 importer: unsupported xern.pad — needs equal-rank "
                       "low/high pads with zero interior padding, and a "
                       "scalar `xern.constant` padding_value");
          return signalPassFailure();
        }
        // Collapse the per-dim pads to the [R,C] view: row pads are the
        // outermost dim's pads scaled by the inner-leading product; column
        // pads are the trailing dim's pads.
        int64_t rowLo = cast<IntegerAttr>(lo[0]).getInt();
        int64_t rowHi = cast<IntegerAttr>(hi[0]).getInt();
        int64_t inner = 1;
        for (unsigned d = 1; d + 1 < rank; ++d)
          inner *= so[d];
        rowLo *= inner;
        rowHi *= inner;
        int64_t colLo = cast<IntegerAttr>(lo[rank - 1]).getInt();
        int64_t colHi = cast<IntegerAttr>(hi[rank - 1]).getInt();
        // Every interior dim must be unpadded on both sides — otherwise the
        // 2-D collapse loses the per-axis position info.
        for (unsigned d = 1; d + 1 < rank && ok; ++d)
          if (cast<IntegerAttr>(lo[d]).getInt() != 0 ||
              cast<IntegerAttr>(hi[d]).getInt() != 0)
            ok = false;
        if (!ok) {
          o->emitError("P2 importer: unsupported xern.pad — only the leading "
                       "and trailing dimensions may be padded (interior "
                       "dimensions must have zero pad on both sides)");
          return signalPassFailure();
        }
        padParams[o] = {rowLo, rowHi, colLo, colHi};
        padValue[o] = valAttr;
      }
      // @reverse — flip along given dimensions. Validated against the rank
      // and recorded; the kernel walks the result with index reflection.
      if (callee == "reverse") {
        auto t0 = cast<xern::TensorType>(o->getOperand(0).getType());
        SmallVector<int64_t> si = resolvedShape(t0);
        auto dims = dyn_cast_or_null<ArrayAttr>(opAttr(o, "dimensions"));
        unsigned rank = si.size();
        bool ok = rank >= 1 && rank <= 6 && dims;
        SmallVector<int8_t> flip(rank, 0);
        for (unsigned i = 0; ok && i < dims.size(); ++i) {
          int64_t d = cast<IntegerAttr>(dims[i]).getInt();
          if (d < 0 || d >= (int64_t)rank)
            ok = false;
          else
            flip[d] = 1;
        }
        if (ok && resolvedShape(cast<xern::TensorType>(
                      o->getResult(0).getType())) != si)
          ok = false;
        if (!ok) {
          o->emitError("P2 importer: unsupported xern.reverse — needs valid "
                       "dimension indices on a rank-1..6 tensor with a "
                       "shape-preserving result");
          return signalPassFailure();
        }
        reverseShape[o].assign(si.begin(), si.end());
        reverseFlip[o].assign(flip.begin(), flip.end());
      }
      // @one_hot — labels[...] -> result[..., num_classes]. The new axis
      // must be the trailing dim (axis == rank(labels)), and the result's
      // leading dims must match the labels' shape.
      if (callee == "one_hot") {
        auto t0 = cast<xern::TensorType>(o->getOperand(0).getType());
        SmallVector<int64_t> sl = resolvedShape(t0), sr = resolvedShape(
            cast<xern::TensorType>(o->getResult(0).getType()));
        auto nc = dyn_cast_or_null<IntegerAttr>(opAttr(o, "num_classes"));
        auto ax = dyn_cast_or_null<IntegerAttr>(opAttr(o, "axis"));
        bool ok = nc && ax && ax.getInt() == (int64_t)sl.size() &&
                  sr.size() == sl.size() + 1 && sr.back() == nc.getInt();
        for (size_t d = 0; ok && d < sl.size(); ++d)
          ok = sr[d] == sl[d];
        if (!ok) {
          o->emitError("P2 importer: unsupported xern.one_hot — axis must be "
                       "the trailing dim and the result's leading dims must "
                       "match the labels' shape");
          return signalPassFailure();
        }
        oneHotClasses[o] = nc.getInt();
      }
      // @qks — Q [T_q, D], K [T_k, D] -> result [T_q, T_k] = softmax(QK^T·s).
      if (callee == "qks") {
        SmallVector<int64_t> sq = resolvedShape(
            cast<xern::TensorType>(o->getOperand(0).getType()));
        SmallVector<int64_t> sk = resolvedShape(
            cast<xern::TensorType>(o->getOperand(1).getType()));
        SmallVector<int64_t> sr = resolvedShape(
            cast<xern::TensorType>(o->getResult(0).getType()));
        bool ok = sq.size() == 2 && sk.size() == 2 && sr.size() == 2 &&
                  sq[1] == sk[1] && sr[0] == sq[0] && sr[1] == sk[0];
        if (!ok) {
          o->emitError("P2 importer: unsupported xat.fused_qks — needs 2-D "
                       "Q [T_q,D] and K [T_k,D] with result [T_q,T_k]");
          return signalPassFailure();
        }
      }
    }

    // The Fabric dtensor for a Xern tensor. A CSL kernel is 2-D, so a tensor
    // with batched leading dimensions collapses to [prod(leading), last]: a
    // contract or elementwise op on an N-D tensor is the same op on that 2-D
    // view — row-major element order is unchanged, so it is a free reshape.
    auto dtensor = [&](xern::TensorType t) {
      // An unsharded dtensor (empty layout) — sharding is assigned later
      // by the layout-aware passes (DESIGN.md §17). A rank-0 scalar maps
      // to a 1-element 1-D buffer so the dtensor printer / parser round-
      // trips cleanly (the default assembly does not handle an empty shape
      // list).
      SmallVector<int64_t> shape = resolvedShape(t);
      if (shape.empty())
        shape = {1};
      else if (shape.size() > 2) {
        int64_t rows = 1;
        for (size_t i = 0; i + 1 < shape.size(); ++i)
          rows *= shape[i];
        shape = {rows, shape.back()};
      }
      return DTensorType::get(ctx, t.getElementType(), shape, /*layout=*/{});
    };

    // The 2-D block-sharded dtensor for a spatial GEMM (DESIGN.md §17.5
    // slice 2): same collapsed shape, `shard [P,P]` layout — every dimension
    // split P ways across the PxP SUMMA tile. Returns the unsharded dtensor
    // if P<=1 or the collapsed tensor is not 2-D (the caller has already
    // gated on f32 2-D for the spatial path).
    auto dtensorBlock = [&](xern::TensorType t, int64_t P) {
      DTensorType d = dtensor(t);
      if (P <= 1 || d.getShape().size() != 2)
        return d;
      SmallVector<int64_t> layout = {P, P};
      return DTensorType::get(ctx, d.getElementType(), d.getShape(), layout);
    };

    // The effective row-replication factor T (DESIGN.md §17.2 — the layout is
    // re-decided here, from the problem dimensions). Only a composed multi-op
    // graph row-replicates; a standalone op uses the spatial / single-PE
    // path. `--row-tiles` overrides; otherwise T is auto-selected — the
    // largest factor (<=8) of the leading dimension leaving each band a
    // worthwhile slab (>=16 rows). A graph with an op that couples or
    // re-arranges rows (attention, or any shape op) cannot be row-replicated
    // — an explicit `--row-tiles` is an error; the auto path leaves it
    // single-band.
    int64_t rowT = 0;
    if (ops.size() > 1) {
      Operation *blockerOp = nullptr;
      for (Operation *o : ops)
        if (!rowReplicableKernel(calleeFor(o)))
          blockerOp = o;
      if (rowTiles > 1) {
        if (blockerOp) {
          blockerOp->emitError("P2 importer: --row-tiles cannot row-replicate "
                               "a graph containing this op — it couples or "
                               "re-arranges rows");
          return signalPassFailure();
        }
        rowT = rowTiles;
      } else if (rowTiles == 1) {
        // Explicit single-band override — disables auto-row-tile. Pair
        // with `--gemm-grid=1` for a true single-PE-per-op baseline.
      } else if (!blockerOp) {
        int64_t M = dtensor(cast<xern::TensorType>(
                                ops[0]->getResult(0).getType()))
                        .getShape()[0];
        rowT = autoRowTiles(M);
      }
    }

    // The row-sharded dtensor for a Xern tensor — the same collapsed shape
    // with a `shard [T,1,...]` layout, so the §17 composer row-replicates
    // the graph across T PE bands (DESIGN.md §17.5).
    auto dtensorRow = [&](xern::TensorType t) {
      DTensorType d = dtensor(t);
      SmallVector<int64_t> layout(d.getShape().size(), 1);
      if (!layout.empty())
        layout[0] = rowT;
      return DTensorType::get(ctx, d.getElementType(), d.getShape(), layout);
    };

    // Every activation's leading dimension must divide T (auto-T satisfies
    // this by construction; an explicit `--row-tiles` may not).
    bool rowTile = rowT > 1;
    if (rowTile) {
      auto divides = [&](xern::TensorType t) {
        return dtensor(t).getShape()[0] % rowT == 0;
      };
      for (Operation *o : ops) {
        StringRef callee = calleeFor(o);
        if (!divides(cast<xern::TensorType>(o->getResult(0).getType()))) {
          o->emitError("P2 importer: row-tile factor ")
              << rowT << " does not divide this op's row count";
          return signalPassFailure();
        }
        for (auto [i, v] : llvm::enumerate(o->getOperands()))
          if (rowActivationOperand(callee, i) &&
              !divides(cast<xern::TensorType>(resolve(v).getType()))) {
            o->emitError("P2 importer: row-tile factor ")
                << rowT << " does not divide an activation's row count";
            return signalPassFailure();
          }
      }
    }
    // Graph inputs / constants that are row activations — sharded onto the
    // bands; weights (a value never used as an activation operand) replicate.
    DenseSet<Value> shardedInput;
    if (rowTile)
      for (Operation *o : ops) {
        StringRef callee = calleeFor(o);
        for (auto [i, v] : llvm::enumerate(o->getOperands()))
          if (rowActivationOperand(callee, i))
            shardedInput.insert(resolve(v));
      }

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

    // Spatial GEMM (DESIGN.md §6, §17.5 slice 2). A `xern.contract` large
    // enough is emitted on a PxP PE rectangle running the SUMMA template
    // rather than a scalar single-PE kernel. P is auto-selected from M, K, N
    // (the layout is re-decided here, §17.2); `--gemm-grid=P` overrides it.
    // M, K and N must divide P (f32 2-D). One decision per op — both a
    // *standalone* matmul (the whole compute kernel is one contract) and a
    // matmul inside a composed multi-op graph go this way. When any op is
    // spatial inside a multi-op graph, the result/operands carry a
    // `shard [P,P]` layout and program-level `fabric.relayout` ops bracket
    // the rect to widen/narrow between the unsharded composer flow and the
    // block-sharded SUMMA tile.
    SmallVector<int64_t> spatialP(numOps, 0);
    for (int i = 0; i < numOps; ++i) {
      Operation *g = ops[i];
      if (calleeFor(g) != "gemm")
        continue;
      DTensorType lhs =
          dtensor(cast<xern::TensorType>(g->getOperand(0).getType()));
      DTensorType res =
          dtensor(cast<xern::TensorType>(g->getResult(0).getType()));
      // bf16 is accepted as a host-boundary dtype (DESIGN.md §5.4) —
      // the device widens it to f32 losslessly, so a spatial bf16 gemm
      // shares the f32 spatial-gemm dispatch path.
      bool ok_2d = lhs.getShape().size() == 2 && res.getShape().size() == 2 &&
                   (lhs.getElementType().isF32() ||
                    lhs.getElementType().isBF16());
      if (!ok_2d) {
        if (gemmGrid > 1) {
          g->emitError("P2 importer: --gemm-grid: a spatial GEMM is f32 or "
                       "bf16 2-D only");
          return signalPassFailure();
        }
        continue;
      }
      int64_t M = res.getShape()[0], K = lhs.getShape()[1],
              N = res.getShape()[1];
      if (gemmGrid > 1) { // explicit override (applies to every gemm)
        if (M % gemmGrid || K % gemmGrid || N % gemmGrid) {
          g->emitError("P2 importer: --gemm-grid=")
              << gemmGrid << " does not divide M=" << M << " K=" << K
              << " N=" << N;
          return signalPassFailure();
        }
        spatialP[i] = gemmGrid;
      } else if (gemmGrid == 1) {
        // Explicit single-PE override — disables auto-spatial. Useful for
        // a head-to-head baseline against the spatial path on the same
        // graph (the "what does slice 2 buy" benchmark).
      } else if (rowTiles <= 1) { // auto — defer to an explicit --row-tiles
        int64_t P = autoGemmGrid(M, K, N);
        if (P > 1)
          spatialP[i] = P;
      }
    }
    // A spatial gemm anywhere in the graph disables row-replication: the
    // spatial PxP block and the `shard [T,1]` row strip are different
    // layouts and bracketing both is a later increment (slice 3). An
    // explicit --row-tiles already suppressed auto-spatial above; an
    // explicit --gemm-grid however overrides --row-tiles silently — a
    // typed conflict error is clearer.
    int64_t maxSpatial = 0;
    for (int64_t p : spatialP)
      maxSpatial = std::max(maxSpatial, p);
    if (maxSpatial > 0 && rowTiles > 1) {
      kernelOp->emitError("P2 importer: --gemm-grid and --row-tiles are "
                          "mutually exclusive (a spatial gemm uses a [P,P] "
                          "block layout; row-tiles uses a [T,1] strip)");
      return signalPassFailure();
    }
    if (maxSpatial > 0)
      rowT = 0;
    rowTile = rowT > 1;
    if (!rowTile)
      shardedInput.clear();

    int64_t fabW = numOps + 12, fabH = 3;
    if (maxSpatial > 0) {
      // Placement tiles rects left-to-right; each PxP gemm rect occupies
      // P cols. Worst case (every op a spatial gemm) is numOps * P + 7
      // — the slice-3 chained emitter collapses everything into one PxP
      // block anyway, but the placement-pass verifier still needs the
      // program's fabric_dims to fit the auto-tiled layout.
      fabW = std::max<int64_t>(fabW, maxSpatial + 7);
      fabW = std::max<int64_t>(fabW, numOps * maxSpatial + 7);
      fabH = std::max<int64_t>(fabH, maxSpatial + 2);
    }
    auto program =
        b.create<ProgramOp>(loc, b.getDenseI64ArrayAttr({fabW, fabH}));
    b.setInsertionPointToStart(&program.getBody().emplaceBlock());

    // Name each graph input (kernel block argument): g0, g1, ...
    DenseMap<Value, std::string> argName;
    int gi = 0;
    for (BlockArgument a : body.getArguments())
      argName[a] = "g" + std::to_string(gi++);

    // Name each xern.constant k0, k1, ... — it lowers the same way as a graph
    // input (a host-ingest dist). The constant values are recorded on the
    // program as `xern.host_constants` so the host boundary stays auditable:
    // the runtime is responsible for supplying that data under the k-name.
    SmallVector<NamedAttribute> hostConstants;
    for (auto [ki, c] : llvm::enumerate(constants)) {
      std::string name = "k" + std::to_string(ki);
      argName[c->getResult(0)] = name;
      if (Attribute v = opAttr(c, "value"))
        hostConstants.emplace_back(StringAttr::get(ctx, name), v);
    }
    if (!hostConstants.empty())
      program->setAttr("xern.host_constants",
                       DictionaryAttr::get(ctx, hostConstants));

    // Lower each Xern op to a rectangle; thread results across rectangles.
    DenseMap<Value, Value> rectResult; // xern op result -> fabric rect result
    for (auto [opi, o] : llvm::enumerate(ops)) {
      StringRef callee = calleeFor(o);
      xern::TensorType resTy =
          cast<xern::TensorType>(o->getResult(0).getType());
      // A row-replicated graph's results are all row activations; a spatial
      // gemm's result is `shard [P,P]`.
      DTensorType resDt;
      if (spatialP[opi] > 0)
        resDt = dtensorBlock(resTy, spatialP[opi]);
      else if (rowTile)
        resDt = dtensorRow(resTy);
      else
        resDt = dtensor(resTy);
      // A rank-reducing @reduce yields one scalar per row; its result keeps
      // every leading index but drops the trailing one, which may leave a
      // 1-D xern type. Promote *only* the 1-D case to a 2-D `[R,1]` dtensor
      // so the graph composer (which needs 2-D kernel outputs) accepts it.
      // For rank-≥2 results the standard 2-D collapse `[prod(leading),
      // last]` is already correct (and preserves the gemm-feeding shape).
      // (@reduce is not row-replicable, so resDt is always unsharded here.)
      if (callee == "reduce" && resTy.getIndices().size() <= 1) {
        int64_t R = 1;
        for (int64_t d : resolvedShape(resTy))
          R *= d;
        resDt = DTensorType::get(ctx, resDt.getElementType(), {R, 1},
                                 /*layout=*/{});
      }
      bool isOut = o->getResult(0) == returnedVal;
      // Trailing spatial GEMM in a composed graph: emit the [P,P] gemm
      // rect with the fabric.collect *inside* it (cliff tiling on the
      // sharded result). This carries the chain through to its final
      // output without an unsharded narrowing — the slice-3 chain
      // emitter then handles it as a final stage whose post_op is a
      // passthrough (kind 0). The single-op spatial gemm path (numOps
      // == 1) still goes through emitGemm.

      // Batched attention runs on a [T,1] PE strip — one independent
      // attention per (batch x head) slice; every other kernel is a [1,1]
      // rectangle. A 3-D result `[BatchHeads,Seq,HeadDim]` gives T directly;
      // a 4-D result `[Batch,Heads,Seq,HeadDim]` gives T = Batch*Heads (the
      // host transposes the `[Batch,Seq,Heads,HeadDim]` inputs so the slabs
      // line up — recorded as `xat.batch_heads`).
      int64_t rectT = 1, bhBatch = 0, bhHeads = 0;
      if (callee == "attention") {
        SmallVector<int64_t> rs =
            resolvedShape(cast<xern::TensorType>(o->getResult(0).getType()));
        if (rs.size() == 3)
          rectT = rs[0];
        else if (rs.size() == 4) {
          bhBatch = rs[0];
          bhHeads = rs[1];
          rectT = rs[0] * rs[1];
        }
      }
      // A spatial GEMM occupies a square PxP rectangle; everything else is a
      // [rectT,1] strip (rectT == 1 for non-attention).
      SmallVector<int64_t> rshape =
          (spatialP[opi] > 0)
              ? SmallVector<int64_t>{spatialP[opi], spatialP[opi]}
              : SmallVector<int64_t>{rectT, 1};

      // Operand pre-pass at program scope: a cross-rect value crossing a
      // spatial boundary needs a program-level `fabric.relayout` to widen
      // from `[]` into `shard [P,P]` on entry to a spatial gemm, or to
      // narrow back to `[]` when a spatial gemm feeds a non-spatial
      // consumer (DESIGN.md §17.5 slice 2). All non-spatial boundaries
      // pass the producer's layout through unchanged (the row-tile path
      // already arranges `shard [T,1]` ↔ `shard [T,1]` matches).
      // `relayoutInput[k]` is null when operand k is a graph input (a dist
      // materialised inside the rect below).
      auto blockShardOf = [&](DTensorType t) -> int64_t {
        ArrayRef<int64_t> l = t.getLayout();
        return (l.size() == 2 && l[0] > 1 && l[0] == l[1]) ? l[0] : 0;
      };
      SmallVector<Value> relayoutInput(o->getNumOperands());
      for (auto [opIdx, rawOp] : llvm::enumerate(o->getOperands())) {
        Value xop = resolve(rawOp);
        if (callee == "pad" && opIdx == 1)
          continue;
        auto it = rectResult.find(xop);
        if (it == rectResult.end())
          continue; // a graph input — handled inside the rect body
        Value prev = it->second;
        auto prevDT = cast<DTensorType>(prev.getType());
        DTensorType wantDT;
        if (spatialP[opi] > 0) {
          // a spatial gemm's operand wants `shard [P,P]`
          wantDT = dtensorBlock(cast<xern::TensorType>(xop.getType()),
                                spatialP[opi]);
        } else if (blockShardOf(prevDT) > 0) {
          // a non-spatial consumer of a spatial producer: narrow to
          // unsharded so the composer's snake routing keeps working
          wantDT = DTensorType::get(ctx, prevDT.getElementType(),
                                    prevDT.getShape(), /*layout=*/{});
        } else {
          // non-spatial → non-spatial: pass-through (preserve `shard [T,1]`
          // for the row-tile path; unsharded otherwise)
          wantDT = prevDT;
        }
        if (prevDT != wantDT) {
          // Insert the program-level relayout at the current outer insertion
          // point (immediately before this rect's create-call below).
          relayoutInput[opIdx] =
              b.create<RelayoutOp>(loc, wantDT, prev).getResult();
        } else {
          relayoutInput[opIdx] = prev;
        }
      }

      auto rect = b.create<RectOp>(
          loc, isOut ? TypeRange{} : TypeRange{resDt},
          b.getDenseI64ArrayAttr(rshape), /*origin=*/DenseI64ArrayAttr());
      {
        OpBuilder::InsertionGuard guard(b);
        b.setInsertionPointToStart(&rect.getBody().emplaceBlock());

        SmallVector<Value> kops;
        for (auto [opIdx, rawOp] : llvm::enumerate(o->getOperands())) {
          Value xop = resolve(rawOp); // past any folded collectives
          // @pad's operand 1 is the scalar padding_value constant; the value
          // is baked into the kernel attr, so the kernel takes only the
          // input tensor.
          if (callee == "pad" && opIdx == 1)
            continue;
          if (relayoutInput[opIdx]) {
            // a prior op's result — already widened/narrowed at program scope
            kops.push_back(relayoutInput[opIdx]);
          } else {
            // a graph input — materialise a host-ingest dist in this rect.
            // An activation is row-sharded; a weight is replicated; a spatial
            // gemm's operand is block-sharded across the PxP tile.
            auto t = cast<xern::TensorType>(xop.getType());
            DTensorType dt;
            if (spatialP[opi] > 0)
              dt = dtensorBlock(t, spatialP[opi]);
            else if (rowTile && shardedInput.count(xop))
              dt = dtensorRow(t);
            else
              dt = dtensor(t);
            // @gather / @scatter's index operand is host-supplied as f32
            // (the indices are small integers, exact in f32) — the device
            // has no integer host buffer.
            if ((callee == "gather" || callee == "scatter") && opIdx == 1)
              dt = DTensorType::get(ctx, b.getF32Type(), dt.getShape(),
                                    dt.getLayout());
            kops.push_back(
                b.create<DistOp>(loc, dt, argName[xop]).getResult());
          }
        }
        auto kernel = b.create<KernelOp>(
            loc, TypeRange{resDt}, FlatSymbolRefAttr::get(ctx, callee), kops);
        // Carry a fused attention's QK^T scale / a layernorm's epsilon onto
        // the kernel; the emitter bakes them in (sensible defaults if absent).
        if (auto sc = dyn_cast_or_null<FloatAttr>(opAttr(o, "scale")))
          kernel->setAttr("scale", sc);
        if (auto e = dyn_cast_or_null<FloatAttr>(opAttr(o, "epsilon")))
          kernel->setAttr("eps", e);
        if (auto act = dyn_cast_or_null<StringAttr>(opAttr(o, "activation_kind")))
          kernel->setAttr("activation", act);
        // A `xern.unary` mapped to the parametrised @activation kernel
        // carries its `op_kind` for the emitter to dispatch on.
        if (callee == "activation")
          if (auto k = dyn_cast_or_null<StringAttr>(opAttr(o, "op_kind")))
            kernel->setAttr("op_kind", k);
        // A @slice carries its collapsed [r0,rs,c0,cs,inCols] window; a
        // @concat its collapsed join axis (0 = stack rows, 1 = per-row).
        if (auto it = sliceWindow.find(o); it != sliceWindow.end())
          kernel->setAttr("slice_window",
                          b.getDenseI64ArrayAttr(it->second));
        if (auto it = concatAxis.find(o); it != concatAxis.end())
          kernel->setAttr("concat_axis",
                          b.getI64IntegerAttr(it->second));
        // A @transpose carries its permutation and original input shape;
        // the kernel re-strides the N-D buffer from them.
        if (auto it = transposePerm.find(o); it != transposePerm.end()) {
          kernel->setAttr("transpose_perm",
                          b.getDenseI64ArrayAttr(it->second));
          kernel->setAttr("transpose_in_shape",
                          b.getDenseI64ArrayAttr(transposeInShape[o]));
        }
        // A @broadcast carries its tiling mode; a @reduce its kind.
        if (auto it = broadcastMode.find(o); it != broadcastMode.end())
          kernel->setAttr("bcast_mode", b.getI64IntegerAttr(it->second));
        if (callee == "reduce")
          if (auto k = dyn_cast_or_null<IntegerAttr>(opAttr(o, "kind")))
            kernel->setAttr("reduce_kind",
                            StringAttr::get(ctx, reduceKindName(k.getInt())));
        // A @pad carries its collapsed [rowLo,rowHi,colLo,colHi] + value; a
        // @reverse its original shape + per-axis flip flags; @one_hot its
        // class count; @qks its scale.
        if (auto it = padParams.find(o); it != padParams.end()) {
          kernel->setAttr("pad_params",
                          b.getDenseI64ArrayAttr(it->second));
          kernel->setAttr("pad_value", padValue[o]);
        }
        if (auto it = reverseShape.find(o); it != reverseShape.end()) {
          kernel->setAttr("reverse_in_shape",
                          b.getDenseI64ArrayAttr(it->second));
          SmallVector<int64_t> flip64(reverseFlip[o].begin(),
                                      reverseFlip[o].end());
          kernel->setAttr("reverse_flip", b.getDenseI64ArrayAttr(flip64));
        }
        if (auto it = oneHotClasses.find(o); it != oneHotClasses.end())
          kernel->setAttr("num_classes", b.getI64IntegerAttr(it->second));
        // A 4-D attention: record (Batch, Heads) so the runtime transposes
        // the `[Batch,Seq,Heads,HeadDim]` inputs into the contiguous batch.
        if (bhBatch)
          kernel->setAttr("xat.batch_heads",
                          b.getDenseI64ArrayAttr({bhBatch, bhHeads}));
        // A causal attention masks scores where key index > query index.
        if (auto c = opAttr(o, "causal"))
          kernel->setAttr("causal", c);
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

    // SDY ingestion (DESIGN.md §10). Classify each sharded graph input from
    // XERN's native `arg_shardings` and record the intent on the program.
    // The layout itself stays unsharded — CerebrasHLO re-decides it; the
    // record exists so the deliberate drop is auditable, not silent.
    if (auto argShardings =
            dyn_cast_or_null<ArrayAttr>(opAttr(kernelOp, "arg_shardings"))) {
      // The SDY meshes, by symbol name, for axis sizes (the shard factor).
      DenseMap<StringRef, sdy::MeshAttr> meshes;
      for (Operation &op : *module.getBody()) {
        if (op.getName().getStringRef() != "sdy.mesh")
          continue;
        auto mp =
            dyn_cast_or_null<DictionaryAttr>(op.getPropertiesAsAttribute());
        if (!mp)
          continue;
        auto sym = dyn_cast_or_null<StringAttr>(mp.get("sym_name"));
        auto mesh = dyn_cast_or_null<sdy::MeshAttr>(mp.get("mesh"));
        if (sym && mesh)
          meshes[sym.getValue()] = mesh;
      }

      SmallVector<Attribute> intent;
      unsigned n =
          std::min<unsigned>(argShardings.size(), body.getNumArguments());
      for (unsigned i = 0; i < n; ++i) {
        auto sh = dyn_cast<DictionaryAttr>(argShardings[i]);
        if (!sh)
          continue;
        auto kind = dyn_cast_or_null<StringAttr>(sh.get("kind"));
        if (!kind || kind.getValue() == "none")
          continue; // an unsharded input — nothing to record.
        StringRef cls = classifyKind(kind.getValue());

        SmallVector<NamedAttribute> rec;
        auto add = [&](StringRef k, Attribute v) {
          rec.emplace_back(StringAttr::get(ctx, k), v);
        };
        add("arg", StringAttr::get(ctx, "g" + std::to_string(i)));
        add("class", StringAttr::get(ctx, cls));
        if (auto axis = dyn_cast_or_null<StringAttr>(sh.get("mesh_dim"))) {
          add("mesh_axis", axis);
          // The shard factor is the named axis's size in the named mesh
          // (or the sole mesh, if the entry omits `device_set`).
          sdy::MeshAttr mesh;
          if (auto ds = dyn_cast_or_null<StringAttr>(sh.get("device_set")))
            mesh = meshes.lookup(ds.getValue());
          if (!mesh && meshes.size() == 1)
            mesh = meshes.begin()->second;
          if (mesh)
            if (int64_t factor = mesh.getAxisSize(axis.getValue()))
              add("factor", IntegerAttr::get(IntegerType::get(ctx, 64),
                                             factor));
        }
        if (auto over = dyn_cast_or_null<StringAttr>(sh.get("over_index")))
          add("over_index", over);
        add("decision",
            StringAttr::get(
                ctx, cls == "data_parallel"
                         ? "dropped: data-parallel/FSDP sharding is a "
                           "cross-system orchestration concern, not a "
                           "within-wafer layout"
                         : "dropped: tensor-parallel sharding is subsumed by "
                           "within-wafer spatial parallelism; layout "
                           "re-decided by fabric-assign-layouts"));
        intent.push_back(DictionaryAttr::get(ctx, rec));
      }
      if (!intent.empty())
        program->setAttr("xern.sharding_intent", ArrayAttr::get(ctx, intent));
    }

    // The Fabric program is the whole lowered module — drop every original
    // op (compute kernel, `main`, sdy.mesh, ...). They have no SSA uses
    // outside their own regions, so erase order does not matter.
    for (Operation *op : originalOps)
      op->erase();
    // Drop XERN/SDY-only module attributes — they carry no meaning for the
    // Fabric program (DESIGN.md §10).
    for (NamedAttribute na : llvm::to_vector(module->getDiscardableAttrs())) {
      StringRef nm = na.getName().strref();
      if (nm.starts_with("xern.") || nm.starts_with("sdy."))
        module->removeDiscardableAttr(na.getName());
    }
  }
};

} // namespace
} // namespace fabric
} // namespace cerebrashlo
