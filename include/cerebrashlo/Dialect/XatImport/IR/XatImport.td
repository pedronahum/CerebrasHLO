#ifndef CEREBRASHLO_XATIMPORT_TD
#define CEREBRASHLO_XATIMPORT_TD

include "mlir/IR/OpBase.td"

//===----------------------------------------------------------------------===//
// The xat import dialect (DESIGN.md §10, D12 — xat ingestion).
//
// `xat` is XERN's transformer-accelerator dialect. The `xat-decompose` pass
// runs *before* CerebrasHLO's interception point, so a real attention /
// transformer dump arrives carrying `xat` ops — `xat.qk_contract`,
// `xat.softmax_reduce`, `xat.sv_contract`, `xat.quantize`, `xat.fused_*`. This
// dialect is a CerebrasHLO-side stub registered only so such a dump *parses*:
// the ops are walked generically by name (D12), so there are no mirrored
// types or attributes — `xat` ops reuse the `!xern.tensor` type.
//===----------------------------------------------------------------------===//

def XatImport_Dialect : Dialect {
  let name = "xat";
  let summary = "Import-side stub for XERN's xat (transformer) dialect (D12).";
  let cppNamespace = "::cerebrashlo::xat";
}

#endif // CEREBRASHLO_XATIMPORT_TD
