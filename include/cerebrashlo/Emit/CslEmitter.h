//===- CslEmitter.h - Fabric IR -> CSL source -------------------*- C++ -*-===//
//
// Lowers a placed single-rectangle Fabric program to CSL source (DESIGN.md
// §12, P1). P1 supports one primitive — @gemm — on a 1x1 PE rectangle.
//
//===----------------------------------------------------------------------===//
#ifndef CEREBRASHLO_EMIT_CSLEMITTER_H
#define CEREBRASHLO_EMIT_CSLEMITTER_H

#include "cerebrashlo/Dialect/Fabric/IR/FabricOps.h"
#include "mlir/Support/LogicalResult.h"

#include <string>

namespace cerebrashlo {
namespace emit {

/// The CSL artifacts emitted for one Fabric program.
struct EmitResult {
  std::string layoutCsl;    // layout.csl  — fabric layout + exports
  std::string peCsl;        // pe.csl      — the per-PE kernel
  std::string manifestJson; // manifest.json — drives the cslc driver + runtime
};

/// Emit CSL for a placed single-rectangle Fabric program. Diagnostics are
/// emitted on `program` for any unsupported shape.
mlir::FailureOr<EmitResult> emitCsl(fabric::ProgramOp program);

} // namespace emit
} // namespace cerebrashlo

#endif // CEREBRASHLO_EMIT_CSLEMITTER_H
