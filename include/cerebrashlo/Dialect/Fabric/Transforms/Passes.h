//===- Passes.h - CerebrasHLO Fabric transforms -----------------*- C++ -*-===//
#ifndef CEREBRASHLO_DIALECT_FABRIC_TRANSFORMS_PASSES_H
#define CEREBRASHLO_DIALECT_FABRIC_TRANSFORMS_PASSES_H

#include "mlir/Pass/Pass.h"

#include "cerebrashlo/Dialect/Fabric/IR/FabricDialect.h"
#include "cerebrashlo/Dialect/Fabric/IR/FabricOps.h"

namespace cerebrashlo {
namespace fabric {

#define GEN_PASS_DECL
#include "cerebrashlo/Dialect/Fabric/Transforms/Passes.h.inc"

#define GEN_PASS_REGISTRATION
#include "cerebrashlo/Dialect/Fabric/Transforms/Passes.h.inc"

} // namespace fabric
} // namespace cerebrashlo

#endif // CEREBRASHLO_DIALECT_FABRIC_TRANSFORMS_PASSES_H
