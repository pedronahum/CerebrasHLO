//===- FabricDialect.cpp - CerebrasHLO Fabric dialect ---------------------===//
//
// Defines the Fabric dialect, its types, and dialect registration. The type
// storage classes and `initialize()` live in one translation unit so that
// `addTypes<>` sees complete storage definitions.
//
//===----------------------------------------------------------------------===//
#include "cerebrashlo/Dialect/Fabric/IR/FabricDialect.h"

#include "cerebrashlo/Dialect/Fabric/IR/FabricOps.h"
#include "cerebrashlo/Dialect/Fabric/IR/FabricTypes.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"
#include "llvm/ADT/TypeSwitch.h"

#include "cerebrashlo/Dialect/Fabric/IR/FabricOpsDialect.cpp.inc"

#define GET_TYPEDEF_CLASSES
#include "cerebrashlo/Dialect/Fabric/IR/FabricOpsTypes.cpp.inc"

using namespace cerebrashlo::fabric;

void FabricDialect::initialize() {
  addOperations<
#define GET_OP_LIST
#include "cerebrashlo/Dialect/Fabric/IR/FabricOps.cpp.inc"
      >();
  addTypes<
#define GET_TYPEDEF_LIST
#include "cerebrashlo/Dialect/Fabric/IR/FabricOpsTypes.cpp.inc"
      >();
}
