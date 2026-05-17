//===- XernImportDialect.cpp - Xern import dialect ------------------------===//
#include "cerebrashlo/Dialect/XernImport/IR/XernImport.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"
#include "llvm/ADT/TypeSwitch.h"

#include "cerebrashlo/Dialect/XernImport/IR/XernImportDialect.cpp.inc"

#define GET_ATTRDEF_CLASSES
#include "cerebrashlo/Dialect/XernImport/IR/XernImportAttrs.cpp.inc"

#define GET_TYPEDEF_CLASSES
#include "cerebrashlo/Dialect/XernImport/IR/XernImportTypes.cpp.inc"

using namespace cerebrashlo::xern;

void XernImportDialect::initialize() {
  addAttributes<
#define GET_ATTRDEF_LIST
#include "cerebrashlo/Dialect/XernImport/IR/XernImportAttrs.cpp.inc"
      >();
  addTypes<
#define GET_TYPEDEF_LIST
#include "cerebrashlo/Dialect/XernImport/IR/XernImportTypes.cpp.inc"
      >();
  // Xern ops are parsed generically — CerebrasHLO mirrors only the types it
  // needs and walks ops by name (D12). The XERN dump emits generic op form.
  allowUnknownOperations();
}
