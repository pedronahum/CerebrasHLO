//===- XatImportDialect.cpp - xat import dialect --------------------------===//
#include "cerebrashlo/Dialect/XatImport/IR/XatImport.h"

#include "cerebrashlo/Dialect/XatImport/IR/XatImportDialect.cpp.inc"

using namespace cerebrashlo::xat;

void XatImportDialect::initialize() {
  // `xat` ops are walked generically by name — CerebrasHLO mirrors no xat
  // types or ops, only registers the dialect so a dump parses (D12).
  allowUnknownOperations();
}
