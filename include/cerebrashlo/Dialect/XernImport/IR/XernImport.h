//===- XernImport.h - Xern import dialect -----------------------*- C++ -*-===//
#ifndef CEREBRASHLO_DIALECT_XERNIMPORT_IR_XERNIMPORT_H
#define CEREBRASHLO_DIALECT_XERNIMPORT_IR_XERNIMPORT_H

#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dialect.h"

#include "cerebrashlo/Dialect/XernImport/IR/XernImportDialect.h.inc"

#define GET_ATTRDEF_CLASSES
#include "cerebrashlo/Dialect/XernImport/IR/XernImportAttrs.h.inc"

#define GET_TYPEDEF_CLASSES
#include "cerebrashlo/Dialect/XernImport/IR/XernImportTypes.h.inc"

#endif // CEREBRASHLO_DIALECT_XERNIMPORT_IR_XERNIMPORT_H
