//===- FabricOps.h - CerebrasHLO Fabric ops ---------------------*- C++ -*-===//
#ifndef CEREBRASHLO_DIALECT_FABRIC_IR_FABRICOPS_H
#define CEREBRASHLO_DIALECT_FABRIC_IR_FABRICOPS_H

#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include "cerebrashlo/Dialect/Fabric/IR/FabricDialect.h"
#include "cerebrashlo/Dialect/Fabric/IR/FabricTypes.h"

#define GET_OP_CLASSES
#include "cerebrashlo/Dialect/Fabric/IR/FabricOps.h.inc"

#endif // CEREBRASHLO_DIALECT_FABRIC_IR_FABRICOPS_H
