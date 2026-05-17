//===- cerebras-hlo-opt.cpp - CerebrasHLO optimizer driver ----------------===//
//
// The CerebrasHLO `opt` tool. P1: registers the Fabric dialect so .mlir files
// can be parsed, verified, and round-tripped (DESIGN.md §12, P1).
//
//===----------------------------------------------------------------------===//
#include "mlir/IR/DialectRegistry.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"

#include "cerebrashlo/Dialect/Fabric/IR/FabricDialect.h"

int main(int argc, char **argv) {
  mlir::DialectRegistry registry;
  registry.insert<cerebrashlo::fabric::FabricDialect>();

  return mlir::asMainReturnCode(mlir::MlirOptMain(
      argc, argv, "CerebrasHLO optimizer driver\n", registry));
}
