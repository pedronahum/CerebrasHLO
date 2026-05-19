//===- cerebras-hlo-opt.cpp - CerebrasHLO optimizer driver ----------------===//
//
// The CerebrasHLO `opt` tool. P1: registers the Fabric dialect and its passes
// so .mlir files can be parsed, verified, transformed, and round-tripped
// (DESIGN.md §12, P1).
//
//===----------------------------------------------------------------------===//
#include "mlir/IR/DialectRegistry.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"

#include "cerebrashlo/Dialect/Fabric/IR/FabricDialect.h"
#include "cerebrashlo/Dialect/Fabric/Transforms/Passes.h"
#include "cerebrashlo/Dialect/SdyImport/IR/SdyImport.h"
#include "cerebrashlo/Dialect/XatImport/IR/XatImport.h"
#include "cerebrashlo/Dialect/XernImport/IR/XernImport.h"

int main(int argc, char **argv) {
  mlir::DialectRegistry registry;
  registry.insert<cerebrashlo::fabric::FabricDialect>();
  registry.insert<cerebrashlo::xern::XernImportDialect>();
  registry.insert<cerebrashlo::sdy::SdyImportDialect>();
  registry.insert<cerebrashlo::xat::XatImportDialect>();

  cerebrashlo::fabric::registerFabricPasses();

  return mlir::asMainReturnCode(mlir::MlirOptMain(
      argc, argv, "CerebrasHLO optimizer driver\n", registry));
}
