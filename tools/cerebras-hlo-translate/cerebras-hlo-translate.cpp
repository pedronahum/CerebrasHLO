//===- cerebras-hlo-translate.cpp - Fabric IR -> CSL ----------------------===//
//
// Reads a Fabric IR .mlir file, places it, and emits CSL source
// (layout.csl, pe.csl, manifest.json) into an output directory (DESIGN.md
// §12, P1).
//
//===----------------------------------------------------------------------===//
#include "cerebrashlo/Dialect/Fabric/IR/FabricDialect.h"
#include "cerebrashlo/Dialect/Fabric/IR/FabricOps.h"
#include "cerebrashlo/Dialect/Fabric/Transforms/Passes.h"
#include "cerebrashlo/Emit/CslEmitter.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/raw_ostream.h"

using namespace llvm;
using namespace mlir;

static cl::opt<std::string> inputFile(cl::Positional,
                                      cl::desc("<input Fabric .mlir>"),
                                      cl::Required);
static cl::opt<std::string> outDir("o", cl::desc("output directory"),
                                   cl::value_desc("dir"), cl::Required);

static LogicalResult writeFile(const Twine &path, StringRef contents) {
  std::error_code ec;
  raw_fd_ostream os(path.str(), ec);
  if (ec) {
    errs() << "error: cannot write " << path << ": " << ec.message() << "\n";
    return failure();
  }
  os << contents;
  return success();
}

int main(int argc, char **argv) {
  cl::ParseCommandLineOptions(argc, argv,
                              "CerebrasHLO Fabric IR -> CSL translator\n");

  MLIRContext context;
  context.getOrLoadDialect<cerebrashlo::fabric::FabricDialect>();

  OwningOpRef<ModuleOp> module =
      parseSourceFile<ModuleOp>(inputFile, &context);
  if (!module) {
    errs() << "error: failed to parse " << inputFile << "\n";
    return 1;
  }

  // Legalize cross-rectangle dataflow into routes, place, then schedule and
  // allocate fabric colors — so the emitter can reuse a color across routes
  // whose pipeline windows do not overlap (DESIGN.md §5.3, §12.6).
  PassManager pm(&context);
  pm.addNestedPass<cerebrashlo::fabric::ProgramOp>(
      cerebrashlo::fabric::createFabricAssignLayouts());
  pm.addNestedPass<cerebrashlo::fabric::ProgramOp>(
      cerebrashlo::fabric::createFabricRedistLegalize());
  pm.addNestedPass<cerebrashlo::fabric::ProgramOp>(
      cerebrashlo::fabric::createFabricRouteInsertion());
  pm.addNestedPass<cerebrashlo::fabric::ProgramOp>(
      cerebrashlo::fabric::createFabricPlacement());
  pm.addNestedPass<cerebrashlo::fabric::ProgramOp>(
      cerebrashlo::fabric::createFabricSchedule());
  pm.addNestedPass<cerebrashlo::fabric::ProgramOp>(
      cerebrashlo::fabric::createFabricAllocateColors());
  if (failed(pm.run(*module))) {
    errs() << "error: fabric placement / color allocation failed\n";
    return 1;
  }

  cerebrashlo::fabric::ProgramOp program;
  module->walk([&](cerebrashlo::fabric::ProgramOp p) { program = p; });
  if (!program) {
    errs() << "error: no fabric.program in " << inputFile << "\n";
    return 1;
  }

  FailureOr<cerebrashlo::emit::EmitResult> result =
      cerebrashlo::emit::emitCsl(program);
  if (failed(result))
    return 1;

  if (std::error_code ec = sys::fs::create_directories(outDir.getValue())) {
    errs() << "error: cannot create " << outDir << ": " << ec.message() << "\n";
    return 1;
  }

  SmallString<128> layoutPath(outDir), pePath(outDir), manifestPath(outDir),
      sourcemapPath(outDir);
  sys::path::append(layoutPath, "layout.csl");
  sys::path::append(pePath, "pe.csl");
  sys::path::append(manifestPath, "manifest.json");
  sys::path::append(sourcemapPath, "sourcemap.json");

  if (failed(writeFile(layoutPath, result->layoutCsl)) ||
      failed(writeFile(pePath, result->peCsl)) ||
      failed(writeFile(manifestPath, result->manifestJson)) ||
      failed(writeFile(sourcemapPath, result->sourcemapJson)))
    return 1;

  outs() << "wrote " << layoutPath << "\n"
         << "wrote " << pePath << "\n"
         << "wrote " << manifestPath << "\n"
         << "wrote " << sourcemapPath << "\n";
  return 0;
}
