set(LLVM_TARGET_DEFINITIONS XatImport.td)
mlir_tablegen(XatImportDialect.h.inc -gen-dialect-decls -dialect=xat)
mlir_tablegen(XatImportDialect.cpp.inc -gen-dialect-defs -dialect=xat)
add_public_tablegen_target(CerebrasHLOXatImportIncGen)
