add_mlir_dialect_library(CerebrasHLOXernImport
  XernImportDialect.cpp

  ADDITIONAL_HEADER_DIRS
  ${PROJECT_SOURCE_DIR}/include/cerebrashlo/Dialect/XernImport

  DEPENDS
  CerebrasHLOXernImportIncGen

  LINK_LIBS PUBLIC
  MLIRIR
  MLIRSupport
  )
