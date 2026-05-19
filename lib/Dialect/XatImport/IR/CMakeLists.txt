add_mlir_dialect_library(CerebrasHLOXatImport
  XatImportDialect.cpp

  ADDITIONAL_HEADER_DIRS
  ${PROJECT_SOURCE_DIR}/include/cerebrashlo/Dialect/XatImport

  DEPENDS
  CerebrasHLOXatImportIncGen

  LINK_LIBS PUBLIC
  MLIRIR
  MLIRSupport
  )
