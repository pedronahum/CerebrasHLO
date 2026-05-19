add_mlir_dialect_library(CerebrasHLOSdyImport
  SdyImportDialect.cpp

  ADDITIONAL_HEADER_DIRS
  ${PROJECT_SOURCE_DIR}/include/cerebrashlo/Dialect/SdyImport

  DEPENDS
  CerebrasHLOSdyImportIncGen

  LINK_LIBS PUBLIC
  MLIRIR
  MLIRSupport
  )
