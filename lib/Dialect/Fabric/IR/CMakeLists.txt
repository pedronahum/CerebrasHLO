add_mlir_dialect_library(CerebrasHLOFabric
  FabricDialect.cpp
  FabricOps.cpp

  ADDITIONAL_HEADER_DIRS
  ${PROJECT_SOURCE_DIR}/include/cerebrashlo/Dialect/Fabric

  DEPENDS
  MLIRFabricOpsIncGen

  LINK_LIBS PUBLIC
  MLIRIR
  MLIRSupport
  )
