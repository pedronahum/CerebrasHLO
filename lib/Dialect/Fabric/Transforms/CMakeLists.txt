add_mlir_dialect_library(CerebrasHLOFabricTransforms
  Placement.cpp

  ADDITIONAL_HEADER_DIRS
  ${PROJECT_SOURCE_DIR}/include/cerebrashlo/Dialect/Fabric/Transforms

  DEPENDS
  CerebrasHLOFabricTransformsPassIncGen

  LINK_LIBS PUBLIC
  CerebrasHLOFabric
  MLIRIR
  MLIRPass
  MLIRSupport
  )
