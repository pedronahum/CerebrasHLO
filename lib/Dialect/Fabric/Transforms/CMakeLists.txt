add_mlir_dialect_library(CerebrasHLOFabricTransforms
  AssignLayouts.cpp
  ColorAllocation.cpp
  Placement.cpp
  RedistLegalize.cpp
  RouteInsertion.cpp
  Scheduling.cpp
  XernToFabric.cpp

  ADDITIONAL_HEADER_DIRS
  ${PROJECT_SOURCE_DIR}/include/cerebrashlo/Dialect/Fabric/Transforms

  DEPENDS
  CerebrasHLOFabricTransformsPassIncGen
  CerebrasHLOXernImportIncGen
  CerebrasHLOSdyImportIncGen

  LINK_LIBS PUBLIC
  CerebrasHLOFabric
  CerebrasHLOXernImport
  CerebrasHLOSdyImport
  MLIRIR
  MLIRPass
  MLIRSupport
  )
