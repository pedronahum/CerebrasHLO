add_mlir_library(CerebrasHLOEmit
  CslEmitter.cpp

  ADDITIONAL_HEADER_DIRS
  ${PROJECT_SOURCE_DIR}/include/cerebrashlo/Emit

  LINK_LIBS PUBLIC
  CerebrasHLOFabric
  MLIRIR
  MLIRSupport
  )
