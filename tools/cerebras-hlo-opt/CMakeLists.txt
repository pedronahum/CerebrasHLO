add_llvm_executable(cerebras-hlo-opt cerebras-hlo-opt.cpp)
llvm_update_compile_flags(cerebras-hlo-opt)

target_link_libraries(cerebras-hlo-opt
  PRIVATE
  CerebrasHLOFabric
  CerebrasHLOFabricTransforms
  CerebrasHLOXernImport
  CerebrasHLOSdyImport
  CerebrasHLOXatImport
  MLIRIR
  MLIRParser
  MLIRSupport
  MLIROptLib
  )

mlir_check_all_link_libraries(cerebras-hlo-opt)
