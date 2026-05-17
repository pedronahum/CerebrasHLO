add_llvm_executable(cerebras-hlo-translate cerebras-hlo-translate.cpp)
llvm_update_compile_flags(cerebras-hlo-translate)

target_link_libraries(cerebras-hlo-translate
  PRIVATE
  CerebrasHLOEmit
  CerebrasHLOFabric
  CerebrasHLOFabricTransforms
  MLIRIR
  MLIRParser
  MLIRPass
  MLIRSupport
  )

mlir_check_all_link_libraries(cerebras-hlo-translate)
