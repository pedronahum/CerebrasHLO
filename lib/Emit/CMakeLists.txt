# Embed the spatial-kernel CSL templates (kernels/) as C++ string constants
# at configure time. Editing a template requires re-running cmake.
set(_spatial_gemm ${PROJECT_SOURCE_DIR}/kernels/spatial_gemm)
file(READ ${_spatial_gemm}/layout.csl _SPATIAL_GEMM_LAYOUT)
file(READ ${_spatial_gemm}/pe.csl _SPATIAL_GEMM_PE)
file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/SpatialGemmTemplate.h
"// Generated from kernels/spatial_gemm/ at configure time — do not edit.\n"
"#pragma once\n"
"namespace cerebrashlo {\nnamespace emit {\n"
"static const char *kSpatialGemmLayoutCsl = R\"CSLTEMPLATE(${_SPATIAL_GEMM_LAYOUT})CSLTEMPLATE\";\n"
"static const char *kSpatialGemmPeCsl = R\"CSLTEMPLATE(${_SPATIAL_GEMM_PE})CSLTEMPLATE\";\n"
"} // namespace emit\n} // namespace cerebrashlo\n")

add_mlir_library(CerebrasHLOEmit
  CslEmitter.cpp

  ADDITIONAL_HEADER_DIRS
  ${PROJECT_SOURCE_DIR}/include/cerebrashlo/Emit

  LINK_LIBS PUBLIC
  CerebrasHLOFabric
  MLIRIR
  MLIRSupport
  )

target_include_directories(CerebrasHLOEmit PRIVATE ${CMAKE_CURRENT_BINARY_DIR})
