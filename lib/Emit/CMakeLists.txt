# Embed the spatial-kernel CSL templates (kernels/) as C++ string constants
# at configure time. Editing a template requires re-running cmake.
function(embed_csl_template name dir)
  file(READ ${dir}/layout.csl _LAYOUT)
  file(READ ${dir}/pe.csl _PE)
  file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/${name}.h
"// Generated from ${dir} at configure time — do not edit.\n"
"#pragma once\n"
"namespace cerebrashlo {\nnamespace emit {\n"
"static const char *k${name}LayoutCsl = R\"CSLTEMPLATE(${_LAYOUT})CSLTEMPLATE\";\n"
"static const char *k${name}PeCsl = R\"CSLTEMPLATE(${_PE})CSLTEMPLATE\";\n"
"} // namespace emit\n} // namespace cerebrashlo\n")
endfunction()

embed_csl_template(SpatialGemm ${PROJECT_SOURCE_DIR}/kernels/spatial_gemm)
embed_csl_template(FlashAttention ${PROJECT_SOURCE_DIR}/kernels/flash_attention)
embed_csl_template(Pipeline ${PROJECT_SOURCE_DIR}/kernels/pipeline)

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
