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

# The sub-rect SUMMA template (DESIGN.md §17.5 slice 2b) — a 4-file kernel
# the composer drops into a wider grid: layout.csl + pe.csl + filler.csl plus
# the vendor fork of <collectives_2d> (3 sibling files under
# collectives_2d_subrect/). Embedded as 6 C string constants so
# cerebras-hlo-translate is self-contained.
function(embed_subrect_template)
  set(_DIR ${PROJECT_SOURCE_DIR}/kernels/spatial_gemm_subrect)
  file(READ ${_DIR}/layout.csl                              _LAYOUT)
  file(READ ${_DIR}/layout_multi.csl                        _LAYOUT_MULTI)
  file(READ ${_DIR}/layout_chained.csl                      _LAYOUT_CHAINED)
  file(READ ${_DIR}/layout_distributed.csl                  _LAYOUT_DIST)
  file(READ ${_DIR}/pe.csl                                  _PE)
  file(READ ${_DIR}/pe_distributed.csl                      _PE_DIST)
  file(READ ${_DIR}/filler.csl                              _FILLER)
  file(READ ${_DIR}/pe_consumer.csl                         _CONSUMER)
  file(READ ${_DIR}/pe_consumer_add.csl                     _CONSUMER_ADD)
  file(READ ${_DIR}/pe_consumer_gelu.csl                    _CONSUMER_GELU)
  file(READ ${_DIR}/pe_consumer_mul.csl                     _CONSUMER_MUL)
  file(READ ${_DIR}/pe_consumer_sub.csl                     _CONSUMER_SUB)
  file(READ ${_DIR}/pe_consumer_div.csl                     _CONSUMER_DIV)
  file(READ ${_DIR}/pe_consumer_rmsnorm.csl                 _CONSUMER_RMS)
  file(READ ${_DIR}/my_broadcast.csl                        _MY_BCAST)
  file(READ ${_DIR}/collectives_2d_subrect/params.csl       _C2D_PARAMS)
  file(READ ${_DIR}/collectives_2d_subrect/pe.csl           _C2D_PE)
  file(READ ${_DIR}/collectives_2d_subrect/ctrl_wavelet.csl _C2D_CTRL)
  file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/SpatialGemmSubrect.h
"// Generated from ${_DIR} at configure time — do not edit.\n"
"#pragma once\n"
"namespace cerebrashlo {\nnamespace emit {\n"
"static const char *kSpatialGemmSubrectLayoutCsl       = R\"CSLTEMPLATE(${_LAYOUT})CSLTEMPLATE\";\n"
"static const char *kSpatialGemmSubrectLayoutMultiCsl  = R\"CSLTEMPLATE(${_LAYOUT_MULTI})CSLTEMPLATE\";\n"
"static const char *kSpatialGemmSubrectLayoutChainedCsl = R\"CSLTEMPLATE(${_LAYOUT_CHAINED})CSLTEMPLATE\";\n"
"static const char *kSpatialGemmSubrectLayoutDistributedCsl = R\"CSLTEMPLATE(${_LAYOUT_DIST})CSLTEMPLATE\";\n"
"static const char *kSpatialGemmSubrectPeCsl           = R\"CSLTEMPLATE(${_PE})CSLTEMPLATE\";\n"
"static const char *kSpatialGemmSubrectPeDistributedCsl = R\"CSLTEMPLATE(${_PE_DIST})CSLTEMPLATE\";\n"
"static const char *kSpatialGemmSubrectFillerCsl    = R\"CSLTEMPLATE(${_FILLER})CSLTEMPLATE\";\n"
"static const char *kSpatialGemmSubrectConsumerCsl     = R\"CSLTEMPLATE(${_CONSUMER})CSLTEMPLATE\";\n"
"static const char *kSpatialGemmSubrectConsumerAddCsl  = R\"CSLTEMPLATE(${_CONSUMER_ADD})CSLTEMPLATE\";\n"
"static const char *kSpatialGemmSubrectConsumerGeluCsl = R\"CSLTEMPLATE(${_CONSUMER_GELU})CSLTEMPLATE\";\n"
"static const char *kSpatialGemmSubrectConsumerMulCsl  = R\"CSLTEMPLATE(${_CONSUMER_MUL})CSLTEMPLATE\";\n"
"static const char *kSpatialGemmSubrectConsumerSubCsl  = R\"CSLTEMPLATE(${_CONSUMER_SUB})CSLTEMPLATE\";\n"
"static const char *kSpatialGemmSubrectConsumerDivCsl  = R\"CSLTEMPLATE(${_CONSUMER_DIV})CSLTEMPLATE\";\n"
"static const char *kSpatialGemmSubrectConsumerRmsCsl  = R\"CSLTEMPLATE(${_CONSUMER_RMS})CSLTEMPLATE\";\n"
"static const char *kSpatialGemmSubrectMyBroadcastCsl  = R\"CSLTEMPLATE(${_MY_BCAST})CSLTEMPLATE\";\n"
"static const char *kSpatialGemmSubrectC2dParamsCsl = R\"CSLTEMPLATE(${_C2D_PARAMS})CSLTEMPLATE\";\n"
"static const char *kSpatialGemmSubrectC2dPeCsl     = R\"CSLTEMPLATE(${_C2D_PE})CSLTEMPLATE\";\n"
"static const char *kSpatialGemmSubrectC2dCtrlCsl   = R\"CSLTEMPLATE(${_C2D_CTRL})CSLTEMPLATE\";\n"
"} // namespace emit\n} // namespace cerebrashlo\n")
endfunction()

embed_subrect_template()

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
