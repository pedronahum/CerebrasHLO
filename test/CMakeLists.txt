configure_lit_site_cfg(
  ${CMAKE_CURRENT_SOURCE_DIR}/lit.site.cfg.py.in
  ${CMAKE_CURRENT_BINARY_DIR}/lit.site.cfg.py
  MAIN_CONFIG
  ${CMAKE_CURRENT_SOURCE_DIR}/lit.cfg.py
  )

add_lit_testsuite(check-cerebras-hlo "Running the CerebrasHLO regression tests"
  ${CMAKE_CURRENT_BINARY_DIR}
  DEPENDS cerebras-hlo-opt cerebras-hlo-translate
  )
add_lit_testsuites(CEREBRAS_HLO ${CMAKE_CURRENT_SOURCE_DIR}
  DEPENDS cerebras-hlo-opt cerebras-hlo-translate
  )
