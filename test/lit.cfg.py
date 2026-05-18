# Lit configuration for the CerebrasHLO test suite (DESIGN.md §12.5).
import os

import lit.formats
from lit.llvm import llvm_config

config.name = "CerebrasHLO"
config.test_format = lit.formats.ShTest(not llvm_config.use_lit_shell)
config.suffixes = [".mlir"]
config.test_source_root = os.path.dirname(__file__)
config.test_exec_root = os.path.join(config.cerebras_hlo_obj_root, "test")

llvm_config.use_default_substitutions()

tool_dirs = [config.cerebras_hlo_tools_dir, config.llvm_tools_dir]
tools = ["cerebras-hlo-opt", "cerebras-hlo-translate", "FileCheck", "not"]
llvm_config.add_tool_substitutions(tools, tool_dirs)
