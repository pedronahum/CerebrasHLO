# CerebrasHLO — standalone out-of-tree MLIR project.
#
# Configure with the Homebrew LLVM/MLIR (DESIGN.md §8/§9):
#   cmake -G Ninja -B build \
#     -DMLIR_DIR=/opt/homebrew/opt/llvm/lib/cmake/mlir \
#     -DLLVM_DIR=/opt/homebrew/opt/llvm/lib/cmake/llvm
#   cmake --build build
cmake_minimum_required(VERSION 3.20)
project(CerebrasHLO LANGUAGES CXX C)

set(CMAKE_CXX_STANDARD 17 CACHE STRING "C++ standard")
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(MLIR REQUIRED CONFIG)
message(STATUS "Using MLIRConfig.cmake in: ${MLIR_DIR}")
message(STATUS "Using LLVMConfig.cmake in: ${LLVM_DIR}")

list(APPEND CMAKE_MODULE_PATH "${MLIR_CMAKE_DIR}")
list(APPEND CMAKE_MODULE_PATH "${LLVM_CMAKE_DIR}")

include(TableGen)
include(AddLLVM)
include(AddMLIR)
include(HandleLLVMOptions)

include_directories(${LLVM_INCLUDE_DIRS})
include_directories(${MLIR_INCLUDE_DIRS})
include_directories(${PROJECT_SOURCE_DIR}/include)
include_directories(${PROJECT_BINARY_DIR}/include)
link_directories(${LLVM_BUILD_LIBRARY_DIR})
add_definitions(${LLVM_DEFINITIONS})

add_subdirectory(include/cerebrashlo/Dialect/Fabric/IR)
add_subdirectory(include/cerebrashlo/Dialect/Fabric/Transforms)
add_subdirectory(lib/Dialect/Fabric/IR)
add_subdirectory(lib/Dialect/Fabric/Transforms)
add_subdirectory(lib/Emit)
add_subdirectory(tools/cerebras-hlo-opt)
add_subdirectory(tools/cerebras-hlo-translate)
