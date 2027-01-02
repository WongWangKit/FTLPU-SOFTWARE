cmake_minimum_required(VERSION 3.20)

project(FTLPU_SOFTWARE LANGUAGES CXX)

option(FTLPU_EXPERIMENTAL_PAGE_HOLD
    "Clock-enable compute independently during a synchronized weight transfer" OFF)
# Column expressions exist solely during Schedule construction.
# All executable programs use NVX3, including backpressured local streams.
set(FTLPU_EXPERIMENTAL_VXM_GROUPS ON)
set(FTLPU_EXPERIMENTAL_VXM_COLUMNS ON)
set(FTLPU_EXPERIMENTAL_VXM_ALL_SPECIAL ON)
set(FTLPU_EXPERIMENTAL_VXM_FP32_IO ON)
add_compile_definitions(FTLPU_EXPERIMENTAL_VXM_GROUPS=1
    FTLPU_EXPERIMENTAL_VXM_COLUMNS=1 FTLPU_EXPERIMENTAL_VXM_ALL_SPECIAL=1)

option(FTLPU_ENABLE_ADDRESS_SANITIZER
    "Instrument FTLPU compiler and runtime targets with AddressSanitizer" OFF)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Some LLVM/IREE cache configurations intentionally clear CMake's default
# MSVC Release flags. Keep FTLPU's cycle-accurate CModel optimized even when
# this project is configured through one of those caches.
if(MSVC)
    add_compile_options(
        $<$<CONFIG:Release>:/O2>
        $<$<CONFIG:Release>:/Ob2>)
endif()

set(FTLPU_CMODEL_DIR
    "${CMAKE_CURRENT_SOURCE_DIR}/../FTLPU-CMODEL"
    CACHE PATH
    "Path to the FTLPU-CMODEL repository")

set(FTLPU_HARDWARE_CONFIG
    "${FTLPU_CMODEL_DIR}/config/ftlpu-lpu32.json"
    CACHE FILEPATH
    "Shared hardware target JSON used by FTLPU-SOFTWARE and FTLPU-CMODEL")
set(FTLPU_GENERATED_INCLUDE_DIR
    "${CMAKE_CURRENT_BINARY_DIR}/generated/include")
set(FTLPU_GENERATED_HARDWARE_CONFIG
    "${FTLPU_GENERATED_INCLUDE_DIR}/ftlpu/core/hardware_config.hpp")
include("${FTLPU_CMODEL_DIR}/cmake/FTLPUHardwareConfig.cmake")
ftlpu_generate_hardware_config(
    "${FTLPU_HARDWARE_CONFIG}"
    "${FTLPU_GENERATED_HARDWARE_CONFIG}")

# The CSA2 radix schedule uses four 8-lane tiles, slices 0..51, two
# banks, and scratch rows 6144..6175. Other profiles use the common runtime.
file(READ "${FTLPU_HARDWARE_CONFIG}" hardware_json)
string(JSON tile_rows GET "${hardware_json}" topology tiles_per_slice)
string(JSON tile_lanes GET "${hardware_json}" topology lanes_per_tile)
string(JSON lane_bytes GET "${hardware_json}" mem bytes_per_lane)
string(JSON mem_slices GET "${hardware_json}" mem slices_per_hemisphere)
string(JSON mem_banks GET "${hardware_json}" mem banks_per_slice)
string(JSON mem_rows GET "${hardware_json}" mem rows_per_bank)
set(FTLPU_HAS_CSA2_RADIX OFF)
if(tile_rows EQUAL 4 AND tile_lanes EQUAL 8 AND lane_bytes EQUAL 1 AND mem_slices GREATER_EQUAL 52
   AND mem_banks GREATER_EQUAL 2 AND mem_rows GREATER 6175)
    set(FTLPU_HAS_CSA2_RADIX ON)
endif()

enable_testing()

add_subdirectory(runtime)
# Lightweight native backend also serves tests without an LLVM installation.
add_subdirectory(compiler/native)
option(FTLPU_BUILD_COMPILER "Build the LLVM/MLIR compiler" ON)
if(FTLPU_BUILD_COMPILER)
    # On Unix the pinned LLVM module checks C compiler flags as well.
    # Keep the standalone runtime and native-only builds C++ only.
    if(UNIX AND NOT CMAKE_C_COMPILER_LOADED)
        enable_language(C)
    endif()
    add_subdirectory(compiler)
endif()
