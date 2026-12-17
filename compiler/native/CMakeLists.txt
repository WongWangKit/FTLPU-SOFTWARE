# Never link this target into a device runner or the runtime library.
add_library(ftlpu_native_codegen STATIC moe_tile_program.cpp)
target_include_directories(ftlpu_native_codegen PUBLIC ../include)
target_link_libraries(ftlpu_native_codegen PUBLIC ftlpu_software)

# Enforce the dependency direction even when a helper library is interposed.
# Codegen can consume the runtime ABI. Execution-only products cannot consume
# codegen. CMake checks the entire link interface at generation time.
set_property(TARGET ftlpu_native_codegen PROPERTY INTERFACE_FTLPU_USES_CODEGEN TRUE)
set_property(TARGET ftlpu_native_codegen APPEND PROPERTY COMPATIBLE_INTERFACE_BOOL FTLPU_USES_CODEGEN)

if(FTLPU_HAS_NMX2_PROJECTION)
    target_sources(ftlpu_native_codegen PRIVATE native_projection.cpp)
endif()
if(FTLPU_HAS_CSA2_RADIX)
    target_sources(ftlpu_native_codegen PRIVATE csa2_program.cpp)
endif()

# MSVC's localized /showIncludes output can miss a configured hardware change.
file(GLOB native_headers CONFIGURE_DEPENDS "../include/ftlpu/compiler/Native/*.hpp" "*.hpp")
file(GLOB_RECURSE abi_headers CONFIGURE_DEPENDS
    "${CMAKE_SOURCE_DIR}/runtime/include/ftlpu/*.hpp" "${FTLPU_CMODEL_DIR}/include/ftlpu/*.hpp")
set_source_files_properties(moe_tile_program.cpp native_projection.cpp csa2_program.cpp
    ../tests/native_matmul_test.cpp ../tests/native_projection_parity_test.cpp PROPERTIES OBJECT_DEPENDS
    "${FTLPU_GENERATED_HARDWARE_CONFIG};${native_headers};${abi_headers}")
add_executable(native_matmul_test ../tests/native_matmul_test.cpp)
target_link_libraries(native_matmul_test PRIVATE ftlpu_native_codegen)
add_test(NAME native_matmul_test COMMAND $<TARGET_FILE:native_matmul_test>)

math(EXPR parity_rows "4 * ${tile_rows} * ${tile_lanes}")
if(FTLPU_HAS_NMX2_PROJECTION AND mem_rows GREATER_EQUAL parity_rows)
    add_executable(native_projection_parity_test ../tests/native_projection_parity_test.cpp)
    target_link_libraries(native_projection_parity_test PRIVATE ftlpu_native_codegen)
    add_test(NAME native_projection_parity_test COMMAND $<TARGET_FILE:native_projection_parity_test>)
    find_package(Python3 QUIET COMPONENTS Interpreter)
    if(Python3_Interpreter_FOUND)
        add_test(NAME native_projection_parity_device_test
            COMMAND ${Python3_EXECUTABLE} -B
                ${CMAKE_CURRENT_SOURCE_DIR}/../tests/native_projection_parity_device_test.py
                --generate $<TARGET_FILE:native_projection_parity_test>
                --runner $<TARGET_FILE:compiled_stage_file_runner>
                --exporter $<TARGET_FILE:ftlpu_icu_program_export>
                --target-config ${FTLPU_HARDWARE_CONFIG})
    endif()
endif()
