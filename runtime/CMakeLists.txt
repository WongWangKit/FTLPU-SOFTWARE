# Host-side Engram indexing is deliberately independent of CModel arithmetic.
add_executable(ftlpu_engram_hash examples/engram_hash.cpp)
target_include_directories(ftlpu_engram_hash PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
add_executable(engram_hash_test tests/runtime/engram_hash_test.cpp)
target_include_directories(engram_hash_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
add_test(NAME engram_hash_test COMMAND engram_hash_test)

# Isolated native-FU mapping test: intentionally does not depend on the legacy
# runtime codec while the compiler/runtime VXM ABI is being migrated.
add_executable(gdn_vector32_solve_test tests/runtime/gdn_vector32_solve_test.cpp)
target_include_directories(gdn_vector32_solve_test PRIVATE
    "${CMAKE_SOURCE_DIR}/compiler/include"
    "${FTLPU_GENERATED_INCLUDE_DIR}" "${FTLPU_CMODEL_DIR}/include")
add_test(NAME gdn_vector32_solve_test COMMAND gdn_vector32_solve_test
    "${CMAKE_CURRENT_BINARY_DIR}/gdn_vector32_solve_results")

if(FTLPU_EXPERIMENTAL_PAGE_HOLD)
    add_compile_definitions(FTLPU_EXPERIMENTAL_PAGE_HOLD=1)
endif()
add_library(ftlpu_cmodel_static STATIC
    src/cmodel/cmodel_static.cpp
    "${FTLPU_CMODEL_DIR}/src/mem/sram.cpp"
    "${FTLPU_CMODEL_DIR}/src/system/stream_topology_builder.cpp")
find_package(Threads REQUIRED)
target_link_libraries(ftlpu_cmodel_static PUBLIC Threads::Threads)

add_executable(gdn_vector32_solve_system_test tests/runtime/gdn_vector32_solve_system_test.cpp)
add_executable(gdn_native_chunkwise_test tests/runtime/gdn_native_chunkwise_test.cpp)
target_include_directories(gdn_native_chunkwise_test PRIVATE "${CMAKE_SOURCE_DIR}/compiler/include")
target_link_libraries(gdn_native_chunkwise_test PRIVATE ftlpu_software)
set_source_files_properties(tests/runtime/gdn_native_chunkwise_test.cpp PROPERTIES OBJECT_DEPENDS
    "${CMAKE_SOURCE_DIR}/compiler/include/ftlpu/compiler/Target/gdn_native_schedule.hpp")
set_source_files_properties(tests/runtime/gdn_vector32_solve_system_test.cpp PROPERTIES OBJECT_DEPENDS
    "${CMAKE_SOURCE_DIR}/compiler/include/ftlpu/compiler/Target/vector32_triangular_schedule.hpp;${CMAKE_SOURCE_DIR}/compiler/include/ftlpu/compiler/Target/vector32_triangular_solve.hpp")
target_include_directories(gdn_vector32_solve_system_test PRIVATE "${CMAKE_SOURCE_DIR}/compiler/include")
target_link_libraries(gdn_vector32_solve_system_test PRIVATE ftlpu_software)
add_test(NAME gdn_vector32_solve_system_test COMMAND gdn_vector32_solve_system_test
    "${CMAKE_CURRENT_BINARY_DIR}/gdn_vector32_solve_system_results")
add_test(NAME gdn_vector32_solve_packed_system_test COMMAND gdn_vector32_solve_system_test
    "${CMAKE_CURRENT_BINARY_DIR}/gdn_vector32_solve_packed_results" --packed-coefficients)

file(GLOB_RECURSE FTLPU_CMODEL_PUBLIC_HEADERS CONFIGURE_DEPENDS
    "${FTLPU_CMODEL_DIR}/include/ftlpu/*.hpp")
file(GLOB_RECURSE FTLPU_RUNTIME_PUBLIC_HEADERS CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/include/ftlpu/*.hpp")
set_source_files_properties(${FTLPU_CMODEL_PUBLIC_HEADERS}
    PROPERTIES HEADER_FILE_ONLY TRUE)
target_sources(ftlpu_cmodel_static PRIVATE ${FTLPU_CMODEL_PUBLIC_HEADERS})

# Ninja cannot reliably parse localized MSVC /showIncludes output. Keep an
# explicit dependency edge so every CModel ABI change rebuilds its consumers.
set(FTLPU_CMODEL_CONSUMER_SOURCES
    src/cmodel/cmodel_static.cpp
    "${FTLPU_CMODEL_DIR}/src/mem/sram.cpp"
    "${FTLPU_CMODEL_DIR}/src/system/stream_topology_builder.cpp"
    src/runtime/binary.cpp
    src/runtime/c2c_weight_pager.cpp
    src/runtime/cmodel_runtime.cpp
    src/runtime/csa2_program.cpp
    src/runtime/macro_queue_link.cpp
    src/runtime/icu_program.cpp
    src/runtime/sxm_command.cpp
    src/runtime/issue_inspector.cpp
    src/runtime/imem_capacity.cpp
    src/runtime/macro_bitstream.cpp
    src/runtime/model_package.cpp
    src/runtime/model_session.cpp
    src/runtime/model_session_table_input.cpp
    src/runtime/row_table_input.cpp
    src/runtime/moe_router.cpp
    src/runtime/moe_tile_execution.cpp
    src/runtime/performance.cpp
    src/runtime/runtime_execution_trace.cpp
    src/runtime/schedule_trace.cpp
    src/runtime/session_memory_planner.cpp
    src/runtime/weight_page_builder.cpp
    src/runtime/weight_prefetch_plan.cpp
    examples/moe_tile_runner.cpp
    examples/moe_ffn_demo.cpp
    tests/runtime/routing_runtime_test.cpp
    tests/runtime/csa2_indexer_radix_test.cpp
    tests/runtime/csa2_radix_select_test.cpp
    tests/runtime/resident_stage_pair_runner.cpp
    tests/runtime/planar_ddr_link_test.cpp
    examples/binary_inspect.cpp
    examples/binary_repack.cpp
    examples/icu_program_export.cpp
    examples/pack_model_weights.cpp
    tests/runtime/command_mxm_column_binary_test.cpp
    tests/runtime/packed_fp4_weight_file_runner.cpp
    tests/runtime/command_vxm_binary_runtime_test.cpp
    tests/runtime/sxm_binary_roundtrip_test.cpp
    tests/runtime/vxm_sequential_binary_test.cpp
    tests/runtime/issue_inspector_test.cpp
    tests/runtime/macro_queue_link_test.cpp
    tests/runtime/raw_macro_cli_replay_test.cpp
    tests/runtime/compiled_sxm_command_runtime_test.cpp
    tests/runtime/compiled_queue_program_runtime_test.cpp
    tests/runtime/compiled_stage_file_runner.cpp
    tests/runtime/indexed_weight_file_runner.cpp
    tests/runtime/expert_row_io_test.cpp

    tests/runtime/program_load_runtime_test.cpp
    tests/runtime/compiled_smollm2_135m_ffn_runtime_test.cpp
    tests/runtime/compiled_qwen_real_ffn_runtime_test.cpp
    tests/runtime/compiled_qwen_real_decoder_layer_runtime_test.cpp
    tests/runtime/compiled_smollm2_lm_head_runtime_test.cpp
    tests/runtime/compiled_smollm2_attention_runtime_test.cpp
    tests/runtime/compiled_smollm2_decoder_layer_runtime_test.cpp
    tests/runtime/hf_decoder_layer_model_session_test.cpp
    tests/runtime/hf_two_decoder_layers_model_session_test.cpp
    tests/runtime/hf_model_boundaries_package_test.cpp
    tests/runtime/hf_model_boundaries_session_test.cpp
    tests/runtime/smollm2_full_prefill_lm_head_e2e_test.cpp
    tests/runtime/host_lm_head_test.cpp
    tests/runtime/model_package_roundtrip_test.cpp
    tests/runtime/kv_cache_page_planner_test.cpp
    tests/runtime/model_session_embedding_test.cpp
    tests/runtime/resident_weight_planner_test.cpp
    tests/runtime/c2c_weight_ping_pong_test.cpp
    tests/runtime/runtime_common_barrier_test.cpp
    tests/runtime/weight_page_planner_test.cpp
    tests/runtime/model_session_c2c_weight_pages_test.cpp
    tests/runtime/model_session_c2c_io_test.cpp
    tests/runtime/model_session_host_override_test.cpp
    tests/runtime/model_session_executable_c2c_weight_test.cpp
    tests/runtime/weight_page_builder_test.cpp
    tests/runtime/qwen_weight_page_builder_test.cpp
    tests/runtime/mem_execution_trace_test.cpp)
set_source_files_properties(${FTLPU_CMODEL_CONSUMER_SOURCES}
    PROPERTIES OBJECT_DEPENDS
        "${FTLPU_GENERATED_HARDWARE_CONFIG};${FTLPU_CMODEL_PUBLIC_HEADERS};${FTLPU_RUNTIME_PUBLIC_HEADERS}")

target_include_directories(ftlpu_cmodel_static
    PUBLIC
        include
        "${FTLPU_GENERATED_INCLUDE_DIR}"
        "${FTLPU_CMODEL_DIR}/include")

add_library(ftlpu_software
    src/runtime/binary.cpp
    src/runtime/c2c_weight_pager.cpp
    src/runtime/cmodel_runtime.cpp
    src/runtime/macro_queue_link.cpp
    src/runtime/icu_program.cpp
    src/runtime/sxm_command.cpp
    src/runtime/issue_inspector.cpp
    src/runtime/imem_capacity.cpp
    src/runtime/macro_bitstream.cpp
    src/runtime/model_package.cpp
    src/runtime/model_session.cpp
    src/runtime/model_session_table_input.cpp
    src/runtime/row_table_input.cpp
    src/runtime/moe_router.cpp
    src/runtime/moe_tile_execution.cpp
    src/runtime/performance.cpp
    src/runtime/runtime_execution_trace.cpp
    src/runtime/schedule_trace.cpp
    src/runtime/session_memory_planner.cpp
    src/runtime/weight_page_builder.cpp
    src/runtime/weight_prefetch_plan.cpp)

if(EXISTS "${FTLPU_CMODEL_DIR}/include/ftlpu/mxm/native_instruction.hpp"
    AND EXISTS "${FTLPU_CMODEL_DIR}/include/ftlpu/sxm/native_packet.hpp"
    AND tile_rows GREATER 0 AND tile_lanes GREATER 0 AND lane_bytes EQUAL 1
    AND mem_slices GREATER_EQUAL 34)
    # Standalone MXM uses the target's full physical row. The fused FFN
    # and MoE layouts still reserve slices through 51 on a 32-byte target.
    set(FTLPU_HAS_NMX2_PROJECTION ON PARENT_SCOPE)
    if(tile_rows EQUAL 4 AND tile_lanes EQUAL 8 AND mem_slices GREATER_EQUAL 52)
        set(FTLPU_HAS_NMX2_FFN ON PARENT_SCOPE)
    endif()
endif()

if(FTLPU_HAS_CSA2_RADIX)
    target_sources(ftlpu_software PRIVATE src/runtime/csa2_program.cpp)
endif()

if(MSVC)
    # MAX Release instantiates enough session and queue code to exceed
    # the standard COFF section limit (C1128).
    set_property(SOURCE src/runtime/model_session.cpp APPEND PROPERTY COMPILE_OPTIONS /bigobj)
endif()

if(FTLPU_ENABLE_ADDRESS_SANITIZER AND MSVC)
    target_compile_options(ftlpu_software PRIVATE /fsanitize=address)
    target_compile_definitions(ftlpu_software PRIVATE
        _DISABLE_VECTOR_ANNOTATION
        _DISABLE_STRING_ANNOTATION
        _DISABLE_OPTIONAL_ANNOTATION)
endif()

target_include_directories(ftlpu_software
    PUBLIC
        include)

target_link_libraries(ftlpu_software
    PUBLIC
        ftlpu_cmodel_static)

add_executable(ftlpu_binary_inspect examples/binary_inspect.cpp)
target_link_libraries(ftlpu_binary_inspect PRIVATE ftlpu_software)
add_executable(ftlpu_compare_compute_issues examples/compare_compute_issues.cpp)
target_link_libraries(ftlpu_compare_compute_issues PRIVATE ftlpu_software)

add_executable(macro_frontend_fetch_sweep examples/macro_frontend_fetch_sweep.cpp)
target_link_libraries(macro_frontend_fetch_sweep PRIVATE ftlpu_software)

add_executable(ftlpu_icu_program_export examples/icu_program_export.cpp)
target_link_libraries(ftlpu_icu_program_export PRIVATE ftlpu_software)

add_executable(ftlpu_binary_repack examples/binary_repack.cpp)
target_link_libraries(ftlpu_binary_repack PRIVATE ftlpu_software)

add_executable(runtime_common_barrier_test tests/runtime/runtime_common_barrier_test.cpp)
target_link_libraries(runtime_common_barrier_test PRIVATE ftlpu_software)
add_test(NAME runtime_common_barrier_test COMMAND $<TARGET_FILE:runtime_common_barrier_test>)

add_executable(common_overlap_link_test tests/runtime/common_overlap_link_test.cpp)
target_link_libraries(common_overlap_link_test PRIVATE ftlpu_software)

add_executable(weight_ddr_layout_test tests/runtime/weight_ddr_layout_test.cpp)
target_link_libraries(weight_ddr_layout_test PRIVATE ftlpu_software)
add_test(NAME weight_ddr_layout_test COMMAND $<TARGET_FILE:weight_ddr_layout_test>)

add_executable(binary_barrier_test tests/runtime/binary_barrier_test.cpp)
target_link_libraries(binary_barrier_test PRIVATE ftlpu_software)
add_test(NAME binary_barrier_test COMMAND $<TARGET_FILE:binary_barrier_test>)

if(FTLPU_EXPERIMENTAL_VXM_COLUMNS)
    add_executable(nvx3_overlap_test tests/runtime/nvx3_overlap_test.cpp)
    target_link_libraries(nvx3_overlap_test PRIVATE ftlpu_software)
    add_test(NAME nvx3_overlap_test COMMAND $<TARGET_FILE:nvx3_overlap_test>)
endif()

add_executable(resident_column_map_test tests/runtime/resident_column_map_test.cpp)
target_link_libraries(resident_column_map_test PRIVATE ftlpu_software)
add_test(NAME resident_column_map_test COMMAND $<TARGET_FILE:resident_column_map_test>)

add_executable(native_compute_image_test tests/runtime/native_compute_image_test.cpp)
target_link_libraries(native_compute_image_test PRIVATE ftlpu_software)
add_test(NAME native_compute_image_test COMMAND $<TARGET_FILE:native_compute_image_test>)

add_executable(sxm_macro_bitstream_test tests/runtime/sxm_macro_bitstream_test.cpp)
target_link_libraries(sxm_macro_bitstream_test PRIVATE ftlpu_software)
add_test(NAME sxm_macro_bitstream_test COMMAND $<TARGET_FILE:sxm_macro_bitstream_test>)

add_executable(macro_bitstream_test
    tests/runtime/macro_bitstream_test.cpp)
target_link_libraries(macro_bitstream_test PRIVATE ftlpu_software)
add_test(NAME macro_bitstream_test COMMAND $<TARGET_FILE:macro_bitstream_test>)

add_executable(macro_queue_link_test
    tests/runtime/macro_queue_link_test.cpp)
target_link_libraries(macro_queue_link_test PRIVATE ftlpu_software)
add_test(NAME macro_queue_link_test COMMAND $<TARGET_FILE:macro_queue_link_test>)

add_executable(raw_macro_cli_replay_test tests/runtime/raw_macro_cli_replay_test.cpp)
target_link_libraries(raw_macro_cli_replay_test PRIVATE ftlpu_software)

add_executable(schedule_trace_weight_page_test
    tests/runtime/schedule_trace_weight_page_test.cpp)
target_link_libraries(schedule_trace_weight_page_test PRIVATE ftlpu_software)
add_test(
    NAME schedule_trace_weight_page_test
    COMMAND $<TARGET_FILE:schedule_trace_weight_page_test>)

add_executable(model_session_executable_c2c_weight_test
    tests/runtime/model_session_executable_c2c_weight_test.cpp)
target_link_libraries(model_session_executable_c2c_weight_test
    PRIVATE ftlpu_software)
add_test(
    NAME model_session_executable_c2c_weight_test
    COMMAND $<TARGET_FILE:model_session_executable_c2c_weight_test>)

add_executable(runtime_page_ready_sync_test
    tests/runtime/runtime_page_ready_sync_test.cpp)
target_link_libraries(runtime_page_ready_sync_test PRIVATE ftlpu_software)
add_test(
    NAME runtime_page_ready_sync_test
    COMMAND $<TARGET_FILE:runtime_page_ready_sync_test>)

add_executable(qwen3_moe_router_test
    tests/runtime/qwen3_moe_router_test.cpp)
target_link_libraries(qwen3_moe_router_test PRIVATE ftlpu_software)
add_test(
    NAME qwen3_moe_router_test
    COMMAND $<TARGET_FILE:qwen3_moe_router_test>)

add_executable(mem_execution_trace_test
    tests/runtime/mem_execution_trace_test.cpp)
target_link_libraries(mem_execution_trace_test PRIVATE ftlpu_software)
add_test(
    NAME mem_execution_trace_test
    COMMAND $<TARGET_FILE:mem_execution_trace_test>
        ${CMAKE_CURRENT_BINARY_DIR}/test-output/mem-execution-trace.csv)

add_executable(program_load_runtime_test tests/runtime/program_load_runtime_test.cpp)
target_link_libraries(program_load_runtime_test PRIVATE ftlpu_software)
add_test(NAME program_load_runtime_test COMMAND $<TARGET_FILE:program_load_runtime_test>)

add_executable(ftlpu_pack_model_weights
    examples/pack_model_weights.cpp)
set_target_properties(ftlpu_pack_model_weights PROPERTIES
    OUTPUT_NAME "ftlpu-pack-model-weights")
target_link_libraries(ftlpu_pack_model_weights PRIVATE ftlpu_software)

add_executable(command_vxm_binary_runtime_test
    tests/runtime/command_vxm_binary_runtime_test.cpp)

target_link_libraries(command_vxm_binary_runtime_test PRIVATE ftlpu_software)

add_executable(command_mxm_column_binary_test
    tests/runtime/command_mxm_column_binary_test.cpp)
add_executable(packed_fp4_weight_file_runner tests/runtime/packed_fp4_weight_file_runner.cpp)
target_link_libraries(packed_fp4_weight_file_runner PRIVATE ftlpu_software)
target_include_directories(packed_fp4_weight_file_runner PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../compiler/include)

target_link_libraries(command_mxm_column_binary_test PRIVATE ftlpu_software)

add_executable(command_bf16_binary_test
    tests/runtime/command_bf16_binary_test.cpp)

target_link_libraries(command_bf16_binary_test PRIVATE ftlpu_software)

add_executable(command_cmodel_compat_binary_test
    tests/runtime/command_cmodel_compat_binary_test.cpp)
target_link_libraries(command_cmodel_compat_binary_test
    PRIVATE ftlpu_software)
add_executable(sxm_binary_roundtrip_test
    tests/runtime/sxm_binary_roundtrip_test.cpp)

target_link_libraries(sxm_binary_roundtrip_test PRIVATE ftlpu_software)
add_test(
    NAME sxm_binary_roundtrip_test
    COMMAND $<TARGET_FILE:sxm_binary_roundtrip_test>
        ${CMAKE_CURRENT_BINARY_DIR}/test-output/sxm-v16.ftlpu)

add_executable(vxm_sequential_binary_test
    tests/runtime/vxm_sequential_binary_test.cpp)
target_link_libraries(vxm_sequential_binary_test PRIVATE ftlpu_software)
add_test(
    NAME vxm_sequential_binary_test
    COMMAND $<TARGET_FILE:vxm_sequential_binary_test>
        ${CMAKE_CURRENT_BINARY_DIR}/test-output/vxm-stream-nd.ftlpu)


add_executable(issue_inspector_test
    tests/runtime/issue_inspector_test.cpp)
target_link_libraries(issue_inspector_test PRIVATE ftlpu_software)
add_test(
    NAME issue_inspector_test
    COMMAND $<TARGET_FILE:issue_inspector_test>)

add_executable(icu_program_test
    tests/runtime/icu_program_test.cpp)
target_link_libraries(icu_program_test PRIVATE ftlpu_software)
add_test(
    NAME icu_program_test
    COMMAND $<TARGET_FILE:icu_program_test>)

add_executable(imem_capacity_test
    tests/runtime/imem_capacity_test.cpp)
target_link_libraries(imem_capacity_test PRIVATE ftlpu_software)
add_test(
    NAME imem_capacity_test
    COMMAND $<TARGET_FILE:imem_capacity_test>)

add_executable(model_package_roundtrip_test
    tests/runtime/model_package_roundtrip_test.cpp)

target_link_libraries(model_package_roundtrip_test PRIVATE ftlpu_software)
add_test(
    NAME model_package_roundtrip_test
    COMMAND $<TARGET_FILE:model_package_roundtrip_test>
        ${CMAKE_CURRENT_BINARY_DIR}/test-output/roundtrip.ftlpum)

add_executable(kv_cache_page_planner_test
    tests/runtime/kv_cache_page_planner_test.cpp)
target_link_libraries(kv_cache_page_planner_test PRIVATE ftlpu_software)
add_test(
    NAME kv_cache_page_planner_test
    COMMAND $<TARGET_FILE:kv_cache_page_planner_test>)

add_executable(model_session_embedding_test
    tests/runtime/model_session_embedding_test.cpp)
target_link_libraries(model_session_embedding_test PRIVATE ftlpu_software)
add_test(
    NAME model_session_embedding_test
    COMMAND $<TARGET_FILE:model_session_embedding_test>)

add_executable(host_lm_head_test
    tests/runtime/host_lm_head_test.cpp)
target_link_libraries(host_lm_head_test PRIVATE ftlpu_software)
add_test(
    NAME host_lm_head_test
    COMMAND $<TARGET_FILE:host_lm_head_test>)

add_executable(resident_weight_planner_test
    tests/runtime/resident_weight_planner_test.cpp)
target_link_libraries(resident_weight_planner_test PRIVATE ftlpu_software)
add_test(
    NAME resident_weight_planner_test
    COMMAND $<TARGET_FILE:resident_weight_planner_test>)

add_executable(c2c_weight_ping_pong_test
    tests/runtime/c2c_weight_ping_pong_test.cpp)
target_link_libraries(c2c_weight_ping_pong_test PRIVATE ftlpu_software)
if(MSVC)
    # These tests instantiate complete C2C systems on the stack.
    target_link_options(c2c_weight_ping_pong_test PRIVATE /STACK:67108864)
endif()
add_test(
    NAME c2c_weight_ping_pong_test
    COMMAND $<TARGET_FILE:c2c_weight_ping_pong_test>)

add_executable(c2c_weight_page_package_roundtrip_test
    tests/runtime/c2c_weight_page_package_roundtrip_test.cpp)
target_link_libraries(c2c_weight_page_package_roundtrip_test
    PRIVATE ftlpu_software)

add_executable(weight_page_planner_test
    tests/runtime/weight_page_planner_test.cpp)
target_link_libraries(weight_page_planner_test PRIVATE ftlpu_software)
add_test(
    NAME weight_page_planner_test
    COMMAND $<TARGET_FILE:weight_page_planner_test>)

add_executable(model_session_c2c_weight_pages_test
    tests/runtime/model_session_c2c_weight_pages_test.cpp)
target_link_libraries(model_session_c2c_weight_pages_test
    PRIVATE ftlpu_software)
add_test(
    NAME model_session_c2c_weight_pages_test
    COMMAND $<TARGET_FILE:model_session_c2c_weight_pages_test>)

add_executable(model_session_c2c_io_test
    tests/runtime/model_session_c2c_io_test.cpp)
target_link_libraries(model_session_c2c_io_test PRIVATE ftlpu_software)
add_test(
    NAME model_session_c2c_io_test
    COMMAND $<TARGET_FILE:model_session_c2c_io_test>)
add_test(NAME model_session_dual_state_test
    COMMAND $<TARGET_FILE:model_session_c2c_io_test> --dual-state)
set_tests_properties(model_session_dual_state_test PROPERTIES
    ENVIRONMENT "FTLPU_SESSION_VALIDATE_FP16=1")
add_test(NAME model_session_c2c_high_bandwidth_readback_test
    COMMAND $<TARGET_FILE:model_session_c2c_io_test> --high-bandwidth)

add_executable(model_session_host_override_test
    tests/runtime/model_session_host_override_test.cpp)
target_link_libraries(model_session_host_override_test PRIVATE ftlpu_software)
add_test(
    NAME model_session_host_override_test
    COMMAND $<TARGET_FILE:model_session_host_override_test>)

add_executable(weight_page_builder_test
    tests/runtime/weight_page_builder_test.cpp)
target_link_libraries(weight_page_builder_test PRIVATE ftlpu_software)
add_test(NAME partial_rope_bias_test
    COMMAND $<TARGET_FILE:weight_page_builder_test> --partial-rope-bias)
add_test(
    NAME weight_page_builder_test
    COMMAND $<TARGET_FILE:weight_page_builder_test>)
add_test(
    NAME weight_page_builder_target_tail_test
    COMMAND $<TARGET_FILE:weight_page_builder_test> --paged-output-tail)

add_test(NAME dense_split_down_weight_page_test
    COMMAND $<TARGET_FILE:weight_page_builder_test> --dense-split-down)

add_executable(qwen_weight_page_builder_test
    tests/runtime/qwen_weight_page_builder_test.cpp)
target_link_libraries(qwen_weight_page_builder_test PRIVATE ftlpu_software)
add_test(
    NAME qwen_weight_page_builder_test
    COMMAND $<TARGET_FILE:qwen_weight_page_builder_test>)

add_executable(hf_model_boundaries_package_test
    tests/runtime/hf_model_boundaries_package_test.cpp)
target_link_libraries(hf_model_boundaries_package_test PRIVATE ftlpu_software)
add_executable(hf_model_boundaries_session_test
    tests/runtime/hf_model_boundaries_session_test.cpp)
target_link_libraries(hf_model_boundaries_session_test PRIVATE ftlpu_software)

add_executable(smollm2_full_prefill_lm_head_e2e_test
    tests/runtime/smollm2_full_prefill_lm_head_e2e_test.cpp)
target_link_libraries(smollm2_full_prefill_lm_head_e2e_test
    PRIVATE ftlpu_software)

add_executable(compiled_sxm_command_runtime_test
    tests/runtime/compiled_sxm_command_runtime_test.cpp)

target_link_libraries(compiled_sxm_command_runtime_test PRIVATE ftlpu_software)

add_executable(compiled_queue_program_runtime_test
    tests/runtime/compiled_queue_program_runtime_test.cpp)

target_link_libraries(compiled_queue_program_runtime_test PRIVATE ftlpu_software)

add_executable(compiled_depthwise_conv1d_runtime_test
    tests/runtime/compiled_depthwise_conv1d_runtime_test.cpp)
target_link_libraries(compiled_depthwise_conv1d_runtime_test
    PRIVATE ftlpu_software)

add_executable(compiled_gated_delta_rule_runtime_test
    tests/runtime/compiled_gated_delta_rule_runtime_test.cpp)
target_link_libraries(compiled_gated_delta_rule_runtime_test
    PRIVATE ftlpu_software)

add_executable(fp32_quad_planar_binding_test
    tests/runtime/fp32_quad_planar_binding_test.cpp)
target_link_libraries(fp32_quad_planar_binding_test PRIVATE ftlpu_software)
add_test(
    NAME fp32_quad_planar_binding_test
    COMMAND $<TARGET_FILE:fp32_quad_planar_binding_test>)

add_executable(fp16_pair_planar_binding_test
    tests/runtime/fp16_pair_planar_binding_test.cpp)
target_link_libraries(fp16_pair_planar_binding_test PRIVATE ftlpu_software)
add_test(
    NAME fp16_pair_planar_binding_test
    COMMAND $<TARGET_FILE:fp16_pair_planar_binding_test>)

add_executable(compiled_smollm2_135m_ffn_runtime_test
    tests/runtime/compiled_smollm2_135m_ffn_runtime_test.cpp)

target_link_libraries(compiled_smollm2_135m_ffn_runtime_test PRIVATE ftlpu_software)

add_executable(compiled_vxm_sr_ffn_runtime_test
    tests/runtime/compiled_smollm2_135m_ffn_runtime_test.cpp)
target_compile_definitions(compiled_vxm_sr_ffn_runtime_test PRIVATE
    FTLPU_TEST_SEQUENCE_LENGTH=32
    FTLPU_TEST_HIDDEN_SIZE=64
    FTLPU_TEST_INTERMEDIATE_SIZE=128
    FTLPU_TEST_SR_SWISH_CHECKPOINT=1
    FTLPU_TEST_MODEL_NAME="VXM-SR-FFN")
target_link_libraries(compiled_vxm_sr_ffn_runtime_test PRIVATE ftlpu_software)

add_executable(compiled_qwen2_5_1_5b_ffn_seq32_runtime_test
    tests/runtime/compiled_smollm2_135m_ffn_runtime_test.cpp)
target_compile_definitions(compiled_qwen2_5_1_5b_ffn_seq32_runtime_test
    PRIVATE
    FTLPU_TEST_SEQUENCE_LENGTH=32
    FTLPU_TEST_HIDDEN_SIZE=1536
    FTLPU_TEST_INTERMEDIATE_SIZE=8960
    FTLPU_TEST_MODEL_NAME="Qwen2.5-1.5B-seq32")
target_link_libraries(compiled_qwen2_5_1_5b_ffn_seq32_runtime_test
    PRIVATE ftlpu_software)

add_executable(compiled_qwen3_moe_expert_ffn_seq32_runtime_test
    tests/runtime/compiled_smollm2_135m_ffn_runtime_test.cpp)
target_compile_definitions(compiled_qwen3_moe_expert_ffn_seq32_runtime_test
    PRIVATE
    FTLPU_TEST_SEQUENCE_LENGTH=32
    FTLPU_TEST_HIDDEN_SIZE=2048
    FTLPU_TEST_INTERMEDIATE_SIZE=768
    FTLPU_TEST_MODEL_NAME="Qwen3-30B-A3B-expert-seq32")
target_link_libraries(compiled_qwen3_moe_expert_ffn_seq32_runtime_test
    PRIVATE ftlpu_software)

add_executable(compiled_qwen_real_ffn_runtime_test
    tests/runtime/compiled_qwen_real_ffn_runtime_test.cpp)
target_link_libraries(compiled_qwen_real_ffn_runtime_test
    PRIVATE ftlpu_software)

add_executable(compiled_qwen_real_decoder_layer_runtime_test
    tests/runtime/compiled_qwen_real_decoder_layer_runtime_test.cpp)
target_link_libraries(compiled_qwen_real_decoder_layer_runtime_test
    PRIVATE ftlpu_software)

add_executable(compiled_smollm2_lm_head_runtime_test
    tests/runtime/compiled_smollm2_lm_head_runtime_test.cpp)

target_link_libraries(compiled_smollm2_lm_head_runtime_test
    PRIVATE ftlpu_software)

add_executable(compiled_smollm2_135m_ffn_seq128_runtime_test
    tests/runtime/compiled_smollm2_135m_ffn_runtime_test.cpp)

target_compile_definitions(compiled_smollm2_135m_ffn_seq128_runtime_test
    PRIVATE FTLPU_TEST_SEQUENCE_LENGTH=128)
target_link_libraries(compiled_smollm2_135m_ffn_seq128_runtime_test PRIVATE ftlpu_software)

add_executable(compiled_smollm2_attention_runtime_test
    tests/runtime/compiled_smollm2_attention_runtime_test.cpp)

target_link_libraries(compiled_smollm2_attention_runtime_test PRIVATE ftlpu_software)

add_executable(compiled_smollm2_decoder_layer_runtime_test
    tests/runtime/compiled_smollm2_decoder_layer_runtime_test.cpp)

target_link_libraries(compiled_smollm2_decoder_layer_runtime_test
    PRIVATE ftlpu_software)

# Compare a real Macro paging run against the CPU-checked native decoder.
# The optional second input selects Raw computation only for ModelSession.
add_executable(compiled_smollm2_common_barrier_decoder_test
    tests/runtime/compiled_smollm2_decoder_layer_runtime_test.cpp)
target_compile_definitions(compiled_smollm2_common_barrier_decoder_test PRIVATE
    FTLPU_TEST_SEQUENCE_LENGTH=32
    FTLPU_TEST_DYNAMIC_C2C_WEIGHT_PAGES=1)
target_link_libraries(compiled_smollm2_common_barrier_decoder_test PRIVATE ftlpu_software)

add_executable(compiled_smollm2_common_barrier_seq128_decoder_test
    tests/runtime/compiled_smollm2_decoder_layer_runtime_test.cpp)
target_compile_definitions(compiled_smollm2_common_barrier_seq128_decoder_test PRIVATE
    FTLPU_TEST_SEQUENCE_LENGTH=128 FTLPU_TEST_DYNAMIC_C2C_WEIGHT_PAGES=1)
target_link_libraries(compiled_smollm2_common_barrier_seq128_decoder_test PRIVATE ftlpu_software)

add_executable(compiled_qwen2_5_1_5b_decoder_layer_seq32_runtime_test
    tests/runtime/compiled_smollm2_decoder_layer_runtime_test.cpp)
target_compile_definitions(
    compiled_qwen2_5_1_5b_decoder_layer_seq32_runtime_test PRIVATE
    FTLPU_TEST_SEQUENCE_LENGTH=32
    FTLPU_TEST_HIDDEN_SIZE=1536
    FTLPU_TEST_INTERMEDIATE_SIZE=8960
    FTLPU_TEST_QUERY_HEADS=12
    FTLPU_TEST_KV_HEADS=2
    FTLPU_TEST_HEAD_DIM=128
    FTLPU_TEST_RMS_EPSILON=1.0e-6f
    FTLPU_TEST_ROPE_THETA=1000000.0f
    FTLPU_TEST_MODEL_NAME="Qwen2.5-1.5B-seq32"
    FTLPU_TEST_DYNAMIC_C2C_WEIGHT_PAGES=1)
target_link_libraries(
    compiled_qwen2_5_1_5b_decoder_layer_seq32_runtime_test
    PRIVATE ftlpu_software)

add_executable(compiled_qwen2_5_1_5b_decoder_layer_seq64_runtime_test
    tests/runtime/compiled_smollm2_decoder_layer_runtime_test.cpp)
target_compile_definitions(
    compiled_qwen2_5_1_5b_decoder_layer_seq64_runtime_test PRIVATE
    FTLPU_TEST_SEQUENCE_LENGTH=64
    FTLPU_TEST_HIDDEN_SIZE=1536
    FTLPU_TEST_INTERMEDIATE_SIZE=8960
    FTLPU_TEST_QUERY_HEADS=12
    FTLPU_TEST_KV_HEADS=2
    FTLPU_TEST_HEAD_DIM=128
    FTLPU_TEST_RMS_EPSILON=1.0e-6f
    FTLPU_TEST_ROPE_THETA=1000000.0f
    FTLPU_TEST_MODEL_NAME="Qwen2.5-1.5B-seq64"
    FTLPU_TEST_DYNAMIC_C2C_WEIGHT_PAGES=1)
target_link_libraries(
    compiled_qwen2_5_1_5b_decoder_layer_seq64_runtime_test
    PRIVATE ftlpu_software)
if(MSVC)
    target_link_options(
        compiled_qwen2_5_1_5b_decoder_layer_seq64_runtime_test
        PRIVATE /STACK:67108864)
endif()

add_executable(compiled_qwen3_0_6b_decoder_layer_seq32_runtime_test
    tests/runtime/compiled_qwen3_0_6b_decoder_layer_runtime_test.cpp)
target_link_libraries(
    compiled_qwen3_0_6b_decoder_layer_seq32_runtime_test
    PRIVATE ftlpu_software)

add_custom_target(qwen3_0_6b_decoder_layer_seq32_prefill_cmodel_test
    COMMAND
        $<TARGET_FILE:compiled_qwen3_0_6b_decoder_layer_seq32_runtime_test>
        ${CMAKE_BINARY_DIR}/compiler/ftlpu_lower/qwen3_0_6b_decoder_layer_prefill/decoder_layer.ftlpu
    DEPENDS
        qwen3_0_6b_decoder_layer_prefill_pipeline
        compiled_qwen3_0_6b_decoder_layer_seq32_runtime_test
    USES_TERMINAL)

add_executable(hf_decoder_layer_model_session_test
    tests/runtime/hf_decoder_layer_model_session_test.cpp)

target_link_libraries(hf_decoder_layer_model_session_test
    PRIVATE ftlpu_software)

add_executable(hf_two_decoder_layers_model_session_test
    tests/runtime/hf_two_decoder_layers_model_session_test.cpp)

target_link_libraries(hf_two_decoder_layers_model_session_test
    PRIVATE ftlpu_software)

add_executable(hf_decoder_stack_checkpoint_test
    tests/runtime/hf_decoder_stack_checkpoint_test.cpp)

target_link_libraries(hf_decoder_stack_checkpoint_test
    PRIVATE ftlpu_software)

add_executable(compiled_stage_file_runner tests/runtime/compiled_stage_file_runner.cpp)
add_executable(resident_stage_pair_runner tests/runtime/resident_stage_pair_runner.cpp)
target_link_libraries(resident_stage_pair_runner PRIVATE ftlpu_software)
add_executable(planar_ddr_link_test tests/runtime/planar_ddr_link_test.cpp)
target_link_libraries(planar_ddr_link_test PRIVATE ftlpu_software)
add_test(NAME planar_ddr_word_order COMMAND planar_ddr_link_test --word-order)
add_executable(model_session_row_table_test tests/runtime/model_session_row_table_test.cpp)
target_link_libraries(model_session_row_table_test PRIVATE ftlpu_software)
add_test(NAME model_session_row_table_test COMMAND model_session_row_table_test)
add_executable(row_table_compiled_binding_test tests/runtime/row_table_compiled_binding_test.cpp)
target_link_libraries(row_table_compiled_binding_test PRIVATE ftlpu_software)
target_link_libraries(compiled_stage_file_runner PRIVATE ftlpu_software)
add_executable(compiled_batch_file_runner tests/runtime/compiled_batch_file_runner.cpp)
target_link_libraries(compiled_batch_file_runner PRIVATE ftlpu_software)
add_executable(indexed_weight_file_runner tests/runtime/indexed_weight_file_runner.cpp)
target_link_libraries(indexed_weight_file_runner PRIVATE ftlpu_software)
add_executable(indexed_attention_file_runner tests/runtime/indexed_attention_file_runner.cpp)
target_link_libraries(indexed_attention_file_runner PRIVATE ftlpu_software)
add_executable(indexed_row_addresses_test tests/runtime/indexed_row_addresses_test.cpp)
target_link_libraries(indexed_row_addresses_test PRIVATE ftlpu_software)
add_test(NAME indexed_row_addresses_test COMMAND indexed_row_addresses_test)
add_executable(compiled_program_link_check tests/runtime/compiled_stage_file_runner.cpp)
target_link_libraries(compiled_program_link_check PRIVATE ftlpu_software)
target_compile_definitions(compiled_program_link_check PRIVATE FTLPU_FILE_RUNNER_LINK_CHECK=1)

add_executable(binary_queue_control_test tests/runtime/binary_queue_control_test.cpp)
target_link_libraries(binary_queue_control_test PRIVATE ftlpu_software)
add_test(NAME binary_queue_control_test COMMAND $<TARGET_FILE:binary_queue_control_test>)

set_property(SOURCE tests/runtime/routing_runtime_test.cpp examples/moe_ffn_demo.cpp
    APPEND PROPERTY OBJECT_DEPENDS "${CMAKE_SOURCE_DIR}/compiler/include/ftlpu/compiler/Native/moe_tile_program.hpp")
add_executable(routing_runtime_test tests/runtime/routing_runtime_test.cpp)
if(tile_rows EQUAL 4 AND tile_lanes EQUAL 8 AND mem_slices GREATER_EQUAL 52 AND
   mem_banks GREATER_EQUAL 2 AND mem_rows GREATER_EQUAL 816 AND
   EXISTS "${FTLPU_CMODEL_DIR}/include/ftlpu/sxm/native_packet.hpp")
    add_executable(native_score_transpose_test tests/runtime/native_score_transpose_test.cpp)
    target_link_libraries(native_score_transpose_test PRIVATE ftlpu_software)
    add_test(NAME native_score_transpose_test COMMAND native_score_transpose_test)
endif()
add_executable(routing_select_file_runner tests/runtime/routing_select_file_runner.cpp)
target_link_libraries(routing_select_file_runner PRIVATE ftlpu_software)
target_link_libraries(routing_runtime_test PRIVATE ftlpu_native_codegen)
add_test(NAME routing_runtime_test COMMAND routing_runtime_test)
add_executable(csa2_top512_test tests/runtime/csa2_top512_test.cpp)
target_link_libraries(csa2_top512_test PRIVATE ftlpu_software)
add_test(NAME csa2_top512_system_test COMMAND csa2_top512_test 64 random)
add_test(NAME csa2_top512_test COMMAND csa2_top512_test 513 ties --isolated-merge)
add_executable(csa2_vxm_top512_test tests/runtime/csa2_vxm_top512_test.cpp)
target_link_libraries(csa2_vxm_top512_test PRIVATE ftlpu_software)
add_test(NAME csa2_vxm_top512_test COMMAND csa2_vxm_top512_test 512 32 ties)
if(FTLPU_HAS_CSA2_RADIX)
    add_executable(csa2_radix_select_test tests/runtime/csa2_radix_select_test.cpp)
    target_link_libraries(csa2_radix_select_test PRIVATE ftlpu_native_codegen)
    add_test(NAME csa2_radix_select_compare COMMAND csa2_radix_select_test 4 compare 128)
    add_test(NAME csa2_radix_select_histogram COMMAND csa2_radix_select_test 8 histogram 128 uniform)
    add_test(NAME csa2_radix_select_signed_zero COMMAND csa2_radix_select_test 4 select 128 signed-zero)
    add_test(NAME csa2_radix_select_pack COMMAND csa2_radix_select_test 4 pack)
    add_test(NAME csa2_radix_select_compact_ties COMMAND csa2_radix_select_test 4 compact 1024 ties)
    add_test(NAME csa2_radix_select_device_bucket COMMAND csa2_radix_select_test 4 compact-device 1024 signed-zero verify)
    add_test(NAME csa2_radix_select_adjacent_bucket COMMAND csa2_radix_select_test 4 compact-adjacent 1024 signed-zero verify)
    add_test(NAME csa2_radix_select_deferred_bucket COMMAND csa2_radix_select_test 4 compact-adjacent 1024 random verify defer=16)
    add_test(NAME csa2_radix_select_deferred_signed_zero COMMAND csa2_radix_select_test 4 compact-adjacent 1024 signed-zero verify defer=512)
    add_test(NAME csa2_radix_select_mask_only COMMAND csa2_radix_select_test 4 compact-adjacent 1024 random verify defer=all)
    set_property(SOURCE tests/runtime/csa2_indexer_radix_test.cpp tests/runtime/csa2_radix_select_test.cpp
        APPEND PROPERTY OBJECT_DEPENDS "${CMAKE_SOURCE_DIR}/compiler/include/ftlpu/compiler/Native/radix_select_program.hpp;${CMAKE_SOURCE_DIR}/compiler/include/ftlpu/compiler/Native/resident_vector_program.hpp")
    add_executable(csa2_indexer_radix_test tests/runtime/csa2_indexer_radix_test.cpp)
    target_link_libraries(csa2_indexer_radix_test PRIVATE ftlpu_native_codegen)
    if(EXISTS "${FTLPU_CMODEL_DIR}/include/ftlpu/sxm/native_packet.hpp")
        add_test(NAME native_csa2_indexer_roundtrip COMMAND csa2_indexer_radix_test
            --indexer-roundtrip "${CMAKE_CURRENT_BINARY_DIR}/native-csa2-indexer.plan")
    endif()
    add_test(NAME csa2_dma_roundtrip_test COMMAND csa2_indexer_radix_test --dma-roundtrip)
    add_test(NAME csa2_indexer_radix_test COMMAND csa2_indexer_radix_test 1024 4 32)
    add_test(NAME csa2_indexer_mxm_radix_test COMMAND csa2_indexer_radix_test 512 32 128 mxm)
    add_test(NAME csa2_indexer_timed_radix_test
        COMMAND csa2_indexer_radix_test 1024 4 32 mxm adjacent-verify defer=16 timed-radix)
    add_test(NAME csa2_indexer_fused_radix_ties
        COMMAND csa2_indexer_radix_test 1024 4 32 mxm adjacent-verify defer=16 fused-radix)
    add_test(NAME csa2_indexer_fused_radix_singleton
        COMMAND csa2_indexer_radix_test 1024 8 128 mxm adjacent-verify defer=all fused-radix)
endif()
add_executable(moe_ffn_demo examples/moe_ffn_demo.cpp)
target_link_libraries(moe_ffn_demo PRIVATE ftlpu_native_codegen)
add_test(NAME moe_ffn_demo COMMAND moe_ffn_demo "${CMAKE_CURRENT_BINARY_DIR}/moe_ffn_demo_output")

add_executable(ftlpu_moe_run examples/moe_tile_runner.cpp)
set_target_properties(ftlpu_moe_run PROPERTIES OUTPUT_NAME "ftlpu-moe-run")
target_link_libraries(ftlpu_moe_run PRIVATE ftlpu_software)
if(MSVC)
    target_compile_options(ftlpu_moe_run PRIVATE /EHsc)
endif()
add_executable(expert_row_io_test tests/runtime/expert_row_io_test.cpp)
target_link_libraries(expert_row_io_test PRIVATE ftlpu_software)

# These targets execute or inspect existing programs. The routing tests
# and moe_ffn_demo also compile fixtures, so they are intentionally separate.
set_property(TARGET
    ftlpu_software ftlpu_moe_run ftlpu_icu_program_export
    ftlpu_binary_inspect ftlpu_binary_repack compiled_program_link_check
    compiled_stage_file_runner compiled_batch_file_runner resident_stage_pair_runner planar_ddr_link_test
    routing_select_file_runner indexed_weight_file_runner indexed_attention_file_runner
    packed_fp4_weight_file_runner
    PROPERTY FTLPU_USES_CODEGEN FALSE)
