find_package(Python3 COMPONENTS Interpreter)

if(FTLPU_EXPERIMENTAL_PAGE_HOLD)
    set_property(SOURCE src/Dialect/Kernel/Transforms/LogicalKernelGraphToSchedule.cpp
        src/Dialect/Schedule/Transforms/SchedulePhysicalGraph.cpp
        src/Target/CommandBinary.cpp
        src/Dialect/Schedule/Transforms/LinearProjectionScheduleEmitter.cpp
        APPEND PROPERTY COMPILE_DEFINITIONS FTLPU_EXPERIMENTAL_PAGE_HOLD=1)
endif()

option(FTLPU_EXPERIMENTAL_VXM_FP32_IO
    "Enable fused projection sums on NVX2 with four-byte external SR inputs" OFF)
if(FTLPU_EXPERIMENTAL_VXM_FP32_IO)
    if(NOT FTLPU_EXPERIMENTAL_VXM_COLUMNS)
        message(FATAL_ERROR "FP32 column I/O requires FTLPU_EXPERIMENTAL_VXM_COLUMNS")
    endif()
    set_property(SOURCE src/Dialect/Kernel/Transforms/LogicalKernelGraphToSchedule.cpp
        src/Dialect/Schedule/Transforms/SchedulePhysicalGraph.cpp
        APPEND PROPERTY COMPILE_DEFINITIONS FTLPU_EXPERIMENTAL_VXM_FP32_IO=1)
endif()


# The compiler consumes FTLPU Kernel IR and depends only on LLVM/MLIR.
set(FTLPU_LLVM_SOURCE_DIR "${CMAKE_SOURCE_DIR}/third_party/llvm-project" CACHE PATH
    "Pinned LLVM project source directory")
set(FTLPU_MLIR_DIR "${CMAKE_SOURCE_DIR}/build-mlir/lib/cmake/mlir" CACHE PATH
    "Directory containing MLIRConfig.cmake")

if(MSVC AND MSVC_VERSION LESS 1936)
    message(FATAL_ERROR
        "FTLPU's pinned LLVM/MLIR requires MSVC 19.36 or newer. "
        "Use Visual Studio 2026, or a current Visual Studio 2022 toolset.")
endif()

find_package(MLIR REQUIRED CONFIG HINTS "${FTLPU_MLIR_DIR}")

list(APPEND CMAKE_MODULE_PATH "${MLIR_CMAKE_DIR}" "${LLVM_CMAKE_DIR}")
include(AddLLVM)
include(AddMLIR)
include(TableGen)
include(HandleLLVMOptions)
include_directories(${MLIR_INCLUDE_DIRS} ${CMAKE_CURRENT_SOURCE_DIR}/include)


set(LLVM_TARGET_DEFINITIONS include/ftlpu/compiler/Dialect/Kernel/IR/KernelOps.td)
mlir_tablegen(ftlpu/compiler/Dialect/Kernel/IR/KernelOps.h.inc -gen-op-decls)
mlir_tablegen(ftlpu/compiler/Dialect/Kernel/IR/KernelOps.cpp.inc -gen-op-defs)
mlir_tablegen(ftlpu/compiler/Dialect/Kernel/IR/KernelOpsDialect.h.inc -gen-dialect-decls)
mlir_tablegen(ftlpu/compiler/Dialect/Kernel/IR/KernelOpsDialect.cpp.inc -gen-dialect-defs)
add_public_tablegen_target(FTLPUKernelOpsIncGen)

set(LLVM_TARGET_DEFINITIONS include/ftlpu/compiler/Dialect/Plan/IR/PlanOps.td)
mlir_tablegen(ftlpu/compiler/Dialect/Plan/IR/PlanOps.h.inc -gen-op-decls)
mlir_tablegen(ftlpu/compiler/Dialect/Plan/IR/PlanOps.cpp.inc -gen-op-defs)
mlir_tablegen(ftlpu/compiler/Dialect/Plan/IR/PlanOpsDialect.h.inc -gen-dialect-decls)
mlir_tablegen(ftlpu/compiler/Dialect/Plan/IR/PlanOpsDialect.cpp.inc -gen-dialect-defs)
add_public_tablegen_target(FTLPUPlanOpsIncGen)

set(LLVM_TARGET_DEFINITIONS include/ftlpu/compiler/Dialect/Tensor/IR/TensorOps.td)
mlir_tablegen(ftlpu/compiler/Dialect/Tensor/IR/TensorOps.h.inc -gen-op-decls)
mlir_tablegen(ftlpu/compiler/Dialect/Tensor/IR/TensorOps.cpp.inc -gen-op-defs)
mlir_tablegen(ftlpu/compiler/Dialect/Tensor/IR/TensorOpsDialect.h.inc -gen-dialect-decls)
mlir_tablegen(ftlpu/compiler/Dialect/Tensor/IR/TensorOpsDialect.cpp.inc -gen-dialect-defs)
add_public_tablegen_target(FTLPUTensorOpsIncGen)

set(LLVM_TARGET_DEFINITIONS include/ftlpu/compiler/Dialect/Stream/IR/StreamOps.td)
mlir_tablegen(ftlpu/compiler/Dialect/Stream/IR/StreamOps.h.inc -gen-op-decls)
mlir_tablegen(ftlpu/compiler/Dialect/Stream/IR/StreamOps.cpp.inc -gen-op-defs)
mlir_tablegen(ftlpu/compiler/Dialect/Stream/IR/StreamOpsDialect.h.inc -gen-dialect-decls)
mlir_tablegen(ftlpu/compiler/Dialect/Stream/IR/StreamOpsDialect.cpp.inc -gen-dialect-defs)
add_public_tablegen_target(FTLPUStreamOpsIncGen)

set(LLVM_TARGET_DEFINITIONS include/ftlpu/compiler/Dialect/Schedule/IR/ScheduleOps.td)
mlir_tablegen(ftlpu/compiler/Dialect/Schedule/IR/ScheduleOps.h.inc -gen-op-decls)
mlir_tablegen(ftlpu/compiler/Dialect/Schedule/IR/ScheduleOps.cpp.inc -gen-op-defs)
mlir_tablegen(ftlpu/compiler/Dialect/Schedule/IR/ScheduleOpsDialect.h.inc -gen-dialect-decls)
mlir_tablegen(ftlpu/compiler/Dialect/Schedule/IR/ScheduleOpsDialect.cpp.inc -gen-dialect-defs)
add_public_tablegen_target(FTLPUScheduleOpsIncGen)

set(LLVM_TARGET_DEFINITIONS include/ftlpu/compiler/Dialect/Command/IR/CommandOps.td)
mlir_tablegen(ftlpu/compiler/Dialect/Command/IR/CommandOps.h.inc -gen-op-decls)
mlir_tablegen(ftlpu/compiler/Dialect/Command/IR/CommandOps.cpp.inc -gen-op-defs)
mlir_tablegen(ftlpu/compiler/Dialect/Command/IR/CommandOpsDialect.h.inc -gen-dialect-decls)
mlir_tablegen(ftlpu/compiler/Dialect/Command/IR/CommandOpsDialect.cpp.inc -gen-dialect-defs)
add_public_tablegen_target(FTLPUCommandOpsIncGen)

# Ninja cannot recover this cross-subdirectory ABI dependency from localized
# MSVC /showIncludes output. Binding and queue layout changes must always
# rebuild the binary translator and its CLI entry point.
file(GLOB_RECURSE FTLPU_RUNTIME_ABI_HEADERS CONFIGURE_DEPENDS
    "${CMAKE_SOURCE_DIR}/runtime/include/ftlpu/*.hpp")
# The native headers no longer belong to FTLPU_RUNTIME_ABI_HEADERS.
# Keep explicit edges for localized MSVC installations.
file(GLOB FTLPU_NATIVE_HEADERS CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/include/ftlpu/compiler/Native/*.hpp")
# A selector-only change must not recompile the graph scheduler and
# MatMul planner. Only the CLI consumes the CSA2 program interface here.
list(FILTER FTLPU_NATIVE_HEADERS EXCLUDE REGEX "/(csa2_program|radix_select_program|resident_vector_program|moe_tile_program)[.]hpp$")
set_property(SOURCE src/Dialect/Schedule/Transforms/DeviceSchedule.cpp APPEND PROPERTY
    COMPILE_DEFINITIONS FTLPU_HAS_CSA2_RADIX=$<BOOL:${FTLPU_HAS_CSA2_RADIX}>)
add_library(ftlpu_compiler
    src/Dialect/Schedule/Transforms/SchedulePhysicalGraph.cpp
    src/Dialect/Schedule/Transforms/DeviceSchedule.cpp
    src/Analysis/MemoryResourcePlanner.cpp
    src/Dialect/Kernel/IR/KernelDialect.cpp
    src/Dialect/Kernel/Analysis/AttentionGraph.cpp
    src/Dialect/Kernel/Analysis/FfnGraph.cpp
    src/Dialect/Kernel/Analysis/DecoderGraph.cpp
    src/Dialect/Kernel/Transforms/ConnectedKernelGraphToSchedule.cpp
    src/Dialect/Kernel/Transforms/LogicalKernelGraphToSchedule.cpp
    src/Dialect/Plan/IR/PlanDialect.cpp
    src/Dialect/Plan/Analysis/KernelRegions.cpp
    src/Dialect/Plan/Analysis/NormalizationHandoff.cpp
    src/Dialect/Plan/Transforms/NormalizationPlan.cpp
    src/Dialect/Plan/Transforms/PlanPasses.cpp
    src/Dialect/Tensor/IR/TensorDialect.cpp
    src/Dialect/Tensor/Analysis/AttentionTaskGraph.cpp
    src/Dialect/Tensor/Analysis/AttentionWeightTilePlan.cpp
    src/Dialect/Tensor/Analysis/PhysicalMemoryAllocator.cpp
    src/Dialect/Tensor/Analysis/FfnWeightTilePlan.cpp
    src/Dialect/Tensor/Transforms/AttentionToTensor.cpp
      src/Dialect/Tensor/Transforms/DepthwiseConv1DToTensor.cpp
      src/Dialect/Tensor/Transforms/GatedDeltaRuleToTensor.cpp
    src/Dialect/Tensor/Transforms/FfnToTensor.cpp
    src/Dialect/Kernel/Transforms/SelectTritonKernels.cpp
    src/Dialect/Tensor/Transforms/KernelToTensorLowering.cpp
    src/Dialect/Tensor/Transforms/KernelToTensor.cpp
    src/Dialect/Tensor/Transforms/MatmulToTensor.cpp
    src/Dialect/Tensor/Transforms/L2NormToTensor.cpp
    src/Dialect/Tensor/Transforms/RmsNormToTensor.cpp
    src/Dialect/Tensor/Transforms/SwigluToTensor.cpp
    src/Dialect/Stream/IR/StreamDialect.cpp
    src/Dialect/Stream/Analysis/StreamAllocator.cpp
    src/Dialect/Stream/Analysis/StreamRoutePlan.cpp
    src/Dialect/Stream/Transforms/MatmulToStream.cpp
    src/Dialect/Stream/Transforms/TensorToStream.cpp
    src/Dialect/Schedule/IR/ScheduleDialect.cpp
    src/Dialect/Schedule/Analysis/AttentionWorkPlanner.cpp
    src/Dialect/Schedule/Analysis/AttentionProjectionPlanner.cpp
    src/Dialect/Schedule/Analysis/AttentionProjectionStagePlanner.cpp
    src/Dialect/Schedule/Analysis/AttentionRopeStagePlanner.cpp
    src/Dialect/Schedule/Analysis/AttentionSoftmaxStagePlanner.cpp
    src/Dialect/Schedule/Analysis/AttentionPvStagePlanner.cpp
    src/Dialect/Schedule/Analysis/AttentionOutputProjectionStagePlanner.cpp
    src/Dialect/Schedule/Analysis/AttentionStagePlan.cpp
    src/Dialect/Schedule/Analysis/FfnScheduleBuilders.cpp
    src/Dialect/Schedule/Analysis/FfnWeightLoadScheduleBuilder.cpp
    src/Dialect/Schedule/Analysis/FfnProjectionScheduleBuilder.cpp
    src/Dialect/Schedule/Analysis/FfnProjectionTimelinePlanner.cpp
    src/Dialect/Schedule/Analysis/FfnWeightTilePlanner.cpp
    src/Dialect/Schedule/Analysis/FfnSwishScheduleBuilder.cpp
    src/Dialect/Schedule/Analysis/FfnSwishPlanner.cpp
    src/Dialect/Schedule/Analysis/FfnDownProjectionScheduleBuilder.cpp
    src/Dialect/Schedule/Analysis/FfnDownProjectionTimelinePlanner.cpp
    src/Dialect/Schedule/Analysis/LPUResourceModel.cpp
    src/Dialect/Schedule/Analysis/ResourceScheduler.cpp
    src/Dialect/Schedule/Analysis/StreamFabricScheduler.cpp
    src/Dialect/Schedule/Analysis/ScheduleGraph.cpp
    src/Dialect/Schedule/Analysis/SchedulePlan.cpp
    src/Dialect/Schedule/Analysis/AttentionMemoryLayout.cpp
    src/Dialect/Schedule/Analysis/PagedWeightResidency.cpp
    src/Dialect/Schedule/Transforms/AttentionEmitterUtils.cpp
    src/Dialect/Schedule/Transforms/SxmWavefrontEmitterUtils.cpp
    src/Dialect/Schedule/Transforms/AssignWeightBank.cpp
      src/Dialect/Schedule/Transforms/VectorAluScheduleEmitter.cpp
      src/Dialect/Schedule/Transforms/LinearProjectionScheduleEmitter.cpp
    src/Dialect/Schedule/Transforms/MatmulScheduleEmitter.cpp
      src/Dialect/Schedule/Transforms/ScheduleCompression.cpp
      src/Dialect/Schedule/Transforms/ScheduleEmitterUtils.cpp
    src/Dialect/Schedule/Transforms/StreamToSchedule.cpp
    src/Dialect/Schedule/Transforms/VerifySchedule.cpp
    src/Dialect/Command/IR/CommandDialect.cpp
    src/Dialect/Command/Transforms/MacroCommandMaterializer.cpp
    src/Dialect/Command/Transforms/ScheduleToCommand.cpp
    src/Target/LPUTargetModel.cpp
    src/Target/MxmExecutionStrategy.cpp
    src/Target/CommandBinary.cpp)
if(FTLPU_HAS_NMX2_PROJECTION)
    target_sources(ftlpu_compiler PRIVATE
        src/Dialect/Plan/Analysis/ResidentMatmulPlan.cpp
        src/Dialect/Plan/Analysis/MoeMatmulPlan.cpp
        src/Dialect/Tensor/Transforms/BindResidentMatmuls.cpp
        src/Target/NativeProjection.cpp)
    target_compile_definitions(ftlpu_compiler PRIVATE FTLPU_HAS_NMX2_PROJECTION=1)
endif()

if(FTLPU_ENABLE_ADDRESS_SANITIZER AND MSVC)
    target_compile_options(ftlpu_compiler PRIVATE /fsanitize=address)
    target_compile_definitions(ftlpu_compiler PRIVATE
        _DISABLE_VECTOR_ANNOTATION
        _DISABLE_STRING_ANNOTATION
        _DISABLE_OPTIONAL_ANNOTATION)
endif()

# Ninja cannot reliably parse localized MSVC /showIncludes output. Keep
# explicit dependency edges for all compiler sources: LPUTargetModel is also
# exposed transitively through allocator and planner headers, and has inline
# accessors whose offsets change as architecture parameters evolve.
get_target_property(FTLPU_COMPILER_LIBRARY_SOURCES ftlpu_compiler SOURCES)
set(FTLPU_TARGET_MODEL_CONSUMER_SOURCES
    ${FTLPU_COMPILER_LIBRARY_SOURCES}
    tools/ftlpu_opt.cpp
    tools/ftlpu_translate.cpp
    tools/ftlpu_compile.cpp
    tools/ftlpu_graph_compile.cpp
    tests/attention_projection_planner_test.cpp
    tests/attention_target_layout_test.cpp
    tests/attention_work_planner_test.cpp
    tests/physical_memory_allocator_test.cpp)
set_source_files_properties(${FTLPU_TARGET_MODEL_CONSUMER_SOURCES}
    PROPERTIES OBJECT_DEPENDS
        "${FTLPU_GENERATED_HARDWARE_CONFIG};${FTLPU_CMODEL_DIR}/include/ftlpu/core/hardware_params.hpp;${CMAKE_CURRENT_SOURCE_DIR}/include/ftlpu/compiler/Target/lpu_target_model.hpp;${CMAKE_SOURCE_DIR}/runtime/include/ftlpu/software/runtime/target_abi.hpp;${CMAKE_CURRENT_SOURCE_DIR}/include/ftlpu/compiler/Analysis/attention_task_graph_view.hpp;${CMAKE_CURRENT_SOURCE_DIR}/include/ftlpu/compiler/Dialect/Schedule/Analysis/attention_memory_layout.hpp")
# Append after setting OBJECT_DEPENDS for the full library. Reversing
# this order silently drops the native codegen edges with localized MSVC.
set_property(SOURCE
    src/Dialect/Plan/Analysis/KernelRegions.cpp
    src/Dialect/Plan/Analysis/ResidentMatmulPlan.cpp
    src/Dialect/Plan/Analysis/MoeMatmulPlan.cpp
    src/Dialect/Plan/IR/PlanDialect.cpp
    src/Dialect/Plan/Transforms/PlanPasses.cpp
    src/Dialect/Tensor/Transforms/BindResidentMatmuls.cpp
    src/Dialect/Kernel/Transforms/LogicalKernelGraphToSchedule.cpp
    src/Dialect/Schedule/Transforms/LinearProjectionScheduleEmitter.cpp
    src/Dialect/Command/Transforms/ScheduleToCommand.cpp
    src/Target/NativeProjection.cpp tools/ftlpu_compile.cpp
    APPEND PROPERTY OBJECT_DEPENDS "${FTLPU_NATIVE_HEADERS};${CMAKE_CURRENT_SOURCE_DIR}/include/ftlpu/compiler/Dialect/Plan/Analysis/resident_matmul.hpp")

set_property(SOURCE
    src/Dialect/Plan/IR/PlanDialect.cpp
    src/Dialect/Plan/Transforms/PlanPasses.cpp
    src/Dialect/Tensor/Transforms/KernelToTensor.cpp
    APPEND PROPERTY OBJECT_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/include/ftlpu/compiler/Dialect/Plan/Analysis/moe_matmul.hpp")
set_property(SOURCE src/Dialect/Plan/Analysis/MoeMatmulPlan.cpp tools/ftlpu_compile.cpp
    APPEND PROPERTY OBJECT_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/include/ftlpu/compiler/Dialect/Plan/Analysis/moe_matmul.hpp;${CMAKE_CURRENT_SOURCE_DIR}/include/ftlpu/compiler/Dialect/Plan/Analysis/moe_config.hpp;${CMAKE_CURRENT_SOURCE_DIR}/include/ftlpu/compiler/Native/moe_tile_program.hpp")

set(FTLPU_ATTENTION_EMITTER_CONSUMER_SOURCES
    src/Dialect/Schedule/Transforms/AttentionEmitterUtils.cpp
    src/Dialect/Schedule/Transforms/LinearProjectionScheduleEmitter.cpp)
set_property(SOURCE ${FTLPU_ATTENTION_EMITTER_CONSUMER_SOURCES}
    APPEND PROPERTY OBJECT_DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/src/Dialect/Schedule/Transforms/AttentionEmitterUtils.hpp")
set_property(SOURCE src/Dialect/Schedule/IR/ScheduleDialect.cpp
    APPEND PROPERTY OBJECT_DEPENDS
        "${CMAKE_CURRENT_BINARY_DIR}/ftlpu/compiler/Dialect/Schedule/IR/ScheduleOps.cpp.inc")
set_property(SOURCE src/Dialect/Kernel/IR/KernelDialect.cpp
    APPEND PROPERTY OBJECT_DEPENDS
        "${CMAKE_CURRENT_BINARY_DIR}/ftlpu/compiler/Dialect/Kernel/IR/KernelOps.cpp.inc;${CMAKE_CURRENT_BINARY_DIR}/ftlpu/compiler/Dialect/Kernel/IR/KernelOps.h.inc")
# NativeBinding is returned by value across Plan and Tensor translation units.
# All consumers must use the same layout, including the embedded DecoderGraph.
set_property(SOURCE
    src/Dialect/Kernel/Transforms/LogicalKernelGraphToSchedule.cpp
    src/Dialect/Plan/Analysis/KernelRegions.cpp
    src/Dialect/Plan/Transforms/PlanPasses.cpp
    src/Dialect/Tensor/Transforms/KernelToTensor.cpp
    tools/ftlpu_opt.cpp
    APPEND PROPERTY OBJECT_DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/include/ftlpu/compiler/Dialect/Plan/Analysis/kernel_regions.hpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/ftlpu/compiler/Dialect/Kernel/Analysis/decoder_graph.hpp")
set_property(SOURCE src/Dialect/Kernel/Transforms/LogicalKernelGraphToSchedule.cpp
    APPEND PROPERTY OBJECT_DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/src/Dialect/Tensor/Transforms/ConnectedTensorGraph.inc"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/Dialect/Tensor/Transforms/BindPhysicalInputs.inc"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/Dialect/Schedule/Transforms/ScheduleStreamRegions.inc"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/Dialect/Schedule/Transforms/ConnectedStreamSchedule.inc")
set_property(SOURCE src/Dialect/Stream/Transforms/TensorToStream.cpp
    APPEND PROPERTY OBJECT_DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/src/Dialect/Stream/Transforms/DeviceRegions.hpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/Dialect/Stream/Transforms/SequenceBuilder.hpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/Dialect/Stream/Transforms/TensorToStreamLowering.hpp")
set_property(SOURCE src/Dialect/Schedule/Transforms/StreamToSchedule.cpp
    APPEND PROPERTY OBJECT_DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/src/Dialect/Schedule/Transforms/SequenceEmitter.hpp")
set_property(SOURCE src/Target/NativeProjection.cpp
    APPEND PROPERTY OBJECT_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/Target/NativeAttentionPlan.inc")
set_property(SOURCE src/Dialect/Kernel/Transforms/SelectTritonKernels.cpp
    APPEND PROPERTY OBJECT_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/include/ftlpu/compiler/Dialect/Plan/Analysis/moe_config.hpp")
set_property(SOURCE src/Dialect/Kernel/Transforms/LogicalKernelGraphToSchedule.cpp
    APPEND PROPERTY OBJECT_DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/src/Dialect/Kernel/Transforms/ProjectionGraphLowering.inc;${CMAKE_CURRENT_SOURCE_DIR}/src/Dialect/Kernel/Transforms/BlockFp8ActivationLowering.hpp;${CMAKE_CURRENT_SOURCE_DIR}/src/Dialect/Kernel/Transforms/RotaryGraphLowering.inc;${CMAKE_CURRENT_SOURCE_DIR}/src/Dialect/Kernel/Transforms/MhcGraphLowering.inc")
set_property(SOURCE src/Dialect/Kernel/Transforms/LogicalKernelGraphToSchedule.cpp
    APPEND PROPERTY OBJECT_DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/src/Dialect/Kernel/Transforms/CsaCompressorGraphLowering.inc")
set_property(SOURCE src/Dialect/Kernel/Transforms/LogicalKernelGraphToSchedule.cpp
    APPEND PROPERTY OBJECT_DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/src/Dialect/Kernel/Transforms/LayerNormGraphLowering.inc"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/Dialect/Kernel/Transforms/VideoBoundaryLowering.inc"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/Dialect/Kernel/Transforms/PlanarFifoTranspose.inc")
set_property(SOURCE src/Dialect/Kernel/Transforms/LogicalKernelGraphToSchedule.cpp
    APPEND PROPERTY OBJECT_DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/src/Dialect/Kernel/Transforms/IndexerGraphLowering.inc")
set_property(SOURCE src/Dialect/Kernel/Transforms/LogicalKernelGraphToSchedule.cpp
    APPEND PROPERTY OBJECT_DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/src/Dialect/Kernel/Transforms/FlashTileLowering.inc;${CMAKE_CURRENT_SOURCE_DIR}/src/Dialect/Kernel/Transforms/RotaryPlanarSchedule.inc;${CMAKE_CURRENT_SOURCE_DIR}/src/Dialect/Schedule/Transforms/RotaryTilePipeline.inc")
set_property(SOURCE src/Dialect/Tensor/Transforms/KernelToTensor.cpp
    APPEND PROPERTY OBJECT_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/Dialect/Tensor/Transforms/AttentionCoreBinding.inc")
set_property(SOURCE src/Dialect/Kernel/Transforms/LogicalKernelGraphToSchedule.cpp
    APPEND PROPERTY OBJECT_DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/src/Dialect/Kernel/Transforms/FlashAttentionLowering.inc;${CMAKE_CURRENT_SOURCE_DIR}/src/Dialect/Kernel/Transforms/ProjectionSolveOverlap.inc;${CMAKE_CURRENT_SOURCE_DIR}/src/Dialect/Kernel/Transforms/DenseAttentionLowering.inc;${CMAKE_CURRENT_SOURCE_DIR}/src/Dialect/Kernel/Transforms/DenseAttentionTransport.inc")
set_property(SOURCE src/Dialect/Schedule/Transforms/VectorAluScheduleEmitter.cpp
    APPEND PROPERTY OBJECT_DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/src/Dialect/Schedule/Transforms/VxmColumnEmitter.hpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/Dialect/Schedule/Transforms/StrictColumnRmsNorm.inc"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/Dialect/Schedule/Transforms/StrictColumnReciprocal.inc"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/Dialect/Schedule/Transforms/ResidentVectorStream.hpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/Dialect/Schedule/Transforms/NativeHeadMatmul.hpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/Dialect/Schedule/Transforms/PackedRowScaleEmitter.hpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/Dialect/Schedule/Transforms/ResidentActivationEmitter.hpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/Dialect/Schedule/Transforms/VectorFusionEmitter.hpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/Dialect/Schedule/Transforms/ScaledMatvecEmitter.hpp")
set_property(SOURCE src/Dialect/Kernel/Transforms/LogicalKernelGraphToSchedule.cpp
    APPEND PROPERTY OBJECT_DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/src/Dialect/Kernel/Transforms/PlanarAccessPlanning.inc"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/Dialect/Kernel/Transforms/NativeVectorGraph.inc"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/Dialect/Kernel/Transforms/PlanarFeatureRows.inc"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/Dialect/Kernel/Transforms/PlanarHandoffs.inc"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/Dialect/Kernel/Transforms/NormalizationTilePlan.inc"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/Dialect/Kernel/Transforms/PlanarRmsNormLowering.inc"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/Dialect/Kernel/Transforms/PlanarRmsNormSchedule.inc"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/Dialect/Kernel/Transforms/SymbolicGraphHandoffs.inc")
set_property(SOURCE src/Dialect/Schedule/Transforms/VectorAluScheduleEmitter.cpp
    APPEND PROPERTY OBJECT_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/Dialect/Schedule/Transforms/PlanarAccessEmitter.hpp")
set_property(SOURCE src/Dialect/Schedule/Transforms/StreamToSchedule.cpp
    APPEND PROPERTY OBJECT_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/Dialect/Schedule/Transforms/SequenceEmitter.hpp")
set_property(SOURCE src/Dialect/Schedule/Transforms/StreamToSchedule.cpp
    src/Dialect/Schedule/Transforms/VectorAluScheduleEmitter.cpp
    src/Dialect/Kernel/Transforms/LogicalKernelGraphToSchedule.cpp
    src/Dialect/Plan/Analysis/KernelRegions.cpp
    APPEND PROPERTY OBJECT_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/include/ftlpu/compiler/Native/vxm_capabilities.hpp")
file(GLOB_RECURSE FTLPU_CMODEL_COMPILER_HEADERS CONFIGURE_DEPENDS
    "${FTLPU_CMODEL_DIR}/include/ftlpu/*.hpp")
set(FTLPU_CMODEL_COMPILER_CONSUMER_SOURCES
    src/Dialect/Command/IR/CommandDialect.cpp
    src/Dialect/Command/Transforms/MacroCommandMaterializer.cpp
    src/Target/CommandBinary.cpp
    src/Target/NativeProjection.cpp
    tools/ftlpu_translate.cpp
    tools/ftlpu_compile.cpp)
list(APPEND FTLPU_CMODEL_COMPILER_CONSUMER_SOURCES
    tests/vxm_sequential_command_test.cpp)
set_property(SOURCE ${FTLPU_CMODEL_COMPILER_CONSUMER_SOURCES}
    APPEND PROPERTY OBJECT_DEPENDS
        "${FTLPU_GENERATED_HARDWARE_CONFIG};${FTLPU_CMODEL_COMPILER_HEADERS};${CMAKE_CURRENT_SOURCE_DIR}/include/ftlpu/compiler/Target/lpu_target_model.hpp;${FTLPU_RUNTIME_ABI_HEADERS}")

add_dependencies(ftlpu_compiler FTLPUKernelOpsIncGen FTLPUPlanOpsIncGen FTLPUTensorOpsIncGen
    FTLPUStreamOpsIncGen FTLPUScheduleOpsIncGen FTLPUCommandOpsIncGen)

target_include_directories(ftlpu_compiler
    PUBLIC
        include
        ${CMAKE_CURRENT_BINARY_DIR}
        ${LLVM_INCLUDE_DIRS}
        ${MLIR_INCLUDE_DIRS})
# HandleLLVMOptions exports a command line. Passing it as a single
# definition made later -D flags part of the first macro's value.
separate_arguments(FTLPU_LLVM_DEFINITIONS NATIVE_COMMAND "${LLVM_DEFINITIONS}")
target_compile_definitions(ftlpu_compiler PRIVATE ${FTLPU_LLVM_DEFINITIONS})
target_link_libraries(ftlpu_compiler
    PUBLIC
        MLIRIR
        MLIRParser
        MLIRPass
        MLIRFuncDialect
        MLIRSupport
        ftlpu_native_codegen)

add_executable(ftlpu_opt tools/ftlpu_opt.cpp)
target_link_libraries(ftlpu_opt PRIVATE ftlpu_compiler)
add_executable(ftlpu_translate tools/ftlpu_translate.cpp)
set_target_properties(ftlpu_translate PROPERTIES OUTPUT_NAME "ftlpu-translate")
target_link_libraries(ftlpu_translate PRIVATE ftlpu_compiler)
set_property(SOURCE tools/ftlpu_compile.cpp APPEND PROPERTY OBJECT_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/include/ftlpu/compiler/Native/csa2_program.hpp")
add_executable(ftlpu_compile tools/ftlpu_compile.cpp)
target_compile_definitions(ftlpu_compile PRIVATE FTLPU_HAS_NMX2_PROJECTION=$<BOOL:${FTLPU_HAS_NMX2_PROJECTION}>)
target_compile_definitions(ftlpu_compile PRIVATE FTLPU_HAS_CSA2_RADIX=$<BOOL:${FTLPU_HAS_CSA2_RADIX}>)
set_property(SOURCE src/Dialect/Plan/Analysis/KernelRegions.cpp APPEND PROPERTY
    COMPILE_DEFINITIONS FTLPU_HAS_CSA2_RADIX=$<BOOL:${FTLPU_HAS_CSA2_RADIX}>)
add_executable(ftlpu_link_packed_expert tools/ftlpu_link_packed_expert.cpp)
target_include_directories(ftlpu_link_packed_expert PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(ftlpu_link_packed_expert PRIVATE ftlpu_software)
set_target_properties(ftlpu_link_packed_expert PROPERTIES OUTPUT_NAME "ftlpu-link-packed-expert")
add_executable(ftlpu_link_attention_ingress tools/ftlpu_link_attention_ingress.cpp)
target_link_libraries(ftlpu_link_attention_ingress PRIVATE ftlpu_software)
set_target_properties(ftlpu_compile PROPERTIES OUTPUT_NAME "ftlpu-compile")
target_link_libraries(ftlpu_compile PRIVATE ftlpu_compiler)
if(Python3_Interpreter_FOUND)
    add_test(NAME projected_row_program_test
        COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_SOURCE_DIR}/tests/projected_row_program_test.py
            --compile $<TARGET_FILE:ftlpu_compile> --target-config ${FTLPU_HARDWARE_CONFIG})
    set_tests_properties(projected_row_program_test PROPERTIES SKIP_RETURN_CODE 77)
    if(FTLPU_EXPERIMENTAL_VXM_COLUMNS AND FTLPU_EXPERIMENTAL_VXM_ALL_SPECIAL
            AND FTLPU_EXPERIMENTAL_VXM_FP32_IO)
        add_test(NAME panel_fifo_pairing_test
            COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_SOURCE_DIR}/tests/panel_fifo_pairing_test.py
                --compile $<TARGET_FILE:ftlpu_compile> --target-config ${FTLPU_HARDWARE_CONFIG})
        set_tests_properties(panel_fifo_pairing_test PROPERTIES SKIP_RETURN_CODE 77)
        add_test(NAME projected_head_columns_test
            COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_SOURCE_DIR}/tests/projected_head_columns_test.py
                --compile $<TARGET_FILE:ftlpu_compile> --target-config ${FTLPU_HARDWARE_CONFIG})
        set_tests_properties(projected_head_columns_test PROPERTIES SKIP_RETURN_CODE 77)
    endif()
    add_test(NAME frontend_row_program_test
        COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_SOURCE_DIR}/tests/frontend_row_program_test.py
            --opt $<TARGET_FILE:ftlpu_opt> --target-config ${FTLPU_HARDWARE_CONFIG})
    set_tests_properties(frontend_row_program_test PROPERTIES SKIP_RETURN_CODE 77)
    add_test(NAME kernel_frontend_test
        COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_SOURCE_DIR}/tests/kernel_frontend_test.py
            --opt $<TARGET_FILE:ftlpu_opt> --compile $<TARGET_FILE:ftlpu_compile>
            --graph $<TARGET_FILE:ftlpu_graph_compile> --target ${FTLPU_HARDWARE_CONFIG})
    execute_process(COMMAND ${Python3_EXECUTABLE} -c "import importlib.util,sys; sys.exit(importlib.util.find_spec('torch') is None)"
        RESULT_VARIABLE FTLPU_TORCH_MISSING)
    if(FTLPU_TORCH_MISSING EQUAL 0)
        add_test(NAME frontend_archive_test
            COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_SOURCE_DIR}/tests/frontend_archive_test.py)
        set_tests_properties(frontend_archive_test PROPERTIES ENVIRONMENT "FTLPU_OPT=$<TARGET_FILE:ftlpu_opt>")
        add_test(NAME aten_import_test
            COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_SOURCE_DIR}/tests/aten_import_test.py
                --build-dir ${CMAKE_BINARY_DIR})
    endif()
    if(FTLPU_HAS_NMX2_PROJECTION)
        if(FTLPU_HAS_CSA2_RADIX)
            add_test(NAME device_schedule_replay_test COMMAND
                ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_SOURCE_DIR}/tests/device_schedule_replay_test.py
                --target-config ${FTLPU_HARDWARE_CONFIG} --opt $<TARGET_FILE:ftlpu_opt>
                --compile $<TARGET_FILE:ftlpu_compile> --csa2)
        endif()
        add_test(NAME native_projection_device_test COMMAND
            ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/native_projection_device_test.py
            --target-config ${FTLPU_HARDWARE_CONFIG} --opt $<TARGET_FILE:ftlpu_opt>
            --compile $<TARGET_FILE:ftlpu_compile> --runner $<TARGET_FILE:compiled_stage_file_runner>)
    endif()
    add_test(NAME nvx1_lowering_test COMMAND
        ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_SOURCE_DIR}/tests/nvx1_lowering_test.py
        --compile $<TARGET_FILE:ftlpu_compile> --opt $<TARGET_FILE:ftlpu_opt>
        --target-config ${FTLPU_HARDWARE_CONFIG})
    add_test(NAME nvx1_stream_tasks_test COMMAND
        ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_SOURCE_DIR}/tests/nvx1_stream_tasks_test.py
        --compile $<TARGET_FILE:ftlpu_compile> --target-config ${FTLPU_HARDWARE_CONFIG})
    add_test(NAME nvx1_operator_coverage_test COMMAND
        ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_SOURCE_DIR}/tests/nvx1_operator_coverage_test.py
        --compile $<TARGET_FILE:ftlpu_compile> --target-config ${FTLPU_HARDWARE_CONFIG})
    set_tests_properties(nvx1_operator_coverage_test PROPERTIES TIMEOUT 900)
    add_test(NAME scalar_broadcast_plan_test COMMAND
        ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/scalar_broadcast_plan_test.py
        --opt $<TARGET_FILE:ftlpu_opt> --target-config ${FTLPU_HARDWARE_CONFIG})
    if(FTLPU_HAS_CSA2_RADIX)
        add_test(NAME csa2_compiler_test COMMAND
            ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/csa2_compiler_test.py
            --opt $<TARGET_FILE:ftlpu_opt>
            --compile $<TARGET_FILE:ftlpu_compile>
            --runner $<TARGET_FILE:csa2_indexer_radix_test>
            --output ${CMAKE_CURRENT_BINARY_DIR}/csa2_compiler_test
            --candidates 1024 --check-standalone)
    endif()
endif()
add_executable(ftlpu_graph_compile tools/ftlpu_graph_compile.cpp)
set_target_properties(ftlpu_graph_compile PROPERTIES OUTPUT_NAME "ftlpu-graph-compile")
target_link_libraries(ftlpu_graph_compile PRIVATE ftlpu_compiler)
if(MSVC)
    target_compile_options(ftlpu_graph_compile PRIVATE /EHsc)
endif()
if(MSVC AND CMAKE_SIZEOF_VOID_P EQUAL 4)
    # Large command streams such as Qwen seq128 exceed the default 2 GiB
    # user-mode address-space ceiling of a 32-bit Windows executable.
    target_link_options(ftlpu_compile PRIVATE /LARGEADDRESSAWARE)
    target_link_options(ftlpu_opt PRIVATE /LARGEADDRESSAWARE)
endif()
if(FTLPU_ENABLE_ADDRESS_SANITIZER AND MSVC)
    target_compile_options(ftlpu_translate PRIVATE /fsanitize=address)
    target_compile_definitions(ftlpu_translate PRIVATE
        _DISABLE_VECTOR_ANNOTATION
        _DISABLE_STRING_ANNOTATION
        _DISABLE_OPTIONAL_ANNOTATION)
    target_link_options(ftlpu_translate PRIVATE /INCREMENTAL:NO)
endif()

add_executable(attention_work_planner_test tests/attention_work_planner_test.cpp)
target_link_libraries(attention_work_planner_test PRIVATE ftlpu_compiler)
add_test(NAME attention_work_planner_test COMMAND $<TARGET_FILE:attention_work_planner_test>)
add_executable(attention_projection_planner_test tests/attention_projection_planner_test.cpp)
target_link_libraries(attention_projection_planner_test PRIVATE ftlpu_compiler)
add_test(NAME attention_projection_planner_test COMMAND $<TARGET_FILE:attention_projection_planner_test>)
add_executable(attention_stage_plan_test tests/attention_stage_plan_test.cpp)
target_link_libraries(attention_stage_plan_test PRIVATE ftlpu_compiler)
add_test(NAME attention_stage_plan_test COMMAND $<TARGET_FILE:attention_stage_plan_test>)
add_executable(triton_rope_coeff_reuse_test tests/triton_rope_coeff_reuse_test.cpp)
target_link_libraries(triton_rope_coeff_reuse_test PRIVATE ftlpu_cmodel_static)
add_test(NAME triton_rope_coeff_reuse_test COMMAND $<TARGET_FILE:triton_rope_coeff_reuse_test>)
add_executable(attention_target_layout_test tests/attention_target_layout_test.cpp)
target_link_libraries(attention_target_layout_test PRIVATE ftlpu_compiler)
add_test(NAME attention_target_layout_test COMMAND $<TARGET_FILE:attention_target_layout_test>)
add_executable(attention_memory_layout_test tests/attention_memory_layout_test.cpp)
target_link_libraries(attention_memory_layout_test PRIVATE ftlpu_compiler)
add_test(NAME attention_memory_layout_test COMMAND $<TARGET_FILE:attention_memory_layout_test>)
add_executable(attention_weight_tile_planner_test
    tests/attention_weight_tile_planner_test.cpp)
target_link_libraries(attention_weight_tile_planner_test PRIVATE ftlpu_compiler)
add_test(NAME attention_weight_tile_planner_test
    COMMAND $<TARGET_FILE:attention_weight_tile_planner_test>)
add_executable(weight_page_plan_test tests/weight_page_plan_test.cpp)
target_link_libraries(weight_page_plan_test PRIVATE ftlpu_compiler)
add_test(NAME weight_page_plan_test COMMAND $<TARGET_FILE:weight_page_plan_test>)
add_executable(schedule_graph_test tests/schedule_graph_test.cpp)
target_link_libraries(schedule_graph_test PRIVATE ftlpu_compiler)
add_test(NAME schedule_graph_test COMMAND $<TARGET_FILE:schedule_graph_test>)
add_executable(schedule_plan_test tests/schedule_plan_test.cpp)
target_link_libraries(schedule_plan_test PRIVATE ftlpu_compiler)
add_test(NAME schedule_plan_test COMMAND $<TARGET_FILE:schedule_plan_test>)
add_executable(stream_fabric_scheduler_test
    tests/stream_fabric_scheduler_test.cpp)
target_link_libraries(stream_fabric_scheduler_test PRIVATE ftlpu_compiler)
add_test(NAME stream_fabric_scheduler_test
    COMMAND $<TARGET_FILE:stream_fabric_scheduler_test>)
add_executable(stream_route_plan_test tests/stream_route_plan_test.cpp)
target_link_libraries(stream_route_plan_test PRIVATE ftlpu_compiler)
add_test(NAME stream_route_plan_test COMMAND $<TARGET_FILE:stream_route_plan_test>)
add_executable(ffn_schedule_builders_test tests/ffn_schedule_builders_test.cpp)
add_executable(parametric_state_transport_test tests/parametric_state_transport_test.cpp)
target_link_libraries(parametric_state_transport_test PRIVATE ftlpu_compiler)
add_test(NAME parametric_state_transport_test COMMAND $<TARGET_FILE:parametric_state_transport_test>)
target_link_libraries(ffn_schedule_builders_test PRIVATE ftlpu_compiler)
add_test(NAME ffn_schedule_builders_test COMMAND $<TARGET_FILE:ffn_schedule_builders_test>)
add_test(NAME ffn_projection_affine_test
    COMMAND $<TARGET_FILE:ffn_schedule_builders_test> --affine-only)
add_executable(vxm_sequential_command_test tests/vxm_sequential_command_test.cpp)
target_link_libraries(vxm_sequential_command_test PRIVATE ftlpu_compiler)
add_test(NAME vxm_sequential_command_test COMMAND $<TARGET_FILE:vxm_sequential_command_test>)
add_executable(ffn_weight_tile_planner_test
    tests/ffn_weight_tile_planner_test.cpp)
target_link_libraries(ffn_weight_tile_planner_test PRIVATE ftlpu_compiler)
add_test(NAME ffn_weight_tile_planner_test
    COMMAND $<TARGET_FILE:ffn_weight_tile_planner_test>)
add_executable(mxm_execution_strategy_test
    tests/mxm_execution_strategy_test.cpp)
target_link_libraries(mxm_execution_strategy_test PRIVATE ftlpu_compiler)
add_test(NAME mxm_execution_strategy_test
    COMMAND $<TARGET_FILE:mxm_execution_strategy_test>)
add_executable(physical_memory_allocator_test tests/physical_memory_allocator_test.cpp)
add_executable(planar_access_test tests/planar_access_test.cpp)
target_include_directories(planar_access_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
add_test(NAME planar_access_test COMMAND $<TARGET_FILE:planar_access_test>)
add_executable(hold_page_traffic_test tests/hold_page_traffic_test.cpp)
target_include_directories(hold_page_traffic_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
add_test(NAME hold_page_traffic_test COMMAND $<TARGET_FILE:hold_page_traffic_test>)
add_executable(row_tile_plan_test tests/row_tile_plan_test.cpp)
target_include_directories(row_tile_plan_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
if(MSVC)
  target_compile_options(row_tile_plan_test PRIVATE /EHsc)
endif()
add_test(NAME row_tile_plan_test COMMAND $<TARGET_FILE:row_tile_plan_test>)
add_executable(panel_query_plan_test tests/panel_query_plan_test.cpp)
target_include_directories(panel_query_plan_test PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/../runtime/include
  ${CMAKE_CURRENT_SOURCE_DIR}/include ${FTLPU_CMODEL_DIR}/include)
if(MSVC)
  target_compile_options(panel_query_plan_test PRIVATE /EHsc)
endif()
add_test(NAME panel_query_plan_test COMMAND $<TARGET_FILE:panel_query_plan_test>)
add_executable(row_residency_test tests/row_residency_test.cpp)
target_include_directories(row_residency_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(row_residency_test PRIVATE ftlpu_software)
if(MSVC)
  target_compile_options(row_residency_test PRIVATE /EHsc)
endif()
add_test(NAME row_residency_test COMMAND $<TARGET_FILE:row_residency_test>)

# Use the compiler's JSON reader to consume physical input bindings. The
# standalone runtime variant can also consume the resulting TSV sidecar.
add_executable(row_stripe_io_test ../runtime/tests/runtime/row_stripe_io_test.cpp)
target_include_directories(row_stripe_io_test PRIVATE ${LLVM_INCLUDE_DIRS})
target_compile_definitions(row_stripe_io_test PRIVATE FTLPU_ROW_STRIPE_LLVM_JSON=1)
target_link_libraries(row_stripe_io_test PRIVATE LLVMSupport)
add_test(NAME row_stripe_io_test COMMAND $<TARGET_FILE:row_stripe_io_test>)
target_link_libraries(physical_memory_allocator_test PRIVATE ftlpu_compiler)
add_test(NAME physical_memory_allocator_test COMMAND $<TARGET_FILE:physical_memory_allocator_test>)
if(MSVC)
    target_compile_options(ftlpu_opt PRIVATE /EHsc)
    target_compile_options(ftlpu_compile PRIVATE /EHsc)
    target_compile_options(ftlpu_translate PRIVATE /EHsc)
endif()

if(Python3_Interpreter_FOUND)
    add_test(NAME smollm2_seq128_compile_test
        COMMAND ${Python3_EXECUTABLE} -B
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/smollm2_seq128_compile_test.py
            --compile $<TARGET_FILE:ftlpu_compile>
            --inspect $<TARGET_FILE:ftlpu_binary_inspect>
            --input ${CMAKE_CURRENT_SOURCE_DIR}/examples/smollm2_135m_decoder_layer/decoder_layer_seq128.kernel.mlir
            --target-config ${FTLPU_HARDWARE_CONFIG}
            --output-dir ${CMAKE_CURRENT_BINARY_DIR}/ftlpu_lower/seq128_compile)
    add_test(NAME direct_raw_macro_cli_test
        COMMAND ${Python3_EXECUTABLE} -B
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/direct_raw_macro_cli_test.py
            --opt $<TARGET_FILE:ftlpu_opt>
            --compile $<TARGET_FILE:ftlpu_compile>
            --translate $<TARGET_FILE:ftlpu_translate>
            --inspect $<TARGET_FILE:ftlpu_binary_inspect>
            --runtime-test $<TARGET_FILE:raw_macro_cli_replay_test>
            --numeric-test $<TARGET_FILE:compiled_vxm_sr_ffn_runtime_test>
            --target-config ${FTLPU_HARDWARE_CONFIG}
            --output-dir ${CMAKE_CURRENT_BINARY_DIR}/ftlpu_lower/direct_raw_macro_cli)
    # Keep the native compiler usable without the optional PyTorch environment.
    execute_process(
        COMMAND ${Python3_EXECUTABLE} -c "import pytest, numpy"
        RESULT_VARIABLE FTLPU_FRONTEND_TEST_DEPS
        OUTPUT_QUIET ERROR_QUIET)
    if(FTLPU_FRONTEND_TEST_DEPS EQUAL 0)
        if(FTLPU_HAS_NMX2_PROJECTION)
            add_test(NAME resident_ffn_geometry_test
                COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_SOURCE_DIR}/tests/resident_ffn_geometry_test.py
                    --compile $<TARGET_FILE:ftlpu_compile> --runner $<TARGET_FILE:compiled_stage_file_runner>
                    --target-config ${FTLPU_HARDWARE_CONFIG})
            set_tests_properties(resident_ffn_geometry_test PROPERTIES SKIP_RETURN_CODE 77)
        endif()
        if(FTLPU_HAS_NMX2_FFN)
            add_test(NAME native_bf16_head_matmul_test
                COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_SOURCE_DIR}/tests/head_matmul_streaming_runtime_test.py
                    --build-dir ${CMAKE_BINARY_DIR} --target-config ${FTLPU_HARDWARE_CONFIG}
                    --output-dir ${CMAKE_CURRENT_BINARY_DIR}/ftlpu_lower/native_bf16_head_matmul
                    --heads 2 --dim 32 --k 96)
            add_test(NAME resident_matmul_plan_test
                COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_SOURCE_DIR}/tests/resident_matmul_plan_test.py
                    --runner $<TARGET_FILE:compiled_stage_file_runner>
                    --opt $<TARGET_FILE:ftlpu_opt> --compile $<TARGET_FILE:ftlpu_compile> --target-config ${FTLPU_HARDWARE_CONFIG})
            add_test(NAME native_ffn_device_test
                COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_SOURCE_DIR}/tests/native_ffn_device_test.py
                    --compile $<TARGET_FILE:ftlpu_compile> --runner $<TARGET_FILE:compiled_stage_file_runner>
                    --target-config ${FTLPU_HARDWARE_CONFIG})
            add_test(NAME triton_native_device_test
                COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_SOURCE_DIR}/tests/triton_native_device_test.py
                    --compile $<TARGET_FILE:ftlpu_compile> --runner $<TARGET_FILE:compiled_stage_file_runner>
                    --opt $<TARGET_FILE:ftlpu_opt> --target-config ${FTLPU_HARDWARE_CONFIG})
            add_test(NAME triton_attention_device_test
                COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_SOURCE_DIR}/tests/triton_attention_device_test.py
                    --compile $<TARGET_FILE:ftlpu_compile> --runner $<TARGET_FILE:compiled_stage_file_runner>
                    --target-config ${FTLPU_HARDWARE_CONFIG})
            set_tests_properties(triton_attention_device_test PROPERTIES SKIP_RETURN_CODE 77)
            add_test(NAME triton_qwen_cache_device_test
                COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_SOURCE_DIR}/tests/triton_qwen_cache_device_test.py
                    --compile $<TARGET_FILE:ftlpu_compile> --runner $<TARGET_FILE:compiled_stage_file_runner>
                    --manifests ${CMAKE_CURRENT_SOURCE_DIR}/tests/Inputs --target-config ${FTLPU_HARDWARE_CONFIG})
            set_tests_properties(triton_qwen_cache_device_test PROPERTIES SKIP_RETURN_CODE 77)
            add_test(NAME triton_moe_reuse_device_test
                COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_SOURCE_DIR}/tests/triton_moe_experiment.py
                    --compiler $<TARGET_FILE:ftlpu_compile> --runner $<TARGET_FILE:ftlpu_moe_run>
                    --manifest ${CMAKE_CURRENT_SOURCE_DIR}/tests/Inputs/triton_moe_reuse.json
                    --target-config ${FTLPU_HARDWARE_CONFIG})
            add_test(NAME triton_moe_multi_panel_test
                COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_SOURCE_DIR}/tests/triton_moe_experiment.py
                    --compiler $<TARGET_FILE:ftlpu_compile> --runner $<TARGET_FILE:ftlpu_moe_run>
                    --manifest ${CMAKE_CURRENT_SOURCE_DIR}/tests/Inputs/triton_moe_reuse_64x64.json
                    --hidden 64 --intermediate 64 --target-config ${FTLPU_HARDWARE_CONFIG})
            add_test(NAME triton_qwen_decode_chain_test
                COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_SOURCE_DIR}/tests/triton_qwen_cache_device_test.py
                    --compile $<TARGET_FILE:ftlpu_compile> --runner $<TARGET_FILE:compiled_stage_file_runner>
                    --manifests ${CMAKE_CURRENT_SOURCE_DIR}/tests/Inputs --decode-steps 3
                    --target-config ${FTLPU_HARDWARE_CONFIG})
            set_tests_properties(triton_qwen_decode_chain_test PROPERTIES SKIP_RETURN_CODE 77)
            add_test(NAME native_moe_plan_test
                COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_SOURCE_DIR}/tests/native_moe_plan_test.py
                    --opt $<TARGET_FILE:ftlpu_opt> --compile $<TARGET_FILE:ftlpu_compile> --runner $<TARGET_FILE:ftlpu_moe_run>
                    --target-config ${FTLPU_HARDWARE_CONFIG})
            add_test(NAME native_moe_tile_test
                COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_SOURCE_DIR}/tests/native_moe_tile_test.py
                    --compile $<TARGET_FILE:ftlpu_compile> --runner $<TARGET_FILE:ftlpu_moe_run>
                    --target-config ${FTLPU_HARDWARE_CONFIG})
        endif()
        add_test(NAME hf_frontend_protocol_test
            COMMAND ${Python3_EXECUTABLE} -B -m pytest -q --capture=sys -p no:cacheprovider
                --basetemp ${CMAKE_CURRENT_BINARY_DIR}/hf_frontend_protocol_tmp
                ${CMAKE_CURRENT_SOURCE_DIR}/tests/frontend_bundle_test.py
                ${CMAKE_CURRENT_SOURCE_DIR}/tests/frontend_archive_bundle_test.py
                ${CMAKE_CURRENT_SOURCE_DIR}/tests/frontend_unified_test.py
                ${CMAKE_CURRENT_SOURCE_DIR}/tests/frontend_entry_test.py
                ${CMAKE_CURRENT_SOURCE_DIR}/tests/frontend_weights_test.py)
        set_tests_properties(hf_frontend_protocol_test PROPERTIES ENVIRONMENT "FTLPU_OPT=$<TARGET_FILE:ftlpu_opt>")
    endif()
    add_test(NAME macro_domain_lowering_test
        COMMAND ${Python3_EXECUTABLE} -B
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/macro_domain_lowering_test.py
            --compile $<TARGET_FILE:ftlpu_compile>
            --export $<TARGET_FILE:ftlpu_icu_program_export>
            --target-config ${FTLPU_HARDWARE_CONFIG}
            --output-dir ${CMAKE_CURRENT_BINARY_DIR}/ftlpu_lower/macro_domains)
    add_test(
        NAME model_test_entrypoint_test
        COMMAND ${Python3_EXECUTABLE} -B
            ${CMAKE_SOURCE_DIR}/tools/tests/test_run_model_tests.py)
    add_test(
        NAME attention_probability_layout_test
        COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/attention_probability_layout_test.py
            --tool $<TARGET_FILE:ftlpu_opt>
            --target-config ${FTLPU_HARDWARE_CONFIG}
            --output-dir ${CMAKE_CURRENT_BINARY_DIR}/ftlpu_lower/attention_probability_layout)
    add_test(
        NAME import_hf_decoder_layer_math_test
        COMMAND
            ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/import_hf_decoder_layer_math_test.py)
    add_test(
        NAME qwen2_5_1_5b_single_layer_decode_reference_test
        COMMAND
            ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/qwen2_5_1_5b_decode_reference_test.py)
    add_test(
        NAME qwen3_0_6b_single_layer_decode_reference_test
        COMMAND
            ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/qwen3_0_6b_decode_reference_test.py)
    add_test(
        NAME qwen3_0_6b_importer_test
        COMMAND
            ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/qwen3_0_6b_importer_test.py)
    add_test(
        NAME qwen3_5_gated_deltanet_reference_test
        COMMAND
            ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/qwen3_5_gated_deltanet_reference_test.py)
    add_test(
        NAME qwen3_5_importer_test
        COMMAND
            ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/qwen3_5_importer_test.py)
    add_test(
        NAME qwen3_moe_importer_test
        COMMAND
            ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/qwen3_moe_importer_test.py)
    add_test(
        NAME dense_decoder_family_importer_test
        COMMAND
            ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/dense_decoder_family_importer_test.py)
    add_test(
        NAME glm4_decoder_importer_test
        COMMAND
            ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/glm4_decoder_importer_test.py)
    add_test(
        NAME glm4_decoder_layout_test
        COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/glm4_decoder_layout_test.py
            --tool $<TARGET_FILE:ftlpu_opt>
            --target-config ${FTLPU_HARDWARE_CONFIG}
            --output-dir ${CMAKE_CURRENT_BINARY_DIR}/ftlpu_lower/glm4_layout)
    add_test(
        NAME dense_attention_ping_pong_test
        COMMAND
            ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/dense_attention_ping_pong_test.py
            --tool $<TARGET_FILE:ftlpu_opt>
            --target-config ${FTLPU_HARDWARE_CONFIG})
    add_test(
        NAME official_dense_reference_test
        COMMAND
            ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/official_dense_reference_test.py
            --tool $<TARGET_FILE:ftlpu_opt>
            --target-config ${FTLPU_HARDWARE_CONFIG})
    add_test(
        NAME build_hf_decoder_stack_paging_test
        COMMAND
            ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/build_hf_decoder_stack_paging_test.py)
    add_test(
        NAME qwen2_5_1_5b_decoder_layer_seq32_vector_ir_test
        COMMAND
            ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/qwen2_5_1_5b_decoder_layer_ir_test.py
            --tool $<TARGET_FILE:ftlpu_opt>
            --input ${CMAKE_CURRENT_SOURCE_DIR}/examples/qwen2_5_1_5b_decoder_layer/decoder_layer_seq32.kernel.mlir
            --target-config ${FTLPU_HARDWARE_CONFIG}
            --weight-bank 0
            --mxm-execution ws
            --seq-len 32
            --kv-cache-capacity 256
            --output-dir ${CMAKE_CURRENT_BINARY_DIR}/ftlpu_lower/qwen2_5_1_5b_decoder_layer)
    add_test(
        NAME qwen2_5_1_5b_decoder_layer_seq32_vector_weight_bank1_test
        COMMAND
            ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/qwen2_5_1_5b_decoder_layer_ir_test.py
            --tool $<TARGET_FILE:ftlpu_opt>
            --input ${CMAKE_CURRENT_SOURCE_DIR}/examples/qwen2_5_1_5b_decoder_layer/decoder_layer_seq32.kernel.mlir
            --target-config ${FTLPU_HARDWARE_CONFIG}
            --weight-bank 1
            --mxm-execution ws
            --seq-len 32
            --output-dir ${CMAKE_CURRENT_BINARY_DIR}/ftlpu_lower/qwen2_5_1_5b_paged)
    add_test(
        NAME qwen2_5_projection_rope_overlap_test
        COMMAND
            ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/qwen2_5_projection_rope_overlap_test.py
            --opt $<TARGET_FILE:ftlpu_opt>
            --input ${CMAKE_CURRENT_SOURCE_DIR}/examples/qwen2_5_1_5b_decoder_layer/decoder_layer_seq32.kernel.mlir
            --target-config ${FTLPU_HARDWARE_CONFIG}
            --output-dir ${CMAKE_CURRENT_BINARY_DIR}/ftlpu_lower/qwen2_5_projection_rope_overlap)
    add_custom_target(
        qwen2_5_1_5b_decoder_layer_pipeline
        COMMAND
            ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/qwen2_5_1_5b_decoder_layer_pipeline_test.py
            --opt $<TARGET_FILE:ftlpu_opt>
            --compile $<TARGET_FILE:ftlpu_compile>
            --input ${CMAKE_CURRENT_SOURCE_DIR}/examples/qwen2_5_1_5b_decoder_layer/decoder_layer_seq32.kernel.mlir
            --target-config ${FTLPU_HARDWARE_CONFIG}
            --weight-bank 0
            --kv-cache-capacity 256
            --output-dir ${CMAKE_CURRENT_BINARY_DIR}/ftlpu_lower/qwen2_5_1_5b_decoder_layer
        DEPENDS ftlpu_opt ftlpu_compile
        USES_TERMINAL)
    add_custom_target(
        qwen2_5_1_5b_decoder_layer_decode_cmodel_test
        COMMAND
            ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/qwen2_5_1_5b_decode_cmodel_test.py
            --opt $<TARGET_FILE:ftlpu_opt>
            --compile $<TARGET_FILE:ftlpu_compile>
            --runtime-test $<TARGET_FILE:compiled_qwen_real_decoder_layer_runtime_test>
            --icu-export $<TARGET_FILE:ftlpu_icu_program_export>
            --input ${CMAKE_CURRENT_SOURCE_DIR}/examples/qwen2_5_1_5b_decoder_layer/decoder_layer_seq32.kernel.mlir
            --target-config ${FTLPU_HARDWARE_CONFIG}
            --weight-bank 1
            --past-len 32
            --current-len 1
            --kv-cache-capacity 256
            --output-dir ${CMAKE_SOURCE_DIR}/results/qwen2_5_decoder_layer_decode
        DEPENDS
            ftlpu_opt
            ftlpu_compile
            compiled_qwen_real_decoder_layer_runtime_test
            ftlpu_icu_program_export
        USES_TERMINAL)
    add_custom_target(
        qwen3_0_6b_decoder_layer_prefill_pipeline
        COMMAND
            ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/qwen3_0_6b_decoder_layer_pipeline_test.py
            --opt $<TARGET_FILE:ftlpu_opt>
            --compile $<TARGET_FILE:ftlpu_compile>
            --input ${CMAKE_CURRENT_SOURCE_DIR}/examples/qwen3_0_6b_decoder_layer/decoder_layer_seq32.kernel.mlir
            --target-config ${FTLPU_HARDWARE_CONFIG}
            --weight-bank 1
            --output-dir ${CMAKE_CURRENT_BINARY_DIR}/ftlpu_lower/qwen3_0_6b_decoder_layer_prefill
        DEPENDS ftlpu_opt ftlpu_compile
        USES_TERMINAL)
    add_test(
        NAME lm_head_target_aware_tensor_ir_test
        COMMAND
            ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/lm_head_tensor_ir_test.py
            --tool $<TARGET_FILE:ftlpu_opt>
            --input ${CMAKE_CURRENT_SOURCE_DIR}/examples/lm_head/lm_head_128x576x4096.kernel.mlir
            --target-config ${FTLPU_HARDWARE_CONFIG}
            --output ${CMAKE_CURRENT_BINARY_DIR}/ftlpu_lower/lm_head/lm_head.tensor.mlir)
    if(EXISTS "${CMAKE_SOURCE_DIR}/.cache/hf/SmolLM2-135M/model.safetensors")
        add_test(
            NAME smollm2_135m_real_int8_lm_head_cmodel_test
            COMMAND
                ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/tests/smollm2_lm_head_binary_runtime_test.py
                --opt $<TARGET_FILE:ftlpu_opt>
                --translate $<TARGET_FILE:ftlpu_translate>
                --runtime-test $<TARGET_FILE:compiled_smollm2_lm_head_runtime_test>
                --model-dir ${CMAKE_SOURCE_DIR}/.cache/hf/SmolLM2-135M
                --target-config ${FTLPU_HARDWARE_CONFIG}
                --output-dir ${CMAKE_CURRENT_BINARY_DIR}/ftlpu_lower/smollm2_135m_lm_head)
        set_tests_properties(
            smollm2_135m_real_int8_lm_head_cmodel_test
            PROPERTIES TIMEOUT 900)
        add_custom_target(
            smollm2_135m_lm_head_pipeline
            COMMAND
                ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/tests/smollm2_lm_head_binary_runtime_test.py
                --opt $<TARGET_FILE:ftlpu_opt>
                --translate $<TARGET_FILE:ftlpu_translate>
                --runtime-test $<TARGET_FILE:compiled_smollm2_lm_head_runtime_test>
                --model-dir ${CMAKE_SOURCE_DIR}/.cache/hf/SmolLM2-135M
                --target-config ${FTLPU_HARDWARE_CONFIG}
                --output-dir ${CMAKE_CURRENT_BINARY_DIR}/ftlpu_lower/smollm2_135m_lm_head
            DEPENDS
                ftlpu_opt
                ftlpu_translate
                compiled_smollm2_lm_head_runtime_test
            USES_TERMINAL)
    endif()
    add_test(
        NAME schedule_verifier_overlap_test
        COMMAND
            ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/schedule_verifier_test.py
            --tool $<TARGET_FILE:ftlpu_opt>
            --input ${CMAKE_CURRENT_SOURCE_DIR}/tests/Inputs/schedule_resource_overlap.mlir
            --output ${CMAKE_CURRENT_BINARY_DIR}/ftlpu_lower/schedule_verifier/invalid.mlir)
    add_test(
        NAME smollm2_135m_ffn_kernel_to_stream_ir_test
        COMMAND
            ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/kernel_ffn_ir_test.py
            --tool $<TARGET_FILE:ftlpu_opt> --compile $<TARGET_FILE:ftlpu_compile> --mode paged
            --input ${CMAKE_CURRENT_SOURCE_DIR}/examples/smollm2_135m_ffn/ffn.kernel.mlir
            --output-dir ${CMAKE_CURRENT_BINARY_DIR}/ftlpu_lower/smollm2_135m_ffn)
    add_test(
        NAME generic_w8a16_bf16_ffn_lowering_test
        COMMAND
            ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/kernel_ffn_ir_test.py
            --tool $<TARGET_FILE:ftlpu_opt> --compile $<TARGET_FILE:ftlpu_compile> --mode resident
            --input ${CMAKE_CURRENT_SOURCE_DIR}/examples/w8a16_ffn/ffn_32x64x128x64_bf16.kernel.mlir
            --output-dir ${CMAKE_CURRENT_BINARY_DIR}/ftlpu_lower/generic_w8a16_bf16_ffn_32x64x128x64)
    add_test(NAME lpu_target_bandwidth_test
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/target_bandwidth_test.py
                $<TARGET_FILE:ftlpu_opt>)
    add_test(
        NAME lpu_target_configuration_lowering_test
        COMMAND
            ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/target_configuration_test.py
            --tool $<TARGET_FILE:ftlpu_opt>
            --input ${CMAKE_CURRENT_SOURCE_DIR}/examples/w8a16_ffn/ffn_32x64x128x64_bf16.kernel.mlir
            --hardware-config ${FTLPU_HARDWARE_CONFIG}
            --target-config ${CMAKE_CURRENT_SOURCE_DIR}/examples/targets/exploration_40_streams.json
            --output-dir ${CMAKE_CURRENT_BINARY_DIR}/ftlpu_lower/lpu_target_configuration)
    add_test(
        NAME mem_group_configuration_lowering_test
        COMMAND
            ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/mem_group_configuration_test.py
            --tool $<TARGET_FILE:ftlpu_opt>
            --input ${CMAKE_CURRENT_SOURCE_DIR}/examples/w8a16_ffn/ffn_32x64x128x64_bf16.kernel.mlir
            --hardware-config ${FTLPU_HARDWARE_CONFIG}
            --output-dir ${CMAKE_CURRENT_BINARY_DIR}/ftlpu_lower/mem_group_configuration)
    add_test(
        NAME w8a16_ffn_mtile_weight_reuse_test
        COMMAND
            ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/w8a16_ffn_mtile_weight_reuse_test.py
            --tool $<TARGET_FILE:ftlpu_opt>
            --input ${CMAKE_CURRENT_SOURCE_DIR}/examples/w8a16_ffn/ffn_128x64x128x64.kernel.mlir
            --output ${CMAKE_CURRENT_BINARY_DIR}/ftlpu_lower/w8a16_ffn_mtile_weight_reuse/ffn.schedule.mlir
            --target-config ${FTLPU_HARDWARE_CONFIG})
    add_test(
        NAME vxm_sr_ffn_binary_runtime_test
        COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/vxm_sr_ffn_binary_runtime_test.py
            --compile $<TARGET_FILE:ftlpu_compile>
            --runtime-test $<TARGET_FILE:compiled_vxm_sr_ffn_runtime_test>
            --input ${CMAKE_CURRENT_SOURCE_DIR}/examples/w8a16_ffn/ffn_32x64x128x64_bf16.kernel.mlir
            --output-dir ${CMAKE_CURRENT_BINARY_DIR}/ftlpu_lower/vxm_sr_ffn
            --target-config ${FTLPU_HARDWARE_CONFIG})
    add_test(NAME logical_weight_paging_test
        COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/logical_weight_paging_test.py
            --compile $<TARGET_FILE:ftlpu_compile>
            --graph-compile $<TARGET_FILE:ftlpu_graph_compile>
            --target-config ${FTLPU_HARDWARE_CONFIG}
            --output-dir ${CMAKE_CURRENT_BINARY_DIR}/ftlpu_lower/logical_weight_paging)
    add_test(NAME distributed_projection_staging_runtime_test
        COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/distributed_projection_staging_runtime_test.py
            --compile $<TARGET_FILE:ftlpu_compile>
            --graph-compile $<TARGET_FILE:ftlpu_graph_compile>
            --runner $<TARGET_FILE:compiled_stage_file_runner>
            --target-config ${FTLPU_HARDWARE_CONFIG}
            --output-dir ${CMAKE_CURRENT_BINARY_DIR}/ftlpu_lower/distributed_projection_staging)
    add_test(NAME chain_vxm_gates_runtime_test
        COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/chain_vxm_gates_runtime_test.py
            --compile $<TARGET_FILE:ftlpu_compile>
            --graph-compile $<TARGET_FILE:ftlpu_graph_compile>
            --runner $<TARGET_FILE:compiled_stage_file_runner>
            --target-config ${FTLPU_HARDWARE_CONFIG}
            --output-dir ${CMAKE_CURRENT_BINARY_DIR}/ftlpu_lower/chain_gates)
    add_test(NAME chain_vxm_gates_fp32_softplus_runtime_test
        COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/chain_vxm_gates_runtime_test.py
            --compile $<TARGET_FILE:ftlpu_compile>
            --graph-compile $<TARGET_FILE:ftlpu_graph_compile>
            --runner $<TARGET_FILE:compiled_stage_file_runner>
            --target-config ${FTLPU_HARDWARE_CONFIG}
            --log-softplus --token-halves --fp32-ingress
            --output-dir ${CMAKE_CURRENT_BINARY_DIR}/ftlpu_lower/chain_gates_fp32_softplus)
    add_test(NAME chain_vxm_gates_paired_recurrence_runtime_test
        COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/chain_vxm_gates_runtime_test.py
            --compile $<TARGET_FILE:ftlpu_compile>
            --graph-compile $<TARGET_FILE:ftlpu_graph_compile>
            --runner $<TARGET_FILE:compiled_stage_file_runner>
            --target-config ${FTLPU_HARDWARE_CONFIG}
            --log-softplus --token-halves --fp32-ingress --decay-factor
            --paired-projections --with-recurrence
            --output-dir ${CMAKE_CURRENT_BINARY_DIR}/ftlpu_lower/chain_gates_paired_recurrence)
    add_test(NAME chain_vxm_gates_chunkwise_prefix_runtime_test
        COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/chain_vxm_gates_runtime_test.py
            --compile $<TARGET_FILE:ftlpu_compile>
            --graph-compile $<TARGET_FILE:ftlpu_graph_compile>
            --runner $<TARGET_FILE:compiled_stage_file_runner>
            --target-config ${FTLPU_HARDWARE_CONFIG}
            --log-softplus --token-halves --fp32-ingress
            --paired-projections --with-prefix
            --output-dir ${CMAKE_CURRENT_BINARY_DIR}/ftlpu_lower/chain_gates_chunkwise_prefix)
    set_tests_properties(chain_vxm_gates_fp32_softplus_runtime_test
        chain_vxm_gates_chunkwise_prefix_runtime_test
        chain_vxm_gates_paired_recurrence_runtime_test PROPERTIES
        ENVIRONMENT "FTLPU_FILE_RUNNER_MODEL_SESSION=1")
    add_test(NAME projection_conv_chunk_views_seq64_runtime_test
        COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/projection_conv_direct_view_runtime_test.py
            --compile $<TARGET_FILE:ftlpu_compile>
            --graph-compile $<TARGET_FILE:ftlpu_graph_compile>
            --runner $<TARGET_FILE:compiled_stage_file_runner>
            --target-config ${FTLPU_HARDWARE_CONFIG}
            --channels 2048 --seq-len 64 --wide-sxm
            --output-dir ${CMAKE_CURRENT_BINARY_DIR}/ftlpu_lower/projection_conv_chunk_views_seq64)
    if(FTLPU_HARDWARE_CONFIG STREQUAL "${FTLPU_CMODEL_DIR}/config/ftlpu-lpu32.json")
        set(handoff_fixture ${CMAKE_CURRENT_BINARY_DIR}/ftlpu_lower/projection_conv_chunk_views_seq64)
        set_tests_properties(projection_conv_chunk_views_seq64_runtime_test PROPERTIES
            FIXTURES_SETUP projection_conv_chunk_views_seq64)
        add_test(NAME packed_projection_plan_replay_test
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/packed_projection_plan_replay_test.py
                --opt $<TARGET_FILE:ftlpu_opt> --compiler $<TARGET_FILE:ftlpu_compile>
                --runner $<TARGET_FILE:compiled_stage_file_runner> --target ${FTLPU_HARDWARE_CONFIG})
        add_test(NAME striped_projection_plan_test
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/striped_projection_plan_test.py
                --opt $<TARGET_FILE:ftlpu_opt> --compiler $<TARGET_FILE:ftlpu_compile>
                --runner $<TARGET_FILE:compiled_stage_file_runner> --target-config ${FTLPU_HARDWARE_CONFIG}
                --output-dir ${CMAKE_CURRENT_BINARY_DIR}/ftlpu_lower/striped_projection_plan)
        add_test(NAME online_attention_plan_replay_test
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/online_attention_plan_replay_test.py
                --build-dir ${CMAKE_BINARY_DIR} --runner $<TARGET_FILE:compiled_stage_file_runner>
                --target-config ${FTLPU_HARDWARE_CONFIG})
        add_test(NAME block_fp8_product_plan_test
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/block_fp8_product_plan_test.py
                --opt $<TARGET_FILE:ftlpu_opt> --compiler $<TARGET_FILE:ftlpu_compile>
                --runner $<TARGET_FILE:compiled_stage_file_runner> --target-config ${FTLPU_HARDWARE_CONFIG}
                --output-dir ${CMAKE_CURRENT_BINARY_DIR}/ftlpu_lower/block_fp8_product_plan)
        add_test(NAME flash_port_plan_test
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/flash_port_plan_test.py
                --opt $<TARGET_FILE:ftlpu_opt> --compiler $<TARGET_FILE:ftlpu_compile>
                --runner $<TARGET_FILE:compiled_stage_file_runner> --target-config ${FTLPU_HARDWARE_CONFIG}
                --output-dir ${CMAKE_CURRENT_BINARY_DIR}/ftlpu_lower/flash_port_plan)
        add_test(NAME plan_scalar_column_reduction_test
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/plan_scalar_column_reduction_test.py
                --opt $<TARGET_FILE:ftlpu_opt> --compiler $<TARGET_FILE:ftlpu_compile>
                --runner $<TARGET_FILE:compiled_stage_file_runner> --target ${FTLPU_HARDWARE_CONFIG}
                --out ${CMAKE_CURRENT_BINARY_DIR}/ftlpu_lower/scalar_column_reduction)
        add_test(NAME scalar_pack_projection_replay_test
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/scalar_pack_projection_replay_test.py
                --opt $<TARGET_FILE:ftlpu_opt> --compiler $<TARGET_FILE:ftlpu_compile>
                --runner $<TARGET_FILE:compiled_stage_file_runner> --exporter $<TARGET_FILE:ftlpu_icu_program_export>
                --target ${FTLPU_HARDWARE_CONFIG}
                --out ${CMAKE_CURRENT_BINARY_DIR}/ftlpu_lower/scalar_pack_projection)
        add_test(NAME scalar_rsqrt_projection_replay_test
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/scalar_pack_projection_replay_test.py
                --opt $<TARGET_FILE:ftlpu_opt> --compiler $<TARGET_FILE:ftlpu_compile>
                --runner $<TARGET_FILE:compiled_stage_file_runner> --exporter $<TARGET_FILE:ftlpu_icu_program_export>
                --target ${FTLPU_HARDWARE_CONFIG} --normalize
                --out ${CMAKE_CURRENT_BINARY_DIR}/ftlpu_lower/scalar_rsqrt_projection)
        add_test(NAME plan_joined_words_replay_test
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/plan_scalar_row_replay_test.py
                --opt $<TARGET_FILE:ftlpu_opt> --compiler $<TARGET_FILE:ftlpu_compile>
                --runner $<TARGET_FILE:compiled_stage_file_runner> --exporter $<TARGET_FILE:ftlpu_icu_program_export>
                --target ${FTLPU_HARDWARE_CONFIG} --joined-words
                --out ${CMAKE_CURRENT_BINARY_DIR}/ftlpu_lower/plan_joined_words)
        foreach(operation IN ITEMS multiply subtract)
            add_test(NAME plan_scalar_row_${operation}_replay_test
                COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/plan_scalar_row_replay_test.py
                    --opt $<TARGET_FILE:ftlpu_opt> --compiler $<TARGET_FILE:ftlpu_compile>
                    --runner $<TARGET_FILE:compiled_stage_file_runner> --exporter $<TARGET_FILE:ftlpu_icu_program_export>
                    --target ${FTLPU_HARDWARE_CONFIG} --operation ${operation}
                    --out ${CMAKE_CURRENT_BINARY_DIR}/ftlpu_lower/scalar_row_${operation})
        endforeach()
        add_test(NAME native_plan_replay_test
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/native_plan_replay_test.py
                --opt $<TARGET_FILE:ftlpu_opt>
                --kernel ${CMAKE_CURRENT_SOURCE_DIR}/tests/Inputs/kernel_matmul_lifetime.mlir --target ${FTLPU_HARDWARE_CONFIG})
        add_test(NAME normalization_handoff_plan_test
            COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/tests/normalization_handoff_plan_test.py
                --compile $<TARGET_FILE:ftlpu_compile> --opt $<TARGET_FILE:ftlpu_opt>
                --target-config ${FTLPU_HARDWARE_CONFIG}
                --kernel ${handoff_fixture}/kernel.mlir --plan ${handoff_fixture}/plan.mlir
                --output-dir ${handoff_fixture}/plan_verification)
        set_tests_properties(normalization_handoff_plan_test PROPERTIES
            FIXTURES_REQUIRED projection_conv_chunk_views_seq64)
        add_test(NAME connected_plan_replay_test
            COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/tests/connected_plan_replay_test.py
                --compiler $<TARGET_FILE:ftlpu_compile>
                --runner $<TARGET_FILE:compiled_stage_file_runner>
                --exporter $<TARGET_FILE:ftlpu_icu_program_export>
                --target ${FTLPU_HARDWARE_CONFIG} --kernel ${handoff_fixture}/kernel.mlir
                --reference ${handoff_fixture} --output-dir ${handoff_fixture}/separate_passes)
        set_tests_properties(connected_plan_replay_test PROPERTIES
            FIXTURES_REQUIRED projection_conv_chunk_views_seq64)
        set(relay_fixture ${CMAKE_CURRENT_BINARY_DIR}/ftlpu_lower/projection_conv_peer_relay_seq64)
        add_test(NAME projection_conv_peer_relay_runtime_test
            COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/tests/projection_conv_direct_view_runtime_test.py
                --compile $<TARGET_FILE:ftlpu_compile> --graph-compile $<TARGET_FILE:ftlpu_graph_compile>
                --runner $<TARGET_FILE:compiled_stage_file_runner> --target-config ${FTLPU_HARDWARE_CONFIG}
                --channels 256 --seq-len 64 --wide-sxm --repeated-public-word --output-dir ${relay_fixture})
        set_tests_properties(projection_conv_peer_relay_runtime_test PROPERTIES FIXTURES_SETUP projection_conv_peer_relay)
        add_test(NAME connected_peer_relay_replay_test
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/connected_plan_replay_test.py
                --compiler $<TARGET_FILE:ftlpu_compile> --runner $<TARGET_FILE:compiled_stage_file_runner>
                --exporter $<TARGET_FILE:ftlpu_icu_program_export> --target ${FTLPU_HARDWARE_CONFIG}
                --kernel ${relay_fixture}/kernel.mlir --reference ${relay_fixture}
                --output-dir ${relay_fixture}/separate_passes --require-peer-relay)
        set_tests_properties(connected_peer_relay_replay_test PROPERTIES FIXTURES_REQUIRED projection_conv_peer_relay)
        add_test(NAME connected_sxm_unpack_replay_test
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/parametric_partial_view_runtime_test.py
                --build-dir ${CMAKE_BINARY_DIR} --target-config ${FTLPU_HARDWARE_CONFIG}
                --output-dir ${CMAKE_CURRENT_BINARY_DIR}/ftlpu_lower/source_sxm_unpack --require-source-unpack)
        add_test(NAME connected_engram_gate_runtime_test
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/deepseek_v41_engram_test.py
                --gate-only --tokens 32 --hidden 128 --build-dir ${CMAKE_BINARY_DIR}
                --target-config ${FTLPU_HARDWARE_CONFIG}
                --output-dir ${CMAKE_CURRENT_BINARY_DIR}/ftlpu_lower/engram_gate)
    endif()
    foreach(conv_channels IN ITEMS 64 2048)
        add_test(NAME chain_vxm_conv_${conv_channels}_runtime_test
            COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/tests/chain_vxm_conv_runtime_test.py
                --compile $<TARGET_FILE:ftlpu_compile>
                --graph-compile $<TARGET_FILE:ftlpu_graph_compile>
                --runner $<TARGET_FILE:compiled_stage_file_runner>
                --target-config ${FTLPU_HARDWARE_CONFIG}
                --channels ${conv_channels}
                --output-dir ${CMAKE_CURRENT_BINARY_DIR}/ftlpu_lower/chain_conv_${conv_channels})
    endforeach()
    add_test(NAME chain_vxm_conv_none_runtime_test
        COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/chain_vxm_conv_runtime_test.py
            --compile $<TARGET_FILE:ftlpu_compile>
            --graph-compile $<TARGET_FILE:ftlpu_graph_compile>
            --runner $<TARGET_FILE:compiled_stage_file_runner>
            --target-config ${FTLPU_HARDWARE_CONFIG}
            --activation none
            --output-dir ${CMAKE_CURRENT_BINARY_DIR}/ftlpu_lower/chain_conv_none)
    add_test(
        NAME chain_vxm_rmsnorm_runtime_test
        COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/chain_vxm_rmsnorm_runtime_test.py
            --compile $<TARGET_FILE:ftlpu_compile>
            --runner $<TARGET_FILE:compiled_stage_file_runner>
            --target-config ${FTLPU_HARDWARE_CONFIG}
            --output-dir ${CMAKE_CURRENT_BINARY_DIR}/ftlpu_lower/chain_vxm_rmsnorm)
    add_test(
        NAME smollm2_135m_ffn_binary_cmodel_runtime_test
        COMMAND
            ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/smollm2_135m_ffn_binary_runtime_test.py
            --compile $<TARGET_FILE:ftlpu_compile>
            --runner $<TARGET_FILE:compiled_stage_file_runner>
            --input ${CMAKE_CURRENT_SOURCE_DIR}/examples/smollm2_135m_ffn/ffn.kernel.mlir
            --output-dir ${CMAKE_CURRENT_BINARY_DIR}/ftlpu_lower/smollm2_135m_ffn_binary_runtime
            --target-config ${FTLPU_HARDWARE_CONFIG})
    add_test(
        NAME qwen3_moe_expert_ffn_seq32_cmodel_test
        COMMAND
            ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/smollm2_135m_ffn_binary_runtime_test.py
            --compile $<TARGET_FILE:ftlpu_compile>
            --runner $<TARGET_FILE:compiled_stage_file_runner>
            --input ${CMAKE_CURRENT_SOURCE_DIR}/examples/qwen3_moe_30b_a3b/expert_ffn_seq32.kernel.mlir
            --output-dir ${CMAKE_CURRENT_BINARY_DIR}/ftlpu_lower/qwen3_moe_expert_ffn_seq32
            --target-config ${FTLPU_HARDWARE_CONFIG})
    set_tests_properties(qwen3_moe_expert_ffn_seq32_cmodel_test
        PROPERTIES TIMEOUT 900)
    add_test(
        NAME smollm2_135m_ffn_native_raw_macro_binary_cmodel_runtime_test
        COMMAND
            ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/smollm2_135m_ffn_binary_runtime_test.py
            --compile $<TARGET_FILE:ftlpu_compile>
            --runner $<TARGET_FILE:compiled_stage_file_runner>
            --input ${CMAKE_CURRENT_SOURCE_DIR}/examples/smollm2_135m_ffn/ffn.kernel.mlir
            --output-dir ${CMAKE_CURRENT_BINARY_DIR}/ftlpu_lower/smollm2_135m_ffn_native_raw_macro_binary_runtime
            --target-config ${FTLPU_HARDWARE_CONFIG}
            --raw-macro)
    add_test(
        NAME smollm2_135m_ffn_seq128_binary_cmodel_runtime_test
        COMMAND
            ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/smollm2_135m_ffn_binary_runtime_test.py
            --compile $<TARGET_FILE:ftlpu_compile>
            --runner $<TARGET_FILE:compiled_stage_file_runner>
            --input ${CMAKE_CURRENT_SOURCE_DIR}/examples/smollm2_135m_ffn/ffn_seq128.kernel.mlir
            --output-dir ${CMAKE_CURRENT_BINARY_DIR}/ftlpu_lower/smollm2_135m_ffn_seq128_binary_runtime
            --target-config ${FTLPU_HARDWARE_CONFIG})
    add_test(
        NAME smollm2_135m_attention_kernel_ir_test
        COMMAND
            ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/smollm2_135m_attention_kernel_ir_test.py
            --tool $<TARGET_FILE:ftlpu_opt>
            --input ${CMAKE_CURRENT_SOURCE_DIR}/examples/smollm2_135m_attention/attention_seq128.kernel.mlir
            --output ${CMAKE_CURRENT_BINARY_DIR}/ftlpu_lower/smollm2_135m_attention/kernel/attention.kernel.mlir)
    add_test(
        NAME smollm2_135m_attention_kernel_to_tensor_ir_test
        COMMAND
            ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/smollm2_135m_attention_tensor_ir_test.py
            --tool $<TARGET_FILE:ftlpu_opt> --target-config ${FTLPU_HARDWARE_CONFIG}
            --input ${CMAKE_CURRENT_SOURCE_DIR}/examples/smollm2_135m_attention/attention_seq128.kernel.mlir
            --output ${CMAKE_CURRENT_BINARY_DIR}/ftlpu_lower/smollm2_135m_attention/tensor/attention.tensor.mlir)
    add_test(
        NAME tensor_attention_graph_verifier_test
        COMMAND
            ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/tensor_attention_graph_verifier_test.py
            --tool $<TARGET_FILE:ftlpu_opt>
            --input ${CMAKE_CURRENT_SOURCE_DIR}/tests/Inputs/tensor_attention_incomplete.mlir
            --output ${CMAKE_CURRENT_BINARY_DIR}/ftlpu_lower/tensor_attention_graph_verifier/invalid.mlir)
    add_test(
        NAME smollm2_135m_attention_kernel_to_stream_ir_test
        COMMAND
            ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/smollm2_135m_attention_stream_ir_test.py
            --tool $<TARGET_FILE:ftlpu_opt> --target-config ${FTLPU_HARDWARE_CONFIG}
            --input ${CMAKE_CURRENT_SOURCE_DIR}/examples/smollm2_135m_attention/attention_seq128.kernel.mlir
            --output ${CMAKE_CURRENT_BINARY_DIR}/ftlpu_lower/smollm2_135m_attention/stream/attention.stream.mlir)
    add_test(
        NAME smollm2_attention_binary_cmodel_runtime_test
        COMMAND
            ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/smollm2_attention_binary_runtime_test.py
            --opt $<TARGET_FILE:ftlpu_opt>
            --translate $<TARGET_FILE:ftlpu_translate>
            --runtime-test $<TARGET_FILE:compiled_smollm2_attention_runtime_test>
            --input ${CMAKE_CURRENT_SOURCE_DIR}/examples/smollm2_135m_attention/attention_seq128.kernel.mlir
            --output-dir ${CMAKE_CURRENT_BINARY_DIR}/ftlpu_lower/smollm2_attention_binary_runtime
            --target-config ${FTLPU_HARDWARE_CONFIG}
            --attention-schedule fused)
    add_test(
        NAME smollm2_decoder_layer_binary_cmodel_runtime_test
        COMMAND
            ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/smollm2_decoder_layer_binary_runtime_test.py
            --opt $<TARGET_FILE:ftlpu_opt>
            --translate $<TARGET_FILE:ftlpu_translate>
            --runtime-test $<TARGET_FILE:compiled_smollm2_decoder_layer_runtime_test>
            --input ${CMAKE_CURRENT_SOURCE_DIR}/examples/smollm2_135m_decoder_layer/decoder_layer_seq128.kernel.mlir
            --target-config ${FTLPU_HARDWARE_CONFIG}
            --output-dir ${CMAKE_CURRENT_BINARY_DIR}/ftlpu_lower/smollm2_decoder_layer_binary_runtime)
    add_custom_target(
        smollm2_decoder_layer_pipeline
        COMMAND
            ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/smollm2_decoder_layer_binary_runtime_test.py
            --opt $<TARGET_FILE:ftlpu_opt>
            --translate $<TARGET_FILE:ftlpu_translate>
            --runtime-test $<TARGET_FILE:compiled_smollm2_decoder_layer_runtime_test>
            --input ${CMAKE_CURRENT_SOURCE_DIR}/examples/smollm2_135m_decoder_layer/decoder_layer_seq128.kernel.mlir
            --target-config ${FTLPU_HARDWARE_CONFIG}
            --output-dir ${CMAKE_CURRENT_BINARY_DIR}/ftlpu_lower/smollm2_decoder_layer_pipeline
            --trace
            --render
        DEPENDS
            ftlpu_opt
            ftlpu_translate
            compiled_smollm2_decoder_layer_runtime_test
        USES_TERMINAL)
    add_test(
        NAME schedule_wave_compression_test
        COMMAND
            ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/schedule_wave_compression_test.py
            --opt $<TARGET_FILE:ftlpu_opt>
            --input ${CMAKE_CURRENT_SOURCE_DIR}/tests/schedule_wave_compression.mlir
            --target-config ${FTLPU_HARDWARE_CONFIG}
            --output ${CMAKE_CURRENT_BINARY_DIR}/ftlpu_lower/schedule_wave_compression/command.mlir)
    add_test(
        NAME mem_macro_blocked_outer_test
        COMMAND
            ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/mem_macro_blocked_outer_test.py
            --opt $<TARGET_FILE:ftlpu_opt>
            --input ${CMAKE_CURRENT_SOURCE_DIR}/tests/Inputs/mem_macro_blocked_outer.schedule.mlir
            --target-config ${FTLPU_HARDWARE_CONFIG}
            --output-dir ${CMAKE_CURRENT_BINARY_DIR}/ftlpu_lower/mem_macro_blocked_outer)
    add_test(
        NAME kernel_matmul_320_to_ftlpu_kernel_mlir_test
        COMMAND
            ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/kernel_matmul_mlir_test.py
            --tool $<TARGET_FILE:ftlpu_opt>
            --input ${CMAKE_CURRENT_SOURCE_DIR}/examples/iree_frontend/simple_kernel.mlir
            --output ${CMAKE_CURRENT_BINARY_DIR}/ftlpu_lower/kernel_matmul_320_to_ftlpu_kernel/matmul_320.kernel.mlir)
      add_test(
          NAME depthwise_conv1d_direct_lowering_test
        COMMAND
            ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/depthwise_conv1d_direct_lowering_test.py
            --tool $<TARGET_FILE:ftlpu_opt>
            --input ${CMAKE_CURRENT_SOURCE_DIR}/tests/Inputs/depthwise_conv1d_kernel4.kernel.mlir
              --output-dir ${CMAKE_CURRENT_BINARY_DIR}/ftlpu_lower/depthwise_conv1d_direct)
    add_test(
        NAME depthwise_conv1d_binary_runtime_test
        COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/depthwise_conv1d_binary_runtime_test.py
            --compile $<TARGET_FILE:ftlpu_compile>
            --runtime-test $<TARGET_FILE:compiled_depthwise_conv1d_runtime_test>
            --input ${CMAKE_CURRENT_SOURCE_DIR}/tests/Inputs/depthwise_conv1d_kernel4.kernel.mlir
            --output-dir ${CMAKE_CURRENT_BINARY_DIR}/ftlpu_lower/depthwise_conv1d_runtime)
      add_test(
          NAME gated_delta_rule_ir_lowering_test
          COMMAND
              ${Python3_EXECUTABLE}
              ${CMAKE_CURRENT_SOURCE_DIR}/tests/gated_delta_rule_ir_lowering_test.py
              --tool $<TARGET_FILE:ftlpu_opt>
              --input ${CMAKE_CURRENT_SOURCE_DIR}/tests/Inputs/gated_delta_rule.kernel.mlir
              --output-dir ${CMAKE_CURRENT_BINARY_DIR}/ftlpu_lower/gated_delta_rule)
        add_test(NAME gated_delta_rule_plan_replay_test
          COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/gated_delta_rule_plan_replay_test.py
            --opt $<TARGET_FILE:ftlpu_opt> --compiler $<TARGET_FILE:ftlpu_compile>
            --runner $<TARGET_FILE:compiled_stage_file_runner>
            --input ${CMAKE_CURRENT_SOURCE_DIR}/tests/Inputs/gated_delta_rule.kernel.mlir
            --target-config ${FTLPU_HARDWARE_CONFIG} --export-icu $<TARGET_FILE:ftlpu_icu_program_export>
            --output-dir ${CMAKE_CURRENT_BINARY_DIR}/ftlpu_lower/gdn_replay)
        add_test(NAME gated_delta_rule_binary_runtime_test
          COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/gated_delta_rule_binary_runtime_test.py
            --compile $<TARGET_FILE:ftlpu_compile>
            --graph-compile $<TARGET_FILE:ftlpu_graph_compile>
            --runner $<TARGET_FILE:compiled_stage_file_runner>
            --runtime-test $<TARGET_FILE:compiled_gated_delta_rule_runtime_test>
            --input ${CMAKE_CURRENT_SOURCE_DIR}/tests/Inputs/gated_delta_rule.kernel.mlir
            --output-dir ${CMAKE_CURRENT_BINARY_DIR}/ftlpu_lower/gated_delta_rule_runtime)
        add_test(NAME gdn_native_chunkwise_test
          COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/gdn_native_chunkwise_test.py
            --runner $<TARGET_FILE:gdn_native_chunkwise_test>
            --output-dir ${CMAKE_CURRENT_BINARY_DIR}/ftlpu_lower/gdn_native_chunkwise)
        set_tests_properties(gdn_native_chunkwise_test PROPERTIES TIMEOUT 600)
        add_test(NAME gdn_native_chunkwise_seq32_test
          COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/gdn_native_chunkwise_test.py
            --runner $<TARGET_FILE:gdn_native_chunkwise_test>
            --tokens 32
            --output-dir ${CMAKE_CURRENT_BINARY_DIR}/ftlpu_lower/gdn_native_chunkwise_seq32)
        set_tests_properties(gdn_native_chunkwise_seq32_test PROPERTIES TIMEOUT 600)
        add_test(NAME gdn_connected_chunkwise_seq32_test
          COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/gated_delta_chunkwise_runtime_test.py
            --opt $<TARGET_FILE:ftlpu_opt>
            --compile $<TARGET_FILE:ftlpu_compile>
            --graph-compile $<TARGET_FILE:ftlpu_graph_compile>
            --runner $<TARGET_FILE:compiled_stage_file_runner>
            --target-config ${CMAKE_CURRENT_SOURCE_DIR}/../../FTLPU-CMODEL/config/ftlpu-lpu32.json
            --tokens 32 --head-dim 128
            --output-dir ${CMAKE_CURRENT_BINARY_DIR}/ftlpu_lower/gdn_connected_chunkwise_seq32)
        set_tests_properties(gdn_connected_chunkwise_seq32_test PROPERTIES TIMEOUT 600)
        add_test(NAME gdn_chunkwise_native_solve_oracle_integration_test
          COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/gdn_chunkwise_native_solve_integration_test.py
            --runner $<TARGET_FILE:gdn_vector32_solve_system_test>
            --output-dir ${CMAKE_CURRENT_BINARY_DIR}/ftlpu_lower/gdn_native_solve_oracle_integration)
        add_test(NAME gated_delta_chunkwise_reference_test
          COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/gated_delta_chunkwise_runtime_test.py
            --compile $<TARGET_FILE:ftlpu_compile>
            --graph-compile $<TARGET_FILE:ftlpu_graph_compile>
            --runner $<TARGET_FILE:compiled_stage_file_runner>
            --target-config ${CMAKE_CURRENT_SOURCE_DIR}/../../FTLPU-CMODEL/config/ftlpu-lpu32.json
            --output-dir ${CMAKE_CURRENT_BINARY_DIR}/ftlpu_lower/gated_delta_chunkwise_reference
            --tokens 64 --head-dim 128 --reference-only)
        add_test(NAME resident_layout_bridge_runtime_test
          COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/resident_layout_bridge_runtime_test.py
            --target-config ${FTLPU_HARDWARE_CONFIG}
            --compile $<TARGET_FILE:ftlpu_compile>
            --runner $<TARGET_FILE:compiled_stage_file_runner>
            --output-dir ${CMAKE_CURRENT_BINARY_DIR}/ftlpu_lower/resident_layout_bridge)
        add_test(NAME resident_sr_copy_runtime_test
          COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/resident_sr_copy_runtime_test.py
            --opt $<TARGET_FILE:ftlpu_opt>
            --compile $<TARGET_FILE:ftlpu_compile>
            --runner $<TARGET_FILE:compiled_stage_file_runner>
            --output-dir ${CMAKE_CURRENT_BINARY_DIR}/ftlpu_lower/resident_sr_copy)
        add_test(NAME chain_vxm_native_norm_runtime_test
          COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/l2norm_runtime_test.py
            --compile $<TARGET_FILE:ftlpu_compile>
            --runner $<TARGET_FILE:compiled_stage_file_runner>
            --target-config ${FTLPU_HARDWARE_CONFIG}
            --native-only
            --output-dir ${CMAKE_CURRENT_BINARY_DIR}/ftlpu_lower/chain_native_norm)
        add_test(NAME l2norm_runtime_test
          COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/l2norm_runtime_test.py
            --compile $<TARGET_FILE:ftlpu_compile>
            --runner $<TARGET_FILE:compiled_stage_file_runner>
            --target-config ${FTLPU_HARDWARE_CONFIG}
            --output-dir ${CMAKE_CURRENT_BINARY_DIR}/ftlpu_lower/l2norm)
        add_test(NAME vector_nonlinear_runtime_test
          COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/vector_nonlinear_runtime_test.py
            --compile $<TARGET_FILE:ftlpu_compile>
            --runner $<TARGET_FILE:compiled_stage_file_runner>
            --target-config ${FTLPU_HARDWARE_CONFIG}
            --output-dir ${CMAKE_CURRENT_BINARY_DIR}/ftlpu_lower/vector_nonlinear)
        add_test(NAME vector_token_parallel_runtime_test
          COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/vector_token_parallel_runtime_test.py
            --compile $<TARGET_FILE:ftlpu_compile>
            --graph-compile $<TARGET_FILE:ftlpu_graph_compile>
            --runner $<TARGET_FILE:compiled_stage_file_runner>
            --target-config ${FTLPU_HARDWARE_CONFIG}
            --output-dir ${CMAKE_CURRENT_BINARY_DIR}/ftlpu_lower/vector_token_parallel)
        add_test(NAME qwen3_5_resident_decoder_layer_test
          COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/qwen3_5_resident_decoder_layer_test.py
            --opt $<TARGET_FILE:ftlpu_opt>
            --compile $<TARGET_FILE:ftlpu_compile>
            --runner $<TARGET_FILE:compiled_stage_file_runner>
            --target-config ${FTLPU_HARDWARE_CONFIG}
            --output-dir ${CMAKE_CURRENT_BINARY_DIR}/ftlpu_lower/qwen3_5_resident_decoder_layer)
        add_test(NAME decoder_graph_patterns_test
          COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/decoder_graph_patterns_test.py
            --graph-compile $<TARGET_FILE:ftlpu_graph_compile>
            --opt $<TARGET_FILE:ftlpu_opt>
            --target-config ${FTLPU_HARDWARE_CONFIG}
            --output-dir ${CMAKE_CURRENT_BINARY_DIR}/ftlpu_lower/decoder_graph_patterns)
        add_test(NAME connected_ffn_memory_lifetime_test
          COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/connected_ffn_memory_lifetime_test.py
            --graph-compile $<TARGET_FILE:ftlpu_graph_compile>
            --compile $<TARGET_FILE:ftlpu_compile>
            --runner $<TARGET_FILE:compiled_stage_file_runner>
            --target-config ${FTLPU_HARDWARE_CONFIG}
            --output-dir ${CMAKE_CURRENT_BINARY_DIR}/ftlpu_lower/connected_ffn_memory_lifetime)
        add_test(NAME gated_attention_runtime_test
          COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/gated_attention_runtime_test.py
            --hidden-size 256
            --compile $<TARGET_FILE:ftlpu_compile>
            --graph-compile $<TARGET_FILE:ftlpu_graph_compile>
            --runner $<TARGET_FILE:compiled_stage_file_runner>
            --target-config ${FTLPU_HARDWARE_CONFIG}
            --output-dir ${CMAKE_CURRENT_BINARY_DIR}/ftlpu_lower/gated_attention_runtime)
        add_test(NAME native_dense_gated_decoder_layer_runtime_test
          COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/native_dense_gated_decoder_layer_runtime_test.py
            --opt $<TARGET_FILE:ftlpu_opt>
            --compile $<TARGET_FILE:ftlpu_compile>
            --runner $<TARGET_FILE:compiled_stage_file_runner>
            --target-config ${FTLPU_HARDWARE_CONFIG}
            --output-dir ${CMAKE_CURRENT_BINARY_DIR}/ftlpu_lower/native_dense_gated_decoder_layer)
        add_test(NAME gated_attention_decoder_layer_runtime_test
          COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/gated_attention_runtime_test.py
            --hidden-size 256 --full-layer
            --compile $<TARGET_FILE:ftlpu_compile>
            --graph-compile $<TARGET_FILE:ftlpu_graph_compile>
            --runner $<TARGET_FILE:compiled_stage_file_runner>
            --target-config ${FTLPU_HARDWARE_CONFIG}
            --output-dir ${CMAKE_CURRENT_BINARY_DIR}/ftlpu_lower/gated_attention_decoder_layer_runtime)
        foreach(gdn_tokens 32 64)
          add_test(NAME gdn_mxm_chunk${gdn_tokens}_runtime_test
            COMMAND ${Python3_EXECUTABLE}
              ${CMAKE_CURRENT_SOURCE_DIR}/tests/gdn_mxm_chunkwise_runtime_test.py
              --compile $<TARGET_FILE:ftlpu_compile>
              --runner $<TARGET_FILE:compiled_stage_file_runner>
              --target-config ${FTLPU_HARDWARE_CONFIG}
              --tokens ${gdn_tokens}
              --output-dir ${CMAKE_CURRENT_BINARY_DIR}/ftlpu_lower/gdn_mxm_chunk${gdn_tokens})
          set_tests_properties(gdn_mxm_chunk${gdn_tokens}_runtime_test PROPERTIES TIMEOUT 900)
        endforeach()
        add_test(NAME gdn_decode_graph_runtime_test
          COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/gdn_decode_graph_runtime_test.py
            --compile $<TARGET_FILE:ftlpu_compile>
            --graph-compile $<TARGET_FILE:ftlpu_graph_compile>
            --runner $<TARGET_FILE:compiled_stage_file_runner>
            --target-config ${FTLPU_HARDWARE_CONFIG}
            --output-dir ${CMAKE_CURRENT_BINARY_DIR}/ftlpu_lower/gdn_decode_graph_runtime)
        add_test(NAME unit_lower_solve_produced_rhs_runtime_test
          COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/unit_lower_solve_runtime_test.py
            --build-dir ${CMAKE_BINARY_DIR}
            --target-config ${FTLPU_HARDWARE_CONFIG}
            --heads 4 --dim 128 --produced-rhs
            --output-dir ${CMAKE_CURRENT_BINARY_DIR}/ftlpu_lower/unit_lower_solve_produced_rhs)
        set_tests_properties(unit_lower_solve_produced_rhs_runtime_test PROPERTIES TIMEOUT 300)
        add_test(NAME projection_solve_overlap_runtime_test
          COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/projection_solve_overlap_test.py
            --build-dir ${CMAKE_BINARY_DIR}
            --target-config ${FTLPU_HARDWARE_CONFIG}
            --output-dir ${CMAKE_CURRENT_BINARY_DIR}/ftlpu_lower/projection_solve_overlap)
        set_tests_properties(projection_solve_overlap_runtime_test PROPERTIES TIMEOUT 300)
        add_test(NAME packed_scalar_broadcast_runtime_test
          COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/packed_scalar_broadcast_runtime_test.py
            --build-dir ${CMAKE_BINARY_DIR}
            --target-config ${FTLPU_HARDWARE_CONFIG}
            --output-dir ${CMAKE_CURRENT_BINARY_DIR}/ftlpu_lower/packed_scalar_broadcast)
        set_tests_properties(packed_scalar_broadcast_runtime_test PROPERTIES TIMEOUT 300)
        foreach(decode_test
            activation_batch_matmul_test
            graph_schedule_overlap_test
            activation_state_matmul_test
            distributed_state_matmul_test
            linear_projection_multitile_runtime_test
            projection_page_activation_reuse_test
            projection_conv_overlap_test
            projection_vector_overlap_test
            glm4_decode_core_test)
          add_test(NAME ${decode_test}
            COMMAND ${Python3_EXECUTABLE}
              ${CMAKE_CURRENT_SOURCE_DIR}/tests/${decode_test}.py
              --build-dir ${CMAKE_BINARY_DIR}
              --target-config ${FTLPU_HARDWARE_CONFIG}
              --output-dir ${CMAKE_CURRENT_BINARY_DIR}/ftlpu_lower/${decode_test})
          set_tests_properties(${decode_test} PROPERTIES TIMEOUT 1200)
        endforeach()
        add_test(NAME external_output_policy_test
          COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/external_output_policy_test.py
            --build-dir ${CMAKE_BINARY_DIR} --target-config ${FTLPU_HARDWARE_CONFIG}
            --output-dir ${CMAKE_CURRENT_BINARY_DIR}/ftlpu_lower/external_output_policy)
        set_tests_properties(external_output_policy_test PROPERTIES TIMEOUT 1200)
        foreach(flash_case negative gqa causal query_tiles causal_offset single_tile prefill_streaming paired_query_ingress)
          add_test(NAME flash_attention_${flash_case}_test
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/flash_attention_test.py
              --build-dir ${CMAKE_BINARY_DIR} --target-config ${FTLPU_HARDWARE_CONFIG}
              --output-dir ${CMAKE_CURRENT_BINARY_DIR}/ftlpu_lower/flash_attention_${flash_case}
              --case ${flash_case})
          set_tests_properties(flash_attention_${flash_case}_test PROPERTIES TIMEOUT 1200)
        endforeach()
    add_test(
        NAME kernel_matmul_320_to_ftlpu_tensor_mlir_test
        COMMAND
            ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/kernel_matmul_tensor_mlir_test.py
            --tool $<TARGET_FILE:ftlpu_opt>
            --input ${CMAKE_CURRENT_SOURCE_DIR}/examples/iree_frontend/simple_kernel.mlir
            --output ${CMAKE_CURRENT_BINARY_DIR}/ftlpu_lower/kernel_matmul_320_to_ftlpu_tensor/matmul_320.tensor.mlir)
    add_test(
        NAME ftlpu_tensor_lifetime_reuse_mlir_test
        COMMAND
            ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/tensor_lifetime_reuse_mlir_test.py
            --tool $<TARGET_FILE:ftlpu_opt>
            --input ${CMAKE_CURRENT_SOURCE_DIR}/tests/Inputs/kernel_matmul_lifetime.mlir
            --output ${CMAKE_CURRENT_BINARY_DIR}/ftlpu_lower/ftlpu_tensor_lifetime_reuse/matmul_lifetime.tensor.mlir)
    add_test(
        NAME kernel_matmul_320_to_ftlpu_stream_mlir_test
        COMMAND
            ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/kernel_matmul_stream_mlir_test.py
            --tool $<TARGET_FILE:ftlpu_opt>
            --input ${CMAKE_CURRENT_SOURCE_DIR}/examples/iree_frontend/simple_kernel.mlir
            --output ${CMAKE_CURRENT_BINARY_DIR}/ftlpu_lower/kernel_matmul_320_to_ftlpu_stream/matmul_320.stream.mlir)
    add_test(
        NAME kernel_matmul_320_to_native_binary_test
        COMMAND
            ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/kernel_matmul_binary_test.py
            --tool $<TARGET_FILE:ftlpu_compile>
            --input ${CMAKE_CURRENT_SOURCE_DIR}/examples/iree_frontend/simple_kernel.mlir
            --output ${CMAKE_CURRENT_BINARY_DIR}/ftlpu_lower/kernel_matmul_320_to_native/matmul_320.ftlpu)
    add_test(
        NAME ftlpu_stream_allocator_reuse_mlir_test
        COMMAND
            ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/stream_allocator_reuse_mlir_test.py
            --tool $<TARGET_FILE:ftlpu_opt>
            --input ${CMAKE_CURRENT_SOURCE_DIR}/tests/Inputs/kernel_matmul_lifetime.mlir
            --output ${CMAKE_CURRENT_BINARY_DIR}/ftlpu_lower/ftlpu_stream_allocator_reuse/matmul_lifetime.stream.mlir)
    add_test(
        NAME ftlpu_schedule_resource_and_dependency_mlir_test
        COMMAND
            ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/schedule_resource_dependency_mlir_test.py
            --tool $<TARGET_FILE:ftlpu_opt>
            --input ${CMAKE_CURRENT_SOURCE_DIR}/tests/Inputs/kernel_matmul_lifetime.mlir
            --output ${CMAKE_CURRENT_BINARY_DIR}/ftlpu_lower/ftlpu_schedule_resource_and_dependency/matmul_lifetime.schedule.mlir)
    add_test(
        NAME ftlpu_command_vxm_binary_runtime_test
        COMMAND
            ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/command_vxm_binary_runtime_test.py
            --compile $<TARGET_FILE:ftlpu_compile>
            --runtime-test $<TARGET_FILE:command_vxm_binary_runtime_test>
            --input ${CMAKE_CURRENT_SOURCE_DIR}/examples/w8a16_ffn/ffn_32x64x128x64_bf16.kernel.mlir
            --output ${CMAKE_CURRENT_BINARY_DIR}/ftlpu_lower/ftlpu_command_vxm_binary_runtime/command_vxm.ftlpu)
    add_test(
        NAME ftlpu_command_mxm_column_binary_test
        COMMAND
            ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/command_vxm_binary_runtime_test.py
            --compile $<TARGET_FILE:ftlpu_compile>
            --runtime-test $<TARGET_FILE:command_mxm_column_binary_test>
            --input ${CMAKE_CURRENT_SOURCE_DIR}/tests/Inputs/command_mxm_column_binary_test.kernel.mlir
            --output ${CMAKE_CURRENT_BINARY_DIR}/ftlpu_lower/ftlpu_command_mxm_column/command_mxm_column.ftlpu)
    add_test(
        NAME ftlpu_command_bf16_binary_test
        COMMAND
            ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/command_vxm_binary_runtime_test.py
            --compile $<TARGET_FILE:ftlpu_compile>
            --runtime-test $<TARGET_FILE:command_bf16_binary_test>
            --input ${CMAKE_CURRENT_SOURCE_DIR}/tests/Inputs/command_bf16_binary_test.kernel.mlir
            --output ${CMAKE_CURRENT_BINARY_DIR}/ftlpu_lower/ftlpu_command_bf16/command_bf16.ftlpu)
    add_test(
        NAME ftlpu_command_cmodel_compat_binary_test
        COMMAND
            ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/command_vxm_binary_runtime_test.py
            --compile $<TARGET_FILE:ftlpu_compile>
            --runtime-test $<TARGET_FILE:command_cmodel_compat_binary_test>
            --input ${CMAKE_CURRENT_SOURCE_DIR}/tests/Inputs/command_cmodel_compat_binary_test.kernel.mlir
            --output ${CMAKE_CURRENT_BINARY_DIR}/ftlpu_lower/ftlpu_command_cmodel_compat/command_cmodel_compat.ftlpu)
endif()

set_property(SOURCE src/Dialect/Schedule/Transforms/SchedulePhysicalGraph.cpp
    APPEND PROPERTY OBJECT_DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/src/Dialect/Schedule/Transforms/ScheduleStreamTransfers.inc"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/Dialect/Schedule/Transforms/PhysicalRegionSchedule.inc"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/Dialect/Schedule/Transforms/GraphRegionPlacement.inc"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/Dialect/Schedule/Transforms/GraphPrivateStreamAllocation.inc"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/Dialect/Schedule/Transforms/DenseAttentionTransport.inc"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/Dialect/Schedule/Transforms/PlanarFifoTranspose.inc"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/Dialect/Schedule/Transforms/VideoGatherSchedule.inc"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/Dialect/Schedule/Transforms/ProjectionNativeAddresses.inc"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/Dialect/Schedule/Transforms/RotaryPlanarSchedule.inc"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/Dialect/Schedule/Transforms/ProjectionBiasSchedule.inc"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/Dialect/Schedule/Transforms/PairedProjectionSum.inc"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/Dialect/Schedule/Transforms/PlanarRmsNormSchedule.inc"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/Dialect/Schedule/Transforms/WideBf16ProductSchedule.inc"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/Dialect/Schedule/Transforms/RotaryTilePipeline.inc"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/Dialect/Schedule/Transforms/PhysicalStreamGraph.inc"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/Dialect/Schedule/Transforms/ScheduleStreamRegions.inc"
)

set_property(SOURCE src/Dialect/Kernel/Transforms/LogicalKernelGraphToSchedule.cpp src/Dialect/Schedule/Transforms/SchedulePhysicalGraph.cpp
    APPEND PROPERTY OBJECT_DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/src/Dialect/Schedule/Transforms/PhysicalStreamContext.hpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/Dialect/Schedule/Transforms/PhysicalStreamFields.inc"
)

# Include the routing and bank-lease helpers on localized MSVC builds.
file(GLOB FTLPU_CONNECTED_GRAPH_HEADERS CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Dialect/Kernel/Transforms/*.hpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Dialect/Kernel/Transforms/*.inc"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Dialect/Schedule/Transforms/*.inc"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Dialect/Schedule/Transforms/VxmColumnEmitter.hpp")
set_property(SOURCE src/Dialect/Kernel/Transforms/LogicalKernelGraphToSchedule.cpp
    src/Dialect/Schedule/Transforms/SchedulePhysicalGraph.cpp
    APPEND PROPERTY OBJECT_DEPENDS "${FTLPU_CONNECTED_GRAPH_HEADERS}")
add_executable(ftlpu_physical_resource_calendar_test tests/physical_resource_calendar_test.cpp)
target_compile_features(ftlpu_physical_resource_calendar_test PRIVATE cxx_std_20)
add_test(NAME ftlpu_physical_resource_calendar_test COMMAND ftlpu_physical_resource_calendar_test)
add_executable(ftlpu_bound_memory_plan_test tests/bound_memory_plan_test.cpp)
target_link_libraries(ftlpu_bound_memory_plan_test PRIVATE ftlpu_compiler)
add_test(NAME ftlpu_bound_memory_plan_test COMMAND ftlpu_bound_memory_plan_test)
