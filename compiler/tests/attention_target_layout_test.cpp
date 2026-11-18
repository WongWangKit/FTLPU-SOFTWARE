#include "ftlpu/compiler/Target/lpu_target_model.hpp"
#include "ftlpu/software/runtime/target_abi.hpp"

#include <array>
#include <algorithm>
#include <iostream>
#include <stdexcept>

int main()
{
    try {
    using ftlpu::compiler::target::LPUTargetModel;
    const LPUTargetModel target;
    if (target.name() != ftlpu::software::runtime::kLpu32StreamTargetName
        || target.abi_fingerprint()
            != ftlpu::software::runtime::lpu_32stream_target_abi(
                target.throughput().mxms_per_hemisphere))
        throw std::logic_error("default compiler target ABI diverges from runtime");
    constexpr std::array<int64_t, 16> kFirstReduction {
        0, 1, 2, 3, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 32, 33};
    constexpr std::array<int64_t, 16> kSecondReduction {
        18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 34, 35};
    constexpr std::array<int64_t, 16> kDedicatedReduction {
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
    constexpr std::array<int64_t, 16> kDualFirstReduction {
        44, 45, 46, 47, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 32, 33};
    constexpr std::array<int64_t, 16> kDualSecondReduction {
        18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 34, 35};
    const auto& expectedFirst = target.uses_dedicated_slice_roles()
        ? kDedicatedReduction
        : target.throughput().mxms_per_hemisphere == 1
        ? kFirstReduction : kDualFirstReduction;
    const auto& expectedSecond = target.uses_dedicated_slice_roles()
        ? kDedicatedReduction
        : target.throughput().mxms_per_hemisphere == 1
        ? kSecondReduction : kDualSecondReduction;
    if (target.attention_query_iw_slices(0) != expectedFirst
        || target.attention_query_iw_slices(1) != expectedSecond)
        throw std::logic_error("query IW physical slice map diverges from CModel");
    if (target.attention_query_iw_slices(2) != expectedFirst
        || target.attention_query_iw_slices(3) != expectedSecond)
        throw std::logic_error(
            "query IW bank reuse does not support a 128-wide head");
    if (target.attention_query_iw_base_row() != 7600
        || target.attention_score_base_row() != 3000)
        throw std::logic_error("attention scratch-row map diverges from CModel");
    try {
        static_cast<void>(target.attention_query_iw_slices(-1));
        throw std::logic_error("invalid reduction block was accepted");
    } catch (const std::out_of_range&) {
    }

    auto memory = target.memory();
    memory.dedicated_slice_roles = 1;
    memory.w8a16_weight_slice_base = 20;
    memory.w8a16_weight_slice_count = 8;
    memory.w8a16_weight_slice_stride = 4;
    auto singleMxmThroughput = target.throughput();
    singleMxmThroughput.mxms_per_hemisphere = 1;
    const LPUTargetModel partitioned(
        memory, target.streams(), singleMxmThroughput);
    const auto activations = partitioned.activation_storage_slices();
    const auto weights = partitioned.weight_storage_slices();
    if (activations.size() != 20 || activations.front() != 0
        || activations.back() != 19
        || weights.size() != 32 || weights.front() != 20
        || weights.back() != 51)
        throw std::logic_error("dedicated MEM slice partition is incorrect");
    constexpr std::array<int64_t, 8> kGateTemps {
        0, 1, 2, 3, 4, 5, 6, 7};
    constexpr std::array<int64_t, 8> kUpTemps {
        8, 9, 10, 11, 12, 13, 14, 15};
    const auto gateTemps = partitioned.ffn_gate_temp_slices();
    const auto upTemps = partitioned.ffn_up_temp_slices();
    if (gateTemps.size() != kGateTemps.size()
        || !std::equal(gateTemps.begin(), gateTemps.end(), kGateTemps.begin())
        || upTemps.size() != kUpTemps.size()
        || !std::equal(upTemps.begin(), upTemps.end(), kUpTemps.begin()))
        throw std::logic_error(
            "FFN temporaries do not reserve a distributed-16 activation plane");
    auto undersizedMemory = memory;
    undersizedMemory.w8a16_weight_slice_base = 12;
    const LPUTargetModel undersized(
        undersizedMemory, target.streams(), target.throughput());
    std::string validationError;
    if (mlir::failed(undersized.validate(&validationError))
        || undersized.mxm_distributed_activation_slices().size() != 12)
        throw std::logic_error(
            "a valid planar target was rejected or expanded beyond its activation pool");
    const auto allWeightSlicesAreLocalToMxm =
        [&](llvm::ArrayRef<int64_t> slices) {
            return std::all_of(slices.begin(), slices.end(),
                [&](int64_t slice) {
                    return partitioned.is_weight_storage_slice(slice);
                });
        };
    if (!allWeightSlicesAreLocalToMxm(
            partitioned.ffn_projection_weight_slices(
                ftlpu::compiler::target::FfnProjectionKind::Gate))
        || !allWeightSlicesAreLocalToMxm(
            partitioned.ffn_projection_weight_slices(
                ftlpu::compiler::target::FfnProjectionKind::Up))
        || !allWeightSlicesAreLocalToMxm(
            partitioned.ffn_down_projection_weight_slices())
        || !allWeightSlicesAreLocalToMxm(
            partitioned.page_resident_attention_weight_slices()))
        throw std::logic_error("weight plane escaped the MXM-local slice pool");
    for (int64_t slice : partitioned.attention_query_iw_slices(0))
        if (!partitioned.is_activation_storage_slice(slice))
            throw std::logic_error(
                "attention activation escaped the VXM-local slice pool");

    // Resolve stale software placement preferences against a physical slice
    // count. This exercises the public JSON entry, not a hand-adjusted model.
    for (int64_t sliceCount : {16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 64}) {
        const std::string json = "{\"memory\":{\"automatic_layout\":true,"
            "\"dedicated_slice_roles\":1,\"w8a16_weight_slice_count\":8,"
            "\"w8a16_weight_slice_base\":48,\"w8a16_weight_slice_stride\":4,"
            "\"slices_per_hemisphere\":" + std::to_string(sliceCount) + "}}";
        std::string error;
        const auto configured = LPUTargetModel::from_json(json, error);
        if (mlir::failed(configured))
            throw std::logic_error("automatic memory target failed: " + error);
        const auto pool = configured->paged_weight_storage_slices();
        if (pool.size() < 8 || (pool.size() != 8 && pool.size() % 16 != 0)
            || pool.back() >= sliceCount
            || configured->memory().w8a16_weight_slice_stride != 1
            || configured->memory().w8a16_result_slice_base < 0)
            throw std::logic_error("automatic memory target emitted an invalid page pool");
        for (const auto slice : configured->memory().w8a16_output_weight_spare_slices)
            if (slice < 0 || slice >= sliceCount)
                throw std::logic_error("automatic memory target retained a stale spare slice");
    }
    std::string automaticError;
    if (mlir::succeeded(LPUTargetModel::from_json(
            R"({"memory":{"automatic_layout":true,"dedicated_slice_roles":1,"slices_per_hemisphere":8}})",
            automaticError))
        || automaticError.find("activation buffers and one complete weight page group")
            == std::string::npos)
        throw std::logic_error("insufficient dense strategy resources were not diagnosed");
    std::string explicitError;
    if (mlir::succeeded(LPUTargetModel::from_json(
            R"({"memory":{"dedicated_slice_roles":1,"slices_per_hemisphere":48,"w8a16_weight_slice_base":48}})",
            explicitError)))
        throw std::logic_error("invalid explicit layout was silently adjusted");
    std::cout << "attention_target_layout_test passed\n";
    return 0;
    } catch (const std::exception& error) {
        std::cerr << "attention_target_layout_test failed: "
                  << error.what() << '\n';
        return 1;
    }
}
