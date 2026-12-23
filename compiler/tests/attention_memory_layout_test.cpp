#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "ftlpu/compiler/Dialect/Schedule/Analysis/attention_memory_layout.hpp"
#include "../src/Dialect/Schedule/Transforms/AttentionEmitterUtils.hpp"
#include "../src/Dialect/Schedule/Transforms/CommonBarrierSchedule.hpp"

#include "mlir/IR/Builders.h"

#include <iostream>
#include <algorithm>
#include <stdexcept>
#include <vector>
#include <set>

int main() try
{
    using namespace ftlpu::compiler;
    for (int64_t tokens : {1, 7, 9, 17, 31, 32, 33, 63, 64}) {
        std::vector<int> visits(static_cast<size_t>(tokens), 0);
        for (int64_t block = 0; block * 32 < tokens; ++block)
            for (int64_t lane = 0; lane < 8; ++lane) {
                const auto count = schedule::packedTokenLaneRows(
                    std::min<int64_t>(32, tokens - block * 32), lane, 8);
                for (int64_t row = 0; row < count; ++row) {
                    const auto logical = block * 32 + row * 8 + lane;
                    if (logical >= tokens)
                        throw std::runtime_error("raw copy includes an unproduced token row");
                    ++visits[static_cast<size_t>(logical)];
                }
            }
        if (!std::all_of(visits.begin(), visits.end(), [](int count) {return count == 1;}))
            throw std::runtime_error("raw copy misses or repeats a valid token");
    }
    mlir::MLIRContext context;
    context.getOrLoadDialect<mlir::func::FuncDialect>();
    context.getOrLoadDialect<schedule::ScheduleDialect>();
    mlir::OpBuilder builder(&context);
    auto module = mlir::ModuleOp::create(builder.getUnknownLoc());
    builder.setInsertionPointToStart(module.getBody());
    const auto type = mlir::RankedTensorType::get({128, 576}, builder.getBF16Type());
    auto function = builder.create<mlir::func::FuncOp>(builder.getUnknownLoc(),
        "layout", builder.getFunctionType({type, type}, {type}));
    auto* block = function.addEntryBlock();
    builder.setInsertionPointToStart(block);
    const auto placement = [&](int64_t base, int64_t first, int64_t count) {
        llvm::SmallVector<mlir::Attribute> slices;
        for (int64_t i = 0; i < count; ++i)
            slices.push_back(builder.getI64IntegerAttr(first + i));
        return builder.getDictionaryAttr({
            builder.getNamedAttr("base_row", builder.getI64IntegerAttr(base)),
            builder.getNamedAttr("bank", builder.getI64IntegerAttr(0)),
            builder.getNamedAttr("slices", builder.getArrayAttr(slices))});
    };
    llvm::SmallVector<mlir::NamedAttribute> entries;
    for (const char* name : {"query_weight", "key_weight", "value_weight"})
        entries.push_back(builder.getNamedAttr(name, placement(0, 20, 8)));
    for (const char* name : {"score", "score_mxm1", "exp", "exp_mxm1"})
        entries.push_back(builder.getNamedAttr(name, placement(0, 0, 4)));
    for (const char* name : {"causal_mask", "causal_mask_mxm1"})
        entries.push_back(builder.getNamedAttr(name, placement(0, 0, 2)));
    for (const char* name : {"probability_pack", "probability_diagonal"})
        entries.push_back(builder.getNamedAttr(name, placement(0, 0, 16)));
    auto products = placement(100, 16, 4);
    llvm::SmallVector<mlir::NamedAttribute> productAttrs(products.begin(), products.end());
    productAttrs.push_back(builder.getNamedAttr("bank_interleaved", builder.getBoolAttr(true)));
    entries.push_back(builder.getNamedAttr("rope_product", builder.getDictionaryAttr(productAttrs)));
    entries.push_back(builder.getNamedAttr("rope_product_key", placement(500, 4, 4)));
    const auto config = builder.getDictionaryAttr({
        builder.getNamedAttr("seq_len", builder.getI64IntegerAttr(128)),
        builder.getNamedAttr("hidden", builder.getI64IntegerAttr(576)),
        builder.getNamedAttr("query_heads", builder.getI64IntegerAttr(9)),
        builder.getNamedAttr("kv_heads", builder.getI64IntegerAttr(3)),
        builder.getNamedAttr("head_dim", builder.getI64IntegerAttr(64))});
    auto currentConfig=config;
    auto memory=builder.getDictionaryAttr(entries);
    // The 576-wide fixture below is partitioned into 18 logical blocks
    // of 32 rows regardless of the host compiler's default target.
    const target::LPUTargetModel defaults;
    auto fixtureMemory = defaults.memory();
    auto fixtureUnits = defaults.throughput();
    fixtureMemory.bytes_per_word = 32;
    fixtureUnits.mxm_rows = fixtureUnits.mxm_columns = 32;
    fixtureUnits.tile_rows = 4;
    fixtureUnits.lanes_per_tile = 8;
    const target::LPUTargetModel target(fixtureMemory, defaults.streams(), fixtureUnits);
    const schedule::AttentionMemoryLayout layout(currentConfig,memory,target);
    using Kind = schedule::AttentionProjectionKind;
    const auto require = [](bool condition, const char* message) {
        if (!condition) throw std::logic_error(message);
    };
    // Key's low products own their slice group and base. Every token of
    // every KV head must remain inside that group's six 128-row vectors.
    for (int64_t head = 0; head < 3; ++head)
        for (int64_t product = 0; product < 2; ++product)
            for (int64_t token = 0; token < 128; ++token) {
                require(layout.ropeProductAddress(Kind::Key, head, 0, product, token)
                        == 500 + (head * 2 + product) * 128 + token,
                    "Key RoPE product escaped its dedicated placement");
                require(layout.ropeProductSlice(Kind::Key, product, token, 0)
                        == 4 + product * 2,
                    "Key RoPE product uses the wrong dedicated slice");
            }
    require(layout.ropeProductAddress(Kind::Query, 0, 0, 0, 0) == 100
            && layout.ropeProductAddress(Kind::Query, 0, 0, 2, 0) == 100,
        "compact Query products lost their separate-bank row reuse");
    require(layout.ropeProductAddress(Kind::Key, 0, 0, 2, 0) == 100 + 18 * 128,
        "Key high products changed their shared placement");
    mlir::NamedAttrList wideConfig(config);
    wideConfig.set("head_dim", builder.getI64IntegerAttr(128));
    currentConfig=wideConfig.getDictionary(&context);
    const schedule::AttentionMemoryLayout wideHead(currentConfig,memory,target);
    require(wideHead.ropeProductAddress(Kind::Key, 1, 1, 1, 127)
            == 500 + 7 * 128 + 127,
        "wide Key RoPE product has the wrong pair-block stride");
    currentConfig=config;
    productAttrs.back() = builder.getNamedAttr("bank_interleaved", builder.getBoolAttr(false));
    entries[entries.size() - 2] = builder.getNamedAttr("rope_product", builder.getDictionaryAttr(productAttrs));
    memory=builder.getDictionaryAttr(entries);
    const schedule::AttentionMemoryLayout legacy(currentConfig,memory,target);
    require(legacy.ropeProductAddress(Kind::Key, 0, 0, 0, 0) == 100 + 36 * 64,
        "legacy RoPE product addressing changed");
    entries.push_back(builder.getNamedAttr("input",placement(123,40,2)));
    memory=builder.getDictionaryAttr(entries);
    const schedule::AttentionMemoryLayout planarInput(currentConfig,memory,target);
    require(planarInput.activationSlices().size()==2
            && planarInput.activationSlices()[0]==40
            && planarInput.activationSlices()[1]==41,
        "two-plane attention input read beyond its allocator-selected slice list");
    mlir::NamedAttrList tileConfig(config);
    tileConfig.set("seq_len",builder.getI64IntegerAttr(32));
    tileConfig.set("query_heads",builder.getI64IntegerAttr(32));
    tileConfig.set("head_dim",builder.getI64IntegerAttr(128));
    currentConfig=tileConfig.getDictionary(&context);
    mlir::NamedAttrList rawPlacement(placement(5376,0,16));
    rawPlacement.set("instruction_count",builder.getI64IntegerAttr(512));
    rawPlacement.set("head_block_stride",builder.getI64IntegerAttr(4));
    entries.push_back(builder.getNamedAttr("rope_staging",rawPlacement.getDictionary(&context)));
    memory=builder.getDictionaryAttr(entries);
    const schedule::AttentionMemoryLayout compactRaw(currentConfig,memory,target);
    int64_t last=5375;
    for(int64_t head=0;head<32;++head)for(int64_t blockIndex=0;blockIndex<4;++blockIndex)
        for(int64_t row=0;row<4;++row) {
            const auto address=compactRaw.ropeStagingAddress(Kind::Query,head,blockIndex,0,row);
            require(address==++last,"compact raw output rows alias or leave an unintended hole");
        }
    require(last==5376+512-1,"compact raw output escaped its physical SRAM extent");
    rawPlacement.erase("head_block_stride");
    rawPlacement.set("instruction_count",builder.getI64IntegerAttr(4096));
    entries.back()=builder.getNamedAttr("rope_staging",rawPlacement.getDictionary(&context));
    memory=builder.getDictionaryAttr(entries);
    const schedule::AttentionMemoryLayout legacyRaw(currentConfig,memory,target);
    require(legacyRaw.ropeStagingAddress(Kind::Query,31,3,0,3)==5376+127*32+3,
        "legacy raw staging addressing changed without a compact-stride contract");
    currentConfig=config;
    // Global queue IDs must be decoded with the IR target, independent of
    // the topology with which this compiler/test executable was built.
    mlir::IRRewriter rewriter(&context);
    for (int64_t sliceCount : {36,48,52,64}) {
        auto memory=defaults.memory();
        memory.slices_per_hemisphere=sliceCount;
        memory.dedicated_slice_roles=1;
        memory.w8a16_weight_slice_base=20;
        memory.w8a16_weight_slice_stride=1;
        memory.w8a16_activation_slice_base=0;
        memory.w8a16_hidden_slice_base=0;
        memory.w8a16_result_slice_base=16;
        memory.w8a16_output_weight_spare_slices={28,29};
        memory.w8a16_fused_gate_temp_slices={0,4,8,12};
        memory.w8a16_fused_up_temp_slices={1,5,9,13};
        auto streams=defaults.streams();
        streams.mem_boundary_register_columns=sliceCount/streams.mem_slices_per_register_group+1;
        streams.system_register_columns=streams.mem_boundary_register_columns+2;
        auto throughput=defaults.throughput();
        throughput.mem_to_sxm_latency=streams.system_register_columns-2;
        throughput.mem_to_mxm_latency=streams.system_register_columns;
        throughput.vxm_weight_to_iw_latency=streams.system_register_columns;
        throughput.accumulator_read_to_vxm_latency=streams.system_register_columns;
        throughput.accumulator_to_vxm_latency=streams.system_register_columns
            +throughput.mxm_pipeline_rows-1;
        target::LPUTargetModel resized(memory,streams,throughput);
        module->setAttr("ftlpu.target",resized.to_attribute(&context));
        module->setAttr("ftlpu.icu_compression",builder.getStringAttr("raw-macro"));
        if(resized.icu_memory().common_barrier_encoding_version==1)
            require(schedule::requestsRawMacroBarriers(block->getParentOp(),resized),
                "raw-macro paging must author common windows without an explicit CLI flag");
        rewriter.setInsertionPointToEnd(block);
        schedule::attention_detail::emitMemDomain(rewriter,builder.getUnknownLoc(),
            0,sliceCount+3,"read",0,0,1,1,0,"sram",-1,1,1,0,1,1,0,0);
        auto read=llvm::cast<schedule::MemTransferOp>(&block->back());
        require(read.getHemisphere()==1 && read.getSlice()==3,
            "West attention MEM queue was decoded with compiler-default geometry");
    }
    // The FP32 sink needs its own four queues even when the old tail group
    // (24..27) does not physically exist. Check the whole Flash tile contract.
    for (int64_t sliceCount : {16,20,24,28,32,48}) {
        auto memory=target.memory();
        memory.slices_per_hemisphere=sliceCount;
        auto throughput=target.throughput();
        throughput.mxm_rows=32;
        throughput.mxms_per_hemisphere=1;
        target::LPUTargetModel resized(memory,target.streams(),throughput);
        auto flashConfig=builder.getDictionaryAttr({
            builder.getNamedAttr("attention_strategy",builder.getStringAttr("flash_tile")),
            builder.getNamedAttr("seq_len",builder.getI64IntegerAttr(32)),
            builder.getNamedAttr("query_heads",builder.getI64IntegerAttr(8)),
            builder.getNamedAttr("kv_heads",builder.getI64IntegerAttr(2)),
            builder.getNamedAttr("head_dim",builder.getI64IntegerAttr(128)),
            builder.getNamedAttr("kv_seq_len",builder.getI64IntegerAttr(32)),
            builder.getNamedAttr("actual_kv_len",builder.getI64IntegerAttr(32)),
            builder.getNamedAttr("has_sink_tensor",builder.getBoolAttr(true))});
        auto planned=schedule::planAttentionCoreMemory(builder,flashConfig,resized);
        require(mlir::succeeded(planned),"Flash tile with sink did not fit physical MEM");
        std::set<std::pair<int64_t,int64_t>> queues;
        for(auto entry:*planned) {
            auto home=llvm::cast<mlir::DictionaryAttr>(entry.getValue());
            auto bank=home.getAs<mlir::IntegerAttr>("bank").getInt();
            require(bank>=0 && bank<memory.banks_per_slice,"Flash tile bank outside target");
            for(auto id:home.getAs<mlir::ArrayAttr>("slices")) {
                auto slice=llvm::cast<mlir::IntegerAttr>(id).getInt();
                require(slice>=0 && slice<sliceCount,"Flash tile slice outside target");
                require(queues.emplace(bank,slice).second,"Flash tile buffers share an ICU queue");
            }
        }
    }
    module.erase();
    return 0;
} catch (const std::exception& error) {
    std::cerr << "attention_memory_layout_test failed: " << error.what() << '\n';
    return 1;
}
