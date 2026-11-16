#include "ftlpu/compiler/Dialect/Schedule/Analysis/attention_memory_layout.hpp"
#include "ftlpu/compiler/Dialect/Tensor/Analysis/physical_memory_allocator.hpp"

#include "mlir/IR/BuiltinAttributes.h"
#include "llvm/ADT/STLExtras.h"

#include <algorithm>
#include <stdexcept>
namespace ftlpu::compiler::schedule {

#include "FlashTileMemory.inc"

mlir::FailureOr<mlir::DictionaryAttr> planAttentionCoreMemory(
    mlir::OpBuilder& builder, mlir::DictionaryAttr config,
    const target::LPUTargetModel& target)
{
    if(auto strategy=config.getAs<mlir::StringAttr>("attention_strategy"); strategy && strategy.getValue()=="flash_tile")
        return planFlashTileMemory(builder,config,target);
    const auto integer = [&](llvm::StringRef name) -> int64_t {
        const auto value = config.getAs<mlir::IntegerAttr>(name);
        return value ? value.getInt() : 0;
    };
    const int64_t seq = integer("seq_len"), kvSeq = integer("kv_seq_len");
    const int64_t queryHeads = integer("query_heads"), kvHeads = integer("kv_heads");
    const int64_t headDim = integer("head_dim");
    const int64_t tile = target.throughput().mxm_rows;
    const int64_t lanes = target.throughput().lanes_per_tile;
    const int64_t tileRows = target.throughput().tile_rows;
    // The existing dense core has two rotary-half Query/Key groups and up
    // to four context plane pairs. Keep that established supported domain.
    if (tile != 32 || lanes != 8 || tileRows != 4
        || target.memory().hemispheres != 2 || target.memory().banks_per_slice < 2
        || seq <= 0 || (seq != 1 && seq % tile != 0)
        || kvSeq <= 0 || kvSeq % tile != 0
        || queryHeads <= 0 || kvHeads <= 0 || queryHeads % kvHeads != 0
        || (headDim != 32 && headDim != 64 && headDim != 128 && headDim != 512))
        return mlir::failure();
    const int64_t headBlocks = headDim / tile;
    const int64_t halfBlocks = std::max<int64_t>(1, headBlocks / 2);
    const int64_t queryBlocks = (seq + tile - 1) / tile;
    const int64_t tokenStride = queryBlocks * tile;
    const int64_t queryRows = queryHeads * halfBlocks * queryBlocks * tileRows;
    const int64_t keyRows = kvHeads * halfBlocks * kvSeq;
    const int64_t valueRows = kvHeads * headBlocks * (kvSeq / tile) * tileRows;
    const int64_t scoreRows = queryHeads * queryBlocks * kvSeq;
    const int64_t packRows = queryHeads * queryBlocks * (kvSeq / lanes);
    const int64_t diagonalRows = queryHeads * queryBlocks * (kvSeq / tile) * tileRows;
    tensor::PhysicalMemoryAllocator allocator(target);
    llvm::SmallVector<int64_t> candidates;
    for (int64_t slice = 0; slice < target.memory().slices_per_hemisphere; ++slice)
        candidates.push_back(slice);
    const auto reserve = [&](llvm::StringRef name, llvm::ArrayRef<int64_t> slices,
                             int64_t base, int64_t rows, int64_t begin,
                             int64_t end, int64_t bank) {
        return allocator.reserve({name.str(), llvm::SmallVector<int64_t, 16>(slices),
            base, rows, begin, end, false, bank});
    };
    const auto allocate = [&](llvm::StringRef name, int64_t count, int64_t base,
                              int64_t rows, int64_t begin, int64_t end,
                              int64_t bank, llvm::ArrayRef<int64_t> excluded = {}) {
        return allocator.allocate({name.str(), count, base, rows, begin, end,
            candidates, true, llvm::ArrayRef<int64_t>(bank), excluded});
    };
    // Lifetimes: ingress=0, QK=1, softmax=2, probability transpose=3,
    // PV=4, result export=5. Value and initialized masks survive ingress.
    const auto& query0 = target.attention_query_iw_slices(0);
    const auto& query1 = target.attention_query_iw_slices(1);
    if (mlir::failed(reserve("query_half0", query0, 0, queryRows, 0, 2, 0))
        || mlir::failed(reserve("query_half1", query1, 0, queryRows, 0, 2, 1)))
        return mlir::failure();
    auto key = allocate("key", 4, 0, keyRows, 0, 2, 1, query1);
    if (mlir::failed(key)) return mlir::failure();
    const auto valueSlices = target.attention_value_slices();
    llvm::SmallVector<int64_t> uniqueValueSlices;
    for (int64_t slice : valueSlices)
        if (!llvm::is_contained(uniqueValueSlices, slice)) uniqueValueSlices.push_back(slice);
    const int64_t valueBase = queryRows;
    if (mlir::failed(reserve("value", uniqueValueSlices, valueBase,
            valueRows, 0, 5, 0))) return mlir::failure();
    // QK can drain a score wave while loading the next Query. Never place
    // those writes on the Query half's own bank/ICU queues.
    auto score0 = allocate("score", 4, 0, scoreRows, 1, 3, 1, query1);
    auto score1 = target.throughput().mxms_per_hemisphere == 1 ? score0
        : allocate("score_mxm1", 4, 0, scoreRows, 1, 3, 1, query1);
    auto exp0 = allocate("exp", 4, 0, scoreRows, 2, 3, 0);
    auto exp1 = target.throughput().mxms_per_hemisphere == 1 ? exp0
        : allocate("exp_mxm1", 4, 0, scoreRows, 2, 3, 0);
    auto mask0 = allocate("mask", 2, 0, tile - 1, 0, 3, 0);
    auto mask1 = allocate("mask_mxm1", 2, 0, tile - 1, 0, 3, 0);
    if (mlir::failed(score0) || mlir::failed(score1)
        || mlir::failed(exp0) || mlir::failed(exp1)
        || mlir::failed(mask0) || mlir::failed(mask1)) return mlir::failure();
    auto pack = allocate("probability_pack", 16, valueBase + valueRows,
        packRows, 2, 4, 0);
    // P may stream from the final softmax ALU directly through wide SXM.
    // Its destination is already live during softmax, and must not share a
    // physical MEM ICU with score reads even when the address ranges differ.
    llvm::SmallVector<int64_t> diagonalExcluded(score0->slices.begin(), score0->slices.end());
    for (int64_t slice : score1->slices)
        if (!llvm::is_contained(diagonalExcluded, slice)) diagonalExcluded.push_back(slice);
    auto diagonal = allocate("probability_diagonal", 16, 0,
        diagonalRows, 2, 5, 1, diagonalExcluded);
    // Native head/block/token words can use ordinary planar output order.
    // Drain directly to one byte pair, avoiding a later multi-slice gather.
    const bool planarDecode = queryHeads * seq * headBlocks <= target.memory().sram_depth_rows / 2;
    // Separate planar output pairs let both source hemispheres drain at
    // once, without serializing their mirrored writes on one MEM ICU.
    auto context = allocate("context", planarDecode ? 4 : 2 * headBlocks, 0,
        queryHeads * seq * (planarDecode ? headBlocks : 1), 4, 6, 1);
    if (mlir::failed(pack) || mlir::failed(diagonal) || mlir::failed(context))
        return mlir::failure();

    const auto placement = [&](llvm::StringRef kind, llvm::ArrayRef<int64_t> slices,
                               int64_t base, int64_t rows, int64_t bank,
                               int64_t heads, int64_t stride) {
        return builder.getDictionaryAttr({
            builder.getNamedAttr("kind", builder.getStringAttr(kind)),
            builder.getNamedAttr("dtype", builder.getStringAttr("bf16")),
            builder.getNamedAttr("hemisphere", builder.getStringAttr("both")),
            builder.getNamedAttr("slices", builder.getI64ArrayAttr(slices)),
            builder.getNamedAttr("base_row", builder.getI64IntegerAttr(base)),
            builder.getNamedAttr("instruction_count", builder.getI64IntegerAttr(rows)),
            builder.getNamedAttr("address_stride", builder.getI64IntegerAttr(1)),
            builder.getNamedAttr("bank", builder.getI64IntegerAttr(bank)),
            builder.getNamedAttr("head_dim", builder.getI64IntegerAttr(headDim)),
            builder.getNamedAttr("heads", builder.getI64IntegerAttr(heads)),
            builder.getNamedAttr("token_stride", builder.getI64IntegerAttr(stride)),
            builder.getNamedAttr("query_heads_per_kv", builder.getI64IntegerAttr(queryHeads / kvHeads)),
        });
    };
    const auto fromAllocation = [&](llvm::StringRef kind, const tensor::PhysicalAllocation& value) {
        return placement(kind, value.slices, value.base_row, value.rows,
            value.bank, queryHeads, tokenStride);
    };
    const auto segment = [&](int64_t begin, int64_t end, int64_t bank,
                             llvm::ArrayRef<int64_t> slices) {
        return builder.getDictionaryAttr({
            builder.getNamedAttr("reduction_begin", builder.getI64IntegerAttr(begin)),
            builder.getNamedAttr("reduction_end", builder.getI64IntegerAttr(end)),
            builder.getNamedAttr("bank", builder.getI64IntegerAttr(bank)),
            builder.getNamedAttr("base_row", builder.getI64IntegerAttr(0)),
            builder.getNamedAttr("slices", builder.getI64ArrayAttr(slices)),
        });
    };
    mlir::NamedAttrList query(placement("fp16_query_iw", query0, 0,
        queryRows, 0, queryHeads, tokenStride));
    query.set("dense_attention_role", builder.getStringAttr("query"));
    query.set("segments", builder.getArrayAttr({
        segment(0, halfBlocks, 0, query0),
        segment(halfBlocks, std::max(halfBlocks, headBlocks), 1, query1)}));
    mlir::NamedAttrList keyPlacement(placement("fp16_head_planar", key->slices,
        key->base_row, keyRows, key->bank, kvHeads, kvSeq));
    keyPlacement.set("dense_attention_role", builder.getStringAttr("key"));
    keyPlacement.set("segments", builder.getArrayAttr({
        segment(0, halfBlocks, key->bank, llvm::ArrayRef<int64_t>(key->slices).take_front(2)),
        segment(halfBlocks, std::max(halfBlocks, headBlocks), key->bank,
            llvm::ArrayRef<int64_t>(key->slices).take_back(2))}));
    mlir::NamedAttrList contextPlacement(fromAllocation(
        planarDecode ? "fp16_pair_planar" : "fp16_head_planar", *context));
    contextPlacement.set("head_block_packed", builder.getBoolAttr(planarDecode));
    contextPlacement.set("hemisphere_paired", builder.getBoolAttr(planarDecode));
    // MXM computes full query tiles, but its MEM sink only retains the
    // logical queries. Decode context therefore occupies one row per head.
    contextPlacement.set("token_stride", builder.getI64IntegerAttr(seq));
    contextPlacement.set("mirrored", builder.getBoolAttr(true));
    contextPlacement.set("dense_attention_role", builder.getStringAttr("context"));
    mlir::NamedAttrList valuePlacement(placement("fp16_value_x16", valueSlices,
        valueBase, valueRows, 0, kvHeads, kvSeq));
    valuePlacement.set("dense_attention_role", builder.getStringAttr("value"));
    return builder.getDictionaryAttr({
        builder.getNamedAttr("query", query.getDictionary(builder.getContext())),
        builder.getNamedAttr("key", keyPlacement.getDictionary(builder.getContext())),
        builder.getNamedAttr("value", valuePlacement.getDictionary(builder.getContext())),
        builder.getNamedAttr("score", fromAllocation("fp16_score_block", *score0)),
        builder.getNamedAttr("score_mxm1", fromAllocation("fp16_score_block", *score1)),
        builder.getNamedAttr("exp", fromAllocation("fp16_score_block", *exp0)),
        builder.getNamedAttr("exp_mxm1", fromAllocation("fp16_score_block", *exp1)),
        builder.getNamedAttr("causal_mask", fromAllocation("fp16_causal_mask_tile", *mask0)),
        builder.getNamedAttr("causal_mask_mxm1", fromAllocation("fp16_causal_mask_tile", *mask1)),
        builder.getNamedAttr("probability_pack", fromAllocation("fp16_probability_x16", *pack)),
        builder.getNamedAttr("probability_diagonal", fromAllocation("fp16_probability_diagonal", *diagonal)),
        builder.getNamedAttr("context", contextPlacement.getDictionary(builder.getContext())),
    });
}

AttentionMemoryLayout::AttentionMemoryLayout(const AttentionTaskGraph& op,
    const target::LPUTargetModel& target, bool gatedContext)
    : target_(target), seqLen_(op.getSeqLen()), kvSeqLen_(op.getKvSeqLen()),
      hidden_(op.getHidden()),
      queryHeads_(op.getQueryHeads()), kvHeads_(op.getKvHeads()),
      headBlocks_(op.getHeadDim() / target.throughput().mxm_rows)
{
    ropeStagingHeadStride_=seqLen_;
    if (const auto resident =
            op.config().getAs<mlir::IntegerAttr>(
                "kv_cache_resident_tokens"))
        kvStorageTokens_ = resident.getInt();
    else if (const auto capacity =
                 op.config().getAs<mlir::IntegerAttr>(
                     "kv_cache_capacity"))
        kvStorageTokens_ = capacity.getInt();
    const auto plan = op.getMemoryPlan();
    for (std::size_t group = 0; group < queryIwSlices_.size(); ++group)
        queryIwSlices_[group] = target_.attention_query_iw_slices(
            static_cast<int64_t>(group));
    const auto readPaging = [&](mlir::DictionaryAttr placement,
                                WeightPagingLayout& paging) {
        const auto paged = placement.getAs<mlir::BoolAttr>("paged_weight");
        if (!paged || !paged.getValue()) return;
        paging.enabled = true;
        paging.page = 0;
        paging.bank = placement.getAs<mlir::IntegerAttr>("bank").getInt();
        paging.groupBase = placement
            .getAs<mlir::IntegerAttr>("page_role_group_base").getInt();
        paging.groupCount = placement
            .getAs<mlir::IntegerAttr>("page_role_group_count").getInt();
        paging.itemsPerGroup = placement
            .getAs<mlir::IntegerAttr>(
                "page_items_per_slice_group").getInt();
        paging.itemsPerPage = placement
            .getAs<mlir::IntegerAttr>("page_granularity").getInt();
        const auto readPageArray = [&](llvm::StringRef name,
                                       llvm::SmallVectorImpl<int64_t>& values) {
            if (const auto attrs = placement.getAs<mlir::ArrayAttr>(name))
                for (mlir::Attribute attr : attrs)
                    values.push_back(
                        llvm::cast<mlir::IntegerAttr>(attr).getInt());
        };
        readPageArray("page_banks", paging.pageBanks);
        readPageArray("page_slice_group_bases", paging.pageGroupBases);
        readPageArray("page_slice_group_counts", paging.pageGroupCounts);
        readPageArray("page_base_rows", paging.pageBaseRows);
        for (mlir::Attribute slice :
             placement.getAs<mlir::ArrayAttr>("page_storage_slices"))
            paging.storageSlices.push_back(
                llvm::cast<mlir::IntegerAttr>(slice).getInt());
    };
    const char* names[] = {"query_weight", "key_weight", "value_weight"};
    for (std::size_t i = 0; i < weightBases_.size(); ++i) {
        const auto placement = plan.getAs<mlir::DictionaryAttr>(names[i]);
        if (!placement) continue; // A core has external Q/K/V, no projections.
        weightBases_[i] = placement.getAs<mlir::IntegerAttr>("base_row").getInt();
        readPaging(placement, weightPaging_[i]);
        if (i == 0) {
            const auto slices = placement.getAs<mlir::ArrayAttr>("slices");
            for (std::size_t lane = 0; lane < weightSlices_.size(); ++lane)
                weightSlices_[lane] =
                    llvm::cast<mlir::IntegerAttr>(slices[lane]).getInt();
        }
    }
    if (const auto input = plan.getAs<mlir::DictionaryAttr>("input")) {
        const auto slices = input.getAs<mlir::ArrayAttr>("slices");
        activationSlices_.clear();
        for (mlir::Attribute slice : slices)
            activationSlices_.push_back(llvm::cast<mlir::IntegerAttr>(slice).getInt());
    }
    if (const auto key = plan.getAs<mlir::DictionaryAttr>("key")) {
        keyBase_ = key.getAs<mlir::IntegerAttr>("base_row").getInt();
        const auto slices = key.getAs<mlir::ArrayAttr>("slices");
        for (std::size_t i = 0; i < keySlices_.size(); ++i)
            keySlices_[i] =
                llvm::cast<mlir::IntegerAttr>(slices[i]).getInt();
        const int64_t bank = key.getAs<mlir::IntegerAttr>("bank").getInt();
        keyBanks_.fill(bank);
    }
    if (const auto weight = plan.getAs<mlir::DictionaryAttr>("output_weight")) {
        outputWeightBase_ = weight.getAs<mlir::IntegerAttr>("base_row").getInt();
        readPaging(weight, outputWeightPaging_);
        const auto slices = weight.getAs<mlir::ArrayAttr>("slices");
        for (std::size_t i = 0; i < outputWeightSlices_.size(); ++i)
            outputWeightSlices_[i] = llvm::cast<mlir::IntegerAttr>(slices[i]).getInt();
    }
    if (const auto rope = plan.getAs<mlir::DictionaryAttr>("rope")) {
        ropeBase_ = rope.getAs<mlir::IntegerAttr>("base_row").getInt();
        ropeBank_ = rope.getAs<mlir::IntegerAttr>("bank").getInt();
        const auto slices = rope.getAs<mlir::ArrayAttr>("slices");
        for (std::size_t i = 0; i < ropeSlices_.size(); ++i)
            ropeSlices_[i] =
                llvm::cast<mlir::IntegerAttr>(slices[i]).getInt();
    }
    ropeMirrorSlices_ = ropeSlices_;
    ropeMirrorBank_ = ropeBank_;
    if (const auto mirror =
            plan.getAs<mlir::DictionaryAttr>("rope_mirror")) {
        ropeMirrorBase_ =
            mirror.getAs<mlir::IntegerAttr>("base_row").getInt();
        ropeMirrorBank_ =
            mirror.getAs<mlir::IntegerAttr>("bank").getInt();
        const auto slices = mirror.getAs<mlir::ArrayAttr>("slices");
        for (std::size_t i = 0; i < ropeMirrorSlices_.size(); ++i)
            ropeMirrorSlices_[i] =
                llvm::cast<mlir::IntegerAttr>(slices[i]).getInt();
    }
    if (const auto staging =
            plan.getAs<mlir::DictionaryAttr>("rope_staging")) {
        ropeStagingBase_ =
            staging.getAs<mlir::IntegerAttr>("base_row").getInt();
        if (const auto stride=staging.getAs<mlir::IntegerAttr>("head_block_stride"))
            ropeStagingHeadStride_=stride.getInt();
        if (ropeStagingHeadStride_<=0 || (ropeStagingHeadStride_<seqLen_
            && (seqLen_!=target.throughput().mxm_rows
                || ropeStagingHeadStride_<target.throughput().tile_rows)))
            throw std::invalid_argument("invalid compact RoPE staging row stride");
        if (const auto rows =
                staging.getAs<mlir::IntegerAttr>("instruction_count"))
            ropeStagingOutputBlocks_ =
                std::max<int64_t>(1, rows.getInt() / ropeStagingHeadStride_);
        const auto slices = staging.getAs<mlir::ArrayAttr>("slices");
        for (std::size_t i = 0; i < ropeStagingSlices_.size(); ++i)
            ropeStagingSlices_[i] =
                llvm::cast<mlir::IntegerAttr>(slices[i]).getInt();
    }
    if (const auto product =
            plan.getAs<mlir::DictionaryAttr>("rope_product")) {
        ropeProductBase_ =
            product.getAs<mlir::IntegerAttr>("base_row").getInt();
        const auto slices = product.getAs<mlir::ArrayAttr>("slices");
        for (mlir::Attribute slice : slices)
            ropeProductSlices_.push_back(
                llvm::cast<mlir::IntegerAttr>(slice).getInt());
        if (const auto interleaved =
                product.getAs<mlir::BoolAttr>("bank_interleaved"))
            ropeProductBankInterleaved_ = interleaved.getValue();
    }
    if (const auto keyProduct =
            plan.getAs<mlir::DictionaryAttr>("rope_product_key")) {
        ropeProductKeyBase_ =
            keyProduct.getAs<mlir::IntegerAttr>("base_row").getInt();
        for (mlir::Attribute slice :
             keyProduct.getAs<mlir::ArrayAttr>("slices"))
            ropeProductKeySlices_.push_back(
                llvm::cast<mlir::IntegerAttr>(slice).getInt());
        ropeProductKeyBank_ =
            keyProduct.getAs<mlir::IntegerAttr>("bank").getInt();
    }
    const auto readPlacement = [&](llvm::StringRef name, auto& slices, int64_t& base) {
        const auto placement = plan.getAs<mlir::DictionaryAttr>(name);
        base = placement.getAs<mlir::IntegerAttr>("base_row").getInt();
        const auto values = placement.getAs<mlir::ArrayAttr>("slices");
        for (std::size_t i = 0; i < slices.size(); ++i)
            slices[i] = llvm::cast<mlir::IntegerAttr>(values[i]).getInt();
    };
    readPlacement("score", scaledScoreSlices_[0], scaledScoreBase_);
    int64_t ignoredBase = 0;
    readPlacement("score_mxm1", scaledScoreSlices_[1], ignoredBase);
    readPlacement("exp", expScoreSlices_[0], expScoreBase_);
    readPlacement("exp_mxm1", expScoreSlices_[1], ignoredBase);
    readPlacement("causal_mask", causalMaskSlices_[0], causalMaskBase_[0]);
    readPlacement("causal_mask_mxm1", causalMaskSlices_[1], causalMaskBase_[1]);
    readPlacement("probability_pack", probabilityPackSlices_, probabilityPackBase_);
    readPlacement("probability_diagonal", probabilityDiagonalSlices_, probabilityDiagonalBase_);
    if (const auto query = plan.getAs<mlir::DictionaryAttr>("query")) {
        queryIwBase_ = query.getAs<mlir::IntegerAttr>("base_row").getInt();
        const int64_t baseBank =
            query.getAs<mlir::IntegerAttr>("bank").getInt();
        queryIwBanks_.fill(baseBank);
        if (target_.uses_dedicated_slice_roles()
            && target_.memory().banks_per_slice >= 2)
            queryIwBanks_[1] = (baseBank + 1)
                % target_.memory().banks_per_slice;
    }
    const auto readSegments = [&](llvm::StringRef name, bool query) {
        const auto placement = plan.getAs<mlir::DictionaryAttr>(name);
        const auto segments = placement
            ? placement.getAs<mlir::ArrayAttr>("segments") : mlir::ArrayAttr{};
        if (!segments) return;
        const int64_t blocksPerHalf = std::max<int64_t>(1, headBlocks_ / 2);
        for (mlir::Attribute value : segments) {
            const auto segment = llvm::dyn_cast<mlir::DictionaryAttr>(value);
            const auto begin = segment
                ? segment.getAs<mlir::IntegerAttr>("reduction_begin")
                : mlir::IntegerAttr{};
            const auto bank = segment
                ? segment.getAs<mlir::IntegerAttr>("bank")
                : mlir::IntegerAttr{};
            const auto slices = segment
                ? segment.getAs<mlir::ArrayAttr>("slices")
                : mlir::ArrayAttr{};
            if (!begin || !bank || !slices) continue;
            const std::size_t group = static_cast<std::size_t>(
                std::min<int64_t>(1, begin.getInt() / blocksPerHalf));
            if (query) {
                if (slices.size() != queryIwSlices_[group].size()) continue;
                queryIwBanks_[group] = bank.getInt();
                for (std::size_t index = 0; index < slices.size(); ++index)
                    queryIwSlices_[group][index] =
                        llvm::cast<mlir::IntegerAttr>(slices[index]).getInt();
            } else {
                if (slices.size() != 2) continue;
                keyBanks_[group] = bank.getInt();
                for (std::size_t index = 0; index < 2; ++index)
                    keySlices_[group * 2 + index] =
                        llvm::cast<mlir::IntegerAttr>(slices[index]).getInt();
            }
        }
    };
    readSegments("query", true);
    readSegments("key", false);
    if (const auto value = plan.getAs<mlir::DictionaryAttr>("value")) {
        valuePackBase_ = value.getAs<mlir::IntegerAttr>("base_row").getInt();
        valuePackBanks_.fill(
            value.getAs<mlir::IntegerAttr>("bank").getInt());
        const auto slices = value.getAs<mlir::ArrayAttr>("slices");
        for (std::size_t block = 0; block < valuePackSlices_.size(); ++block)
            for (std::size_t stream = 0;
                 stream < valuePackSlices_[block].size(); ++stream)
                valuePackSlices_[block][stream] =
                    llvm::cast<mlir::IntegerAttr>(
                        slices[block * valuePackSlices_[block].size()
                            + stream]).getInt();
        if (const auto segments = value.getAs<mlir::ArrayAttr>("segments"))
            for (mlir::Attribute attribute : segments) {
                const auto segment = mlir::dyn_cast<mlir::DictionaryAttr>(attribute);
                if (!segment) continue;
                const auto begin = segment.getAs<mlir::IntegerAttr>(
                    "reduction_begin");
                const auto bank = segment.getAs<mlir::IntegerAttr>("bank");
                if (begin && bank && begin.getInt() >= 0
                    && begin.getInt() < static_cast<int64_t>(valuePackBanks_.size()))
                    valuePackBanks_[begin.getInt()] = bank.getInt();
            }
    }
    if (const auto context =
            plan.getAs<mlir::DictionaryAttr>(gatedContext ? "gated_context" : "context")) {
        if (const auto stride = context.getAs<mlir::IntegerAttr>("token_stride"))
            contextTokenStride_ = stride.getInt();
        contextBase_ =
            context.getAs<mlir::IntegerAttr>("base_row").getInt();
        const auto values = context.getAs<mlir::ArrayAttr>("slices");
        for (std::size_t i = 0; i < contextSlices_.size(); ++i)
            contextSlices_[i] = llvm::cast<mlir::IntegerAttr>(
                values[i % values.size()]).getInt();
        if (const auto packed =
                context.getAs<mlir::BoolAttr>("head_block_packed"))
            contextHeadBlockPacked_ = packed.getValue();
        if (const auto paired =
                context.getAs<mlir::BoolAttr>("hemisphere_paired"))
            contextHemispherePaired_ = paired.getValue();
        contextBanks_.fill(
            context.getAs<mlir::IntegerAttr>("bank").getInt());
        if (const auto segments = context.getAs<mlir::ArrayAttr>("segments")) {
            contextSplitBanks_ = true;
            for (mlir::Attribute attribute : segments) {
                const auto segment = mlir::dyn_cast<mlir::DictionaryAttr>(attribute);
                if (!segment) continue;
                const auto begin = segment.getAs<mlir::IntegerAttr>(
                    "reduction_begin");
                const auto bank = segment.getAs<mlir::IntegerAttr>("bank");
                if (begin && bank && begin.getInt() >= 0
                    && begin.getInt() < static_cast<int64_t>(contextBanks_.size()))
                    contextBanks_[begin.getInt()] = bank.getInt();
            }
        }
    }
    if (const auto result = plan.getAs<mlir::DictionaryAttr>("result")) {
        resultBase_ = result.getAs<mlir::IntegerAttr>("base_row").getInt();
        const auto hemisphere = result.getAs<mlir::StringAttr>("hemisphere");
        resultPartitioned_ = hemisphere && hemisphere.getValue() == "both";
    }
}

int64_t AttentionMemoryLayout::weightBase(AttentionProjectionKind projection) const
{
    return weightBases_[static_cast<std::size_t>(projection)];
}

int64_t AttentionMemoryLayout::weightAddress(AttentionProjectionKind projection,
    int64_t outputBlock, int64_t reductionBlock, int64_t localMxm,
    int64_t column) const
{
    const int64_t hiddenBlocks = hidden_ / target_.throughput().mxm_rows;
    const int64_t slotRows = target_.throughput().mxm_rows / 8;
    const auto& paging = weightPaging_[static_cast<std::size_t>(projection)];
    const int64_t item = outputBlock / 4;
    const int64_t localItem = paging.enabled
        ? (item % paging.itemsPerPage) % paging.itemsPerGroup : item;
    return weightBase(projection)
        + pagingBase(paging, item)
        + (localItem * hiddenBlocks + reductionBlock) * (2 * slotRows)
        + localMxm * slotRows + column;
}

llvm::ArrayRef<int64_t> AttentionMemoryLayout::pagingSlices(
    const WeightPagingLayout& paging, int64_t item,
    llvm::ArrayRef<int64_t> fallback) const
{
    if (!paging.enabled) return fallback;
    const int64_t page = pagingPage(paging, item);
    const int64_t groupBase = paging.pageGroupBases.empty()
        ? paging.groupBase : paging.pageGroupBases[page];
    const int64_t groupCount = paging.pageGroupCounts.empty()
        ? paging.groupCount : paging.pageGroupCounts[page];
    const int64_t group = groupBase
        + (item % paging.itemsPerPage) / paging.itemsPerGroup;
    const int64_t groupSize = static_cast<int64_t>(fallback.size());
    if (group < groupBase
        || group >= groupBase + groupCount
        || (group + 1) * groupSize
            > static_cast<int64_t>(paging.storageSlices.size()))
        return {};
    return llvm::ArrayRef<int64_t>(paging.storageSlices)
        .slice(group * groupSize, groupSize);
}

llvm::ArrayRef<int64_t> AttentionMemoryLayout::weightSlices(
    AttentionProjectionKind projection, int64_t outputBlock) const
{
    return pagingSlices(
        weightPaging_[static_cast<std::size_t>(projection)],
        outputBlock / 4, weightSlices_);
}

int64_t AttentionMemoryLayout::pagingPage(
    const WeightPagingLayout& paging, int64_t item) const
{
    if (!paging.enabled) return -1;
    if (item < 0 || paging.itemsPerPage <= 0)
        throw std::out_of_range("invalid attention weight page item");
    const int64_t page = item / paging.itemsPerPage;
    if ((!paging.pageBanks.empty()
            && page >= static_cast<int64_t>(paging.pageBanks.size()))
        || (!paging.pageGroupBases.empty()
            && page >= static_cast<int64_t>(paging.pageGroupBases.size()))
        || (!paging.pageGroupCounts.empty()
            && page >= static_cast<int64_t>(paging.pageGroupCounts.size()))
        || (!paging.pageBaseRows.empty()
            && page >= static_cast<int64_t>(paging.pageBaseRows.size())))
        throw std::out_of_range("attention weight item exceeds page count");
    return page;
}

int64_t AttentionMemoryLayout::pagingBank(
    const WeightPagingLayout& paging, int64_t item) const
{
    if (!paging.enabled || paging.pageBanks.empty()) return paging.bank;
    return paging.pageBanks[pagingPage(paging, item)];
}

int64_t AttentionMemoryLayout::pagingBase(
    const WeightPagingLayout& paging, int64_t item) const
{
    if (!paging.enabled || paging.pageBaseRows.empty()) return 0;
    return paging.pageBaseRows[pagingPage(paging, item)];
}

int64_t AttentionMemoryLayout::weightPage(
    AttentionProjectionKind projection, int64_t outputBlock) const
{
    return pagingPage(weightPaging_[static_cast<std::size_t>(projection)],
        outputBlock / 4);
}

int64_t AttentionMemoryLayout::weightBank(
    AttentionProjectionKind projection, int64_t outputBlock) const
{
    return pagingBank(weightPaging_[static_cast<std::size_t>(projection)],
        outputBlock / 4);
}

int64_t AttentionMemoryLayout::activationAddress(
    int64_t reductionBlock, int64_t tokenBlock) const
{
    return reductionBlock * seqLen_
        + tokenBlock * target_.throughput().mxm_rows;
}

int64_t AttentionMemoryLayout::projectionAddress(AttentionProjectionKind projection,
    int64_t head, int64_t tokenBlock) const
{
    const int64_t valueBase = kvHeads_ * seqLen_;
    return (projection == AttentionProjectionKind::Value ? valueBase : 0)
        + head * seqLen_ + tokenBlock * target_.throughput().mxm_rows;
}

int64_t AttentionMemoryLayout::queryIwAddress(
    int64_t head, int64_t reductionBlock, int64_t tokenBlock,
    int64_t phase) const
{
    const int64_t tile = target_.throughput().mxm_rows;
    const int64_t tokenBlocks = (seqLen_ + tile - 1) / tile;
    const int64_t blocksPerRotaryHalf = std::max<int64_t>(1, headBlocks_ / 2);
    return queryIwBase_
        + ((head * blocksPerRotaryHalf
               + reductionBlock % blocksPerRotaryHalf)
              * tokenBlocks
              + tokenBlock)
            * (tile / 8)
        + phase;
}

llvm::ArrayRef<int64_t> AttentionMemoryLayout::queryIwSlices(
    int64_t reductionBlock) const
{
    const int64_t blocksPerRotaryHalf = std::max<int64_t>(1, headBlocks_ / 2);
    const std::size_t group = static_cast<std::size_t>(
        std::min<int64_t>(1, reductionBlock / blocksPerRotaryHalf));
    return queryIwSlices_[group];
}

int64_t AttentionMemoryLayout::queryIwBank(int64_t reductionBlock) const
{
    const int64_t blocksPerRotaryHalf = std::max<int64_t>(1, headBlocks_ / 2);
    const std::size_t group = static_cast<std::size_t>(
        std::min<int64_t>(1, reductionBlock / blocksPerRotaryHalf));
    return queryIwBanks_[group];
}

int64_t AttentionMemoryLayout::keyAddress(int64_t kvHead,
    int64_t reductionBlock, int64_t keyBlock) const
{
    const int64_t blocksPerRotaryHalf = std::max<int64_t>(1, headBlocks_ / 2);
    const int64_t storageTokens = kvStorageTokens_ != 0
        ? kvStorageTokens_ : seqLen_;
    return keyBase_ + (kvHead * blocksPerRotaryHalf
               + reductionBlock % blocksPerRotaryHalf)
            * storageTokens
        + keyBlock * target_.throughput().mxm_rows;
}

llvm::ArrayRef<int64_t> AttentionMemoryLayout::keySlices(
    int64_t reductionBlock) const
{
    const int64_t blocksPerRotaryHalf = std::max<int64_t>(1, headBlocks_ / 2);
    const int64_t bank = reductionBlock / blocksPerRotaryHalf;
    return llvm::ArrayRef<int64_t>(keySlices_).slice(bank * 2, 2);
}

int64_t AttentionMemoryLayout::keyBank(int64_t reductionBlock) const
{
    const int64_t blocksPerRotaryHalf = std::max<int64_t>(1, headBlocks_ / 2);
    const std::size_t group = static_cast<std::size_t>(
        std::min<int64_t>(1, reductionBlock / blocksPerRotaryHalf));
    return keyBanks_[group];
}

int64_t AttentionMemoryLayout::scoreAccumulatorAddress(int64_t queryHead,
    int64_t queryBlock, int64_t keyBlock) const
{
    return scoreAccumulatorTokenAddress(queryHead, queryBlock,
        keyBlock * target_.throughput().mxm_rows);
}

int64_t AttentionMemoryLayout::scoreAccumulatorTokenAddress(int64_t queryHead,
    int64_t queryBlock, int64_t key) const
{
    (void)queryHead;
    (void)queryBlock;
    // QK waves sharing a physical MXM do not overlap. Keep only one
    // query-tile window in its finite accumulator SRAM and drain every final
    // partial to MEM before the next wave reuses the same rows.
    return key;
}

int64_t AttentionMemoryLayout::scoreAddress(int64_t queryHead,
    int64_t queryBlock, int64_t key) const
{
    const int64_t tokenBlocks =
        (seqLen_ + target_.throughput().mxm_rows - 1)
            / target_.throughput().mxm_rows;
    return scaledScoreBase_
        + (queryHead * tokenBlocks + queryBlock) * kvSeqLen_ + key;
}

int64_t AttentionMemoryLayout::probabilityPackAddress(int64_t queryHead,
    int64_t queryBlock, int64_t keyBlock) const
{
    const int64_t tokenBlocks = (seqLen_ + target_.throughput().mxm_rows - 1)
        / target_.throughput().mxm_rows;
    return probabilityPackBase_
        + (queryHead * tokenBlocks + queryBlock)
            * (kvSeqLen_ / target_.throughput().lanes_per_tile)
        + keyBlock;
}

int64_t AttentionMemoryLayout::probabilityDiagonalAddress(int64_t queryHead,
    int64_t queryBlock, int64_t keyBlock, int64_t diagonal) const
{
    const int64_t queryBlocks = (seqLen_ + target_.throughput().mxm_rows - 1)
        / target_.throughput().mxm_rows;
    const int64_t keyBlocks = kvSeqLen_ / target_.throughput().mxm_rows;
    return probabilityDiagonalBase_
        + ((queryHead * queryBlocks + queryBlock) * keyBlocks + keyBlock)
            * target_.throughput().tile_rows
        + diagonal;
}

int64_t AttentionMemoryLayout::valuePackAddress(int64_t head,
    int64_t reductionBlock, int64_t tokenBlock, int64_t row) const
{
    const int64_t tileRows = target_.throughput().tile_rows;
    const int64_t storageTokens = kvStorageTokens_ != 0
        ? kvStorageTokens_ : seqLen_;
    const int64_t tokenBlocks =
        storageTokens / target_.throughput().mxm_rows;
    return valuePackBase_
        + ((head * headBlocks_ + reductionBlock) * tokenBlocks
              + tokenBlock)
            * tileRows
        + row;
}

llvm::ArrayRef<int64_t> AttentionMemoryLayout::valuePackSlices(
    int64_t reductionBlock) const
{
    return valuePackSlices_.at(
        static_cast<std::size_t>(reductionBlock % valuePackSlices_.size()));
}

int64_t AttentionMemoryLayout::valuePackBank(int64_t reductionBlock) const
{
    return valuePackBanks_.at(
        static_cast<std::size_t>(reductionBlock % valuePackBanks_.size()));
}

int64_t AttentionMemoryLayout::contextAddress(
    int64_t queryHead, int64_t headBlock, int64_t token) const
{
    const int64_t tokenStride = contextTokenStride_ > 0
        ? contextTokenStride_ : seqLen_;
    if (contextSplitBanks_)
        return contextBase_ + queryHead * tokenStride + token;
    if (contextHeadBlockPacked_)
        return contextBase_
            + (queryHead * headBlocks_ + headBlock) * tokenStride + token;
    return contextBase_ + queryHead * tokenStride + token;
}

int64_t AttentionMemoryLayout::contextSlice(
    int64_t queryHead, int64_t headBlock, int64_t byte) const
{
    int64_t index = headBlock * 2 + byte;
    if (contextHeadBlockPacked_) {
        index = byte;
        if (contextHemispherePaired_) {
            const int64_t queryHeadsPerKv = queryHeads_ / kvHeads_;
            const int64_t sourceHemisphere =
                (queryHead / queryHeadsPerKv)
                % target_.memory().hemispheres;
            index += sourceHemisphere * 2;
        }
    }
    return contextSlices_.at(static_cast<std::size_t>(index));
}

int64_t AttentionMemoryLayout::contextBank(int64_t headBlock) const
{
    return contextBanks_.at(
        static_cast<std::size_t>(headBlock % contextBanks_.size()));
}

int64_t AttentionMemoryLayout::outputWeightAddress(int64_t outputGroup,
    int64_t reductionBlock, int64_t column) const
{
    const int64_t reductionBlocks = queryHeads_ * headBlocks_;
    const int64_t localGroup = outputWeightPaging_.enabled
        ? (outputGroup % outputWeightPaging_.itemsPerPage)
            % outputWeightPaging_.itemsPerGroup : outputGroup;
    return outputWeightBase_
        + pagingBase(outputWeightPaging_, outputGroup)
        + (localGroup * reductionBlocks + reductionBlock)
            * target_.throughput().tile_rows + column;
}

llvm::ArrayRef<int64_t> AttentionMemoryLayout::outputWeightSlices(
    int64_t outputGroup) const
{
    return pagingSlices(outputWeightPaging_, outputGroup,
        outputWeightSlices_);
}

int64_t AttentionMemoryLayout::outputWeightPage(
    int64_t outputGroup) const
{
    return pagingPage(outputWeightPaging_, outputGroup);
}

int64_t AttentionMemoryLayout::outputWeightBank(
    int64_t outputGroup) const
{
    return pagingBank(outputWeightPaging_, outputGroup);
}

int64_t AttentionMemoryLayout::resultAddress(
    int64_t outputGroup, int64_t token) const
{
    return resultBase_ + (outputGroup / (resultPartitioned_ ? 2 : 1)) * seqLen_ + token;
}

int64_t AttentionMemoryLayout::ropeAddress(int64_t token) const
{
    return ropeAddress(token, 0);
}

int64_t AttentionMemoryLayout::ropeAddress(
    int64_t token, int64_t frequencyBlock) const
{
    return ropeBase_ + frequencyBlock * seqLen_ + token;
}

int64_t AttentionMemoryLayout::ropeMirrorAddress(
    int64_t token, int64_t frequencyBlock) const
{
    return ropeMirrorBase_ + frequencyBlock * seqLen_ + token;
}

int64_t AttentionMemoryLayout::ropeStagingAddress(
    AttentionProjectionKind projection, int64_t head, int64_t half,
    int64_t tokenBlock, int64_t row) const
{
    return ropeStagingBase_
        + ((head * headBlocks_ + half) % ropeStagingOutputBlocks_) * ropeStagingHeadStride_
        + tokenBlock * target_.throughput().mxm_rows + row;
}

int64_t AttentionMemoryLayout::ropeProductAddress(
    AttentionProjectionKind projection, int64_t head, int64_t pairBlock,
    int64_t product, int64_t token) const
{
    const int64_t globalHead = projection == AttentionProjectionKind::Query
        ? head : queryHeads_ + head;
    const int64_t productRowsPerVector = ropeProductBankInterleaved_
        ? seqLen_ : (seqLen_ + 1) / 2;
    if (ropeProductBankInterleaved_
        && projection == AttentionProjectionKind::Key && product < 2
        && ropeProductKeySlices_.size() >= 4) {
        // The low Key products own a separate slice group and base row.
        // Applying the shared Query+Key head offset escapes that placement
        // and can overwrite long-lived Query IW rows on the same bank.
        const int64_t pairBlocks = std::max<int64_t>(1, headBlocks_ / 2);
        return ropeProductKeyBase_
            + ((head * pairBlocks + pairBlock) * 2 + product)
                * productRowsPerVector
            + token;
    }
    // Compact products 0/1 and 2/3 live on different banks (Key uses
    // different slice groups). Their row coordinates may therefore reuse
    // the same two-product span without aliasing physical SRAM cells.
    return ropeProductBase_
        + ((globalHead * (headBlocks_ / 2) + pairBlock)
               * (ropeProductBankInterleaved_ ? 2 : 4)
            + (ropeProductBankInterleaved_ ? product % 2 : product))
            * productRowsPerVector
        + (ropeProductBankInterleaved_ ? token : token / 2);
}

int64_t AttentionMemoryLayout::ropeProductSlice(
    AttentionProjectionKind projection, int64_t product,
    int64_t token, int64_t byte) const
{
    if (product < 0 || product >= 4 || token < 0
        || byte < 0 || byte >= 2)
        throw std::out_of_range("invalid RoPE product coordinate");
    const bool keyLowProduct = ropeProductBankInterleaved_
        && projection == AttentionProjectionKind::Key && product < 2
        && ropeProductKeySlices_.size() >= 4;
    const llvm::ArrayRef<int64_t> slices = keyLowProduct
        ? llvm::ArrayRef<int64_t>(ropeProductKeySlices_)
        : llvm::ArrayRef<int64_t>(ropeProductSlices_);
    const int64_t index = keyLowProduct
        ? product * 2 + byte
        : ropeProductBankInterleaved_
            ? (product % 2) * 2 + byte
            : (token % 2) * 8 + product * 2 + byte;
    if (index >= static_cast<int64_t>(slices.size()))
        throw std::out_of_range("RoPE product slice layout is incomplete");
    return slices[static_cast<std::size_t>(index)];
}

int64_t AttentionMemoryLayout::ropeProductBank(
    AttentionProjectionKind projection, int64_t baseBank,
    int64_t product) const
{
    if (!ropeProductBankInterleaved_) return baseBank;
    if (product < 0 || product >= 4)
        throw std::out_of_range("invalid RoPE product");
    // Keep every Key product on its dedicated scratch bank. The final Key
    // tensor occupies the other bank on the same compact slices, so combine
    // can sustain II=1 while product reads overlap delayed result writes.
    if (projection == AttentionProjectionKind::Key
        && ropeProductKeyBank_ >= 0)
        return ropeProductKeyBank_;
    return product < 2 ? baseBank
                       : (baseBank + 1) % target_.memory().banks_per_slice;
}

} // namespace ftlpu::compiler::schedule
