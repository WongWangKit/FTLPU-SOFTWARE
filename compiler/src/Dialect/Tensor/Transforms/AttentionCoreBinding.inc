namespace ftlpu::compiler::tensor {

// One complete 32-key Flash tile family. All words are ordinary planar;
// the layout records mathematical ownership, not a distributed16 swizzle.
mlir::FailureOr<mlir::DictionaryAttr> planFlashTileMemory(
    mlir::OpBuilder& b, mlir::DictionaryAttr resources,
    const target::LPUTargetModel& target)
{
    mlir::NamedAttrList plan;
    tensor::PhysicalMemoryAllocator allocator(target);
    llvm::SmallVector<int64_t> availableSlices;
    for(int64_t slice=0;slice<target.memory().slices_per_hemisphere;++slice)availableSlices.push_back(slice);
    const auto add=[&](llvm::StringRef name,int64_t first,int64_t bank) {
        auto resource=resources.getAs<mlir::DictionaryAttr>(name);
        if (!resource) throw std::runtime_error("missing Flash Plan resource "+name.str());
        const int64_t planes=resource.getAs<mlir::IntegerAttr>("word_planes").getInt();
        const int64_t count=resource.getAs<mlir::IntegerAttr>("words").getInt();
        if (count>target.memory().sram_depth_rows)
            throw std::runtime_error("Flash port "+name.str()+" requires "+std::to_string(count)+
                " MEM rows, target depth "+std::to_string(target.memory().sram_depth_rows));
        llvm::SmallVector<int64_t> slices;
        for(int64_t i=0;i<planes;++i)slices.push_back(first+i);
        auto selected=allocator.allocate({name.str(),planes,0,count,0,1,slices,true,{bank},{}});
        if(mlir::failed(selected))selected=allocator.allocate({name.str(),planes,0,count,0,1,
            availableSlices,true,{bank},{}});
        if(mlir::failed(selected)) {
            llvm::SmallVector<int64_t> otherBanks;
            for(int64_t bnk=0;bnk<target.memory().banks_per_slice;++bnk)if(bnk!=bank)otherBanks.push_back(bnk);
            if(!otherBanks.empty())selected=allocator.allocate({name.str(),planes,0,count,0,1,
                availableSlices,true,otherBanks,{}});
        }
        if(mlir::failed(selected))throw std::runtime_error("Flash resource allocation failed: "+name.str());
        slices.assign(selected->slices.begin(),selected->slices.end());bank=selected->bank;
        plan.set(name,tensor::bindPlanarWordPort(b,resource,slices,bank,selected->base_row));
    };
    add("query",0,0); add("key",4,0); add("value",8,0);
    add("score",0,1); add("score_alt",2,1); add("scaled",4,1);
    add("causal_mask",10,0); add("exp",12,0); add("inverse",16,0);
    add("context",20,1);
    if (resources.get("sink")) add("sink",24,0);
    return plan.getDictionary(b.getContext());
}

mlir::FailureOr<mlir::DictionaryAttr> bindAttentionCoreMemory(
    mlir::OpBuilder& builder, mlir::DictionaryAttr config,
    const target::LPUTargetModel& target, mlir::DictionaryAttr selectedResources)
{
    if (!selectedResources) throw std::runtime_error("missing selected attention ports");
    auto strategy=config.getAs<mlir::StringAttr>("attention_strategy");
    if (strategy && strategy.getValue()=="flash_tile")
        return planFlashTileMemory(builder,selectedResources,target);
    const auto port=[&](llvm::StringRef name) {
        auto resource=selectedResources.getAs<mlir::DictionaryAttr>(name);
        if (!resource) throw std::runtime_error("missing dense attention port "+name.str());
        return resource;
    };
    const auto number=[&](llvm::StringRef name,llvm::StringRef key) {
        return port(name).getAs<mlir::IntegerAttr>(key).getInt();
    };
    const int64_t queryRows=number("query","words"), keyRows=number("key","words"), valueRows=number("value","words");
    const int64_t halfBlocks=number("query","reduction_split"), headBlocks=number("query","head_dim")/target.throughput().mxm_rows;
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
    auto key = allocate("key", number("key","word_planes"), 0, keyRows, 0, 2, 1, query1);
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
    auto score0 = allocate("score", number("score","word_planes"), 0, number("score","words"), 1, 3, 1, query1);
    auto score1 = target.throughput().mxms_per_hemisphere == 1 ? score0
        : allocate("score_mxm1", number("score_mxm1","word_planes"), 0, number("score_mxm1","words"), 1, 3, 1, query1);
    auto exp0 = allocate("exp", number("exp","word_planes"), 0, number("exp","words"), 2, 3, 0);
    auto exp1 = target.throughput().mxms_per_hemisphere == 1 ? exp0
        : allocate("exp_mxm1", number("exp_mxm1","word_planes"), 0, number("exp_mxm1","words"), 2, 3, 0);
    auto mask0 = allocate("mask", number("causal_mask","word_planes"), 0, number("causal_mask","words"), 0, 3, 0);
    auto mask1 = allocate("mask_mxm1", number("causal_mask_mxm1","word_planes"), 0, number("causal_mask_mxm1","words"), 0, 3, 0);
    if (mlir::failed(score0) || mlir::failed(score1)
        || mlir::failed(exp0) || mlir::failed(exp1)
        || mlir::failed(mask0) || mlir::failed(mask1)) return mlir::failure();
    auto pack = allocate("probability_pack", number("probability_pack","word_planes"), valueBase + valueRows,
        number("probability_pack","words"), 2, 4, 0);
    // P may stream from the final softmax ALU directly through wide SXM.
    // Its destination is already live during softmax, and must not share a
    // physical MEM ICU with score reads even when the address ranges differ.
    llvm::SmallVector<int64_t> diagonalExcluded(score0->slices.begin(), score0->slices.end());
    for (int64_t slice : score1->slices)
        if (!llvm::is_contained(diagonalExcluded, slice)) diagonalExcluded.push_back(slice);
    auto diagonal = allocate("probability_diagonal", number("probability_diagonal","word_planes"), 0,
        number("probability_diagonal","words"), 2, 5, 1, diagonalExcluded);
    auto context = allocate("context", number("context","word_planes"), 0, number("context","words"), 4, 6, 1);
    if (mlir::failed(pack) || mlir::failed(diagonal) || mlir::failed(context))
        return mlir::failure();

    const auto bind = [&](llvm::StringRef name,llvm::ArrayRef<int64_t> slices,int64_t bank,int64_t base) {
        if (int64_t(slices.size())!=number(name,"word_planes"))
            throw std::runtime_error("dense attention slice width conflicts with Plan for "+name.str());
        mlir::NamedAttrList bound(tensor::bindPlanarWordPort(builder,port(name),slices,bank,base));
        bound.erase("reduction_split");
        return bound.getDictionary(builder.getContext());
    };
    const auto fromAllocation = [&](llvm::StringRef name, const tensor::PhysicalAllocation& allocation) {
        return bind(name,allocation.slices,allocation.bank,allocation.base_row);
    };
    const auto segment = [&](int64_t begin, int64_t end, int64_t bank, int64_t base,
                             llvm::ArrayRef<int64_t> slices) {
        return builder.getDictionaryAttr({
            builder.getNamedAttr("reduction_begin", builder.getI64IntegerAttr(begin)),
            builder.getNamedAttr("reduction_end", builder.getI64IntegerAttr(end)),
            builder.getNamedAttr("bank", builder.getI64IntegerAttr(bank)),
            builder.getNamedAttr("base_row", builder.getI64IntegerAttr(base)),
            builder.getNamedAttr("slices", builder.getI64ArrayAttr(slices)),
        });
    };
    mlir::NamedAttrList query(bind("query",query0,0,0));
    query.set("segments", builder.getArrayAttr({
        segment(0, halfBlocks, 0, 0, query0),
        segment(halfBlocks, std::max(halfBlocks, headBlocks), 1, 0, query1)}));
    mlir::NamedAttrList keyPlacement(fromAllocation("key",*key));
    keyPlacement.set("segments", builder.getArrayAttr({
        segment(0, halfBlocks, key->bank, key->base_row, llvm::ArrayRef<int64_t>(key->slices).take_front(2)),
        segment(halfBlocks, std::max(halfBlocks, headBlocks), key->bank, key->base_row,
            llvm::ArrayRef<int64_t>(key->slices).take_back(2))}));
    return builder.getDictionaryAttr({
        builder.getNamedAttr("query", query.getDictionary(builder.getContext())),
        builder.getNamedAttr("key", keyPlacement.getDictionary(builder.getContext())),
        builder.getNamedAttr("value", bind("value",valueSlices,0,valueBase)),
        builder.getNamedAttr("score", fromAllocation("score", *score0)),
        builder.getNamedAttr("score_mxm1", fromAllocation("score_mxm1", *score1)),
        builder.getNamedAttr("exp", fromAllocation("exp", *exp0)),
        builder.getNamedAttr("exp_mxm1", fromAllocation("exp_mxm1", *exp1)),
        builder.getNamedAttr("causal_mask", fromAllocation("causal_mask", *mask0)),
        builder.getNamedAttr("causal_mask_mxm1", fromAllocation("causal_mask_mxm1", *mask1)),
        builder.getNamedAttr("probability_pack", fromAllocation("probability_pack", *pack)),
        builder.getNamedAttr("probability_diagonal", fromAllocation("probability_diagonal", *diagonal)),
        builder.getNamedAttr("context", fromAllocation("context",*context)),
    });
}

} // namespace ftlpu::compiler::tensor
