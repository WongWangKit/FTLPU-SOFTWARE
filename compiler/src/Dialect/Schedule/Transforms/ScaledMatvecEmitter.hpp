// Included in VectorAluScheduleEmitter's private namespace. This primitive
// retains a scaled matrix while streaming BF16 values into MXM IW;
// the contraction never reloads the scaled matrix from MEM.
// Its optional scaled-residual epilogue consumes the returning MXM stream.
mlir::LogicalResult planScaledMatvecRoles(kernel::ScaledMatvecOp op,
    mlir::IRRewriter& r,const target::LPUTargetModel& target,bool graphPrototypes)
{
    struct Role { const char *name; mlir::DictionaryAttr home; };
    llvm::SmallVector<Role> roles;
    for(const char *name:{"matrix_placement","scale_placement","vector_placement",
            "scaled_placement","product_placement","value_placement",
            "coefficient_placement","correction_placement","updated_placement",
            "query_placement","readout_placement"})
        if(auto p=op->getAttrOfType<mlir::DictionaryAttr>(name))roles.push_back({name,p});
    const auto legal=[&](mlir::DictionaryAttr p) {
        const auto bank=p.getAs<mlir::IntegerAttr>("bank").getInt();
        const auto base=p.getAs<mlir::IntegerAttr>("base_row").getInt();
        const auto rows=p.getAs<mlir::IntegerAttr>("instruction_count").getInt();
        if(bank<0 || bank>=target.memory().banks_per_slice || base<0 || rows<=0 ||
            base>target.memory().sram_depth_rows || rows>target.memory().sram_depth_rows-base)return false;
        return llvm::all_of(p.getAs<mlir::ArrayAttr>("slices"),[&](mlir::Attribute a) {
            const auto id=llvm::cast<mlir::IntegerAttr>(a).getInt();
            return id>=0 && id<target.memory().slices_per_hemisphere;
        });
    };
    tensor::PhysicalMemoryAllocator allocator(target);
    llvm::SmallVector<int64_t> candidates;
    for(int64_t s=0;s<target.memory().slices_per_hemisphere;++s)candidates.push_back(s);
    if(graphPrototypes) {
        // These are only edge-role preferences. The graph owns their actual
        // liveness and may give two returned values different final homes.
        // Preserve existing legal preferences, but never let a historical
        // slice ID reject the target before graph allocation can take over.
        // The marker is removed only after that graph plan is complete.
        op->setAttr("ftlpu.graph_role_prototypes",r.getUnitAttr());
        std::set<std::pair<int64_t,int64_t>> occupied;
        for(const auto& role:roles)if(legal(role.home))
            for(auto s:role.home.getAs<mlir::ArrayAttr>("slices"))
                occupied.emplace(role.home.getAs<mlir::IntegerAttr>("bank").getInt(),
                    llvm::cast<mlir::IntegerAttr>(s).getInt());
        for(auto [bank,slice]:occupied)
            if(mlir::failed(allocator.reserve({"native.role.preference",{slice},0,
                    target.memory().sram_depth_rows,0,1,true,bank})))
                return op.emitError("invalid native role preference reservation");
    }
    for(const auto& role:roles) {
        if(graphPrototypes && legal(role.home))continue;
        auto p=role.home;
        llvm::SmallVector<int64_t> preferred,banks;
        for(auto s:p.getAs<mlir::ArrayAttr>("slices"))
            preferred.push_back(llvm::cast<mlir::IntegerAttr>(s).getInt());
        const auto originalBank=p.getAs<mlir::IntegerAttr>("bank").getInt();
        if(originalBank>=0 && originalBank<target.memory().banks_per_slice)banks.push_back(originalBank);
        for(int64_t bank=0;bank<target.memory().banks_per_slice;++bank)
            if(bank!=originalBank)banks.push_back(bank);
        const auto base=p.getAs<mlir::IntegerAttr>("base_row").getInt();
        const auto rows=p.getAs<mlir::IntegerAttr>("instruction_count").getInt();
        // Standalone kernels conservatively retain all public arguments and
        // returned values for the full invocation. In particular, readout
        // cannot overwrite the updated state just because the graph form
        // usually relocates those two outputs later.
        auto chosen=allocator.allocate({role.name,int64_t(preferred.size()),base,rows,
            0,1,preferred,true,banks,{}});
        if(mlir::failed(chosen))chosen=allocator.allocate({role.name,int64_t(preferred.size()),base,rows,
            0,1,candidates,true,banks,{}});
        if(mlir::failed(chosen))return op.emitError("native public role cannot fit physical MEM queues: ")<<role.name;
        llvm::SmallVector<mlir::Attribute> ids;
        for(auto id:chosen->slices)ids.push_back(r.getI64IntegerAttr(id));
        mlir::NamedAttrList planned(p);
        planned.set("slices",r.getArrayAttr(ids));
        planned.set("bank",r.getI64IntegerAttr(chosen->bank));
        planned.set("base_row",r.getI64IntegerAttr(chosen->base_row));
        op->setAttr(role.name,planned.getDictionary(r.getContext()));
    }
    return mlir::success();
}

mlir::LogicalResult planScaledMatvecMemory(mlir::func::FuncOp function,
    const target::LPUTargetModel& target,bool graphPrototypes)
{
    mlir::IRRewriter r(function.getContext());
    for (auto op : function.getOps<kernel::ScaledMatvecOp>()) {
        if (target.memory().bytes_per_word!=32 || target.throughput().mxm_weight_buffers<2)
            return op.emitError("streamed scaled_matvec requires 32-lane vectors and two MXM weight buffers");
        auto m=llvm::cast<mlir::RankedTensorType>(op.getMatrix().getType());
        auto d=llvm::cast<mlir::RankedTensorType>(op.getScale().getType());
        auto k=llvm::cast<mlir::RankedTensorType>(op.getVector().getType());
        auto p=llvm::cast<mlir::RankedTensorType>(op.getProduct().getType());
        if(m.getRank()!=2 || d.getRank()!=2 || k.getRank()!=2 || p.getRank()!=2
            || (!m.getElementType().isF32() && !m.getElementType().isBF16())
            || d.getElementType()!=m.getElementType() || p.getElementType()!=m.getElementType()
            || !k.getElementType().isBF16()
            || op.getScaled().getType()!=m || k.getDimSize(0)<=0
            || k.getDimSize(0)>32 || d.getDimSize(0)!=1
            || d.getDimSize(1)>32 || d.getDimSize(1)<static_cast<int64_t>(op.getGroupOffset())+k.getDimSize(0)
            || m.getDimSize(1)!=k.getDimSize(1)
            || m.getDimSize(0)%k.getDimSize(0) || m.getDimSize(1)%32
            || p.getDimSize(0)!=k.getDimSize(0)
            || p.getDimSize(1)!=m.getDimSize(0)/k.getDimSize(0) || p.getDimSize(1)%32)
            return op.emitError("scaled_matvec needs matching FP32 or BF16 matrix/scale/product, BF16 vector, K/V multiples of 32");
        const auto fp32Policy=function->getParentOfType<mlir::ModuleOp>()->getAttrOfType<mlir::BoolAttr>("ftlpu.vector_fp32_ingress");
        const bool full=fp32Policy && fp32Policy.getValue() && m.getElementType().isF32();
        if(op->hasAttr("matrix_placement")) continue;
        auto resources=op->getAttrOfType<mlir::DictionaryAttr>("ftlpu.scaled_matvec_resources");
        if (!resources) return op.emitError("scaled_matvec is missing Plan port and scratch geometry");
        auto bind=[&](llvm::StringRef name,int64_t slice,int64_t bank=1) {
            auto port=resources.getAs<mlir::DictionaryAttr>(name);
            if (!port) return;
            int64_t planes=port.getAs<mlir::IntegerAttr>("word_planes").getInt();
            llvm::SmallVector<int64_t> ids;
            for (int64_t i=0;i<planes;++i) ids.push_back(slice+i);
            op->setAttr(name,tensor::bindPlanarWordPort(r,port,ids,bank,0));
        };
        bind("matrix_placement",0); bind("scale_placement",4); bind("vector_placement",8);
        bind("scaled_placement",12); bind("product_placement",16); bind("scale_table",20);
        bind("value_placement",24); bind("coefficient_placement",full?28:26);
        bind("correction_placement",36); bind("coefficient_table",40); bind("updated_placement",44);
        bind("correction_table",full?48:50); bind("correction_table_alt",full?48:50,0);
        bind("query_placement",full?32:30); bind("readout_placement",44);
        op->removeAttr("ftlpu.scaled_matvec_resources");
        if(mlir::failed(planScaledMatvecRoles(op,r,target,graphPrototypes)))return mlir::failure();
    }
    return mlir::success();
}
