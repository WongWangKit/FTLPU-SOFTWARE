// Only closed, single-result graphs. Persistent KV is carried by ModelSession.
namespace {
int64_t cacheOption(ModuleOp module,StringRef name) {
    auto a=module->getAttrOfType<IntegerAttr>(name);
    return a?a.getInt():0;
}
struct AttentionGroup {
    kernel::AttentionGraph attention;
    kernel::RmsNormOp pre, post;
    std::optional<kernel::FfnGraph> ffn;
};
std::optional<AttentionGroup> attentionGroup(func::FuncOp f) {
    auto module=f->getParentOfType<ModuleOp>();
    if (mm::tile!=32 || !f.getBody().hasOneBlock() || f.getNumResults()!=1 ||
        module->hasAttr("ftlpu.linear_weight_bank_reservation") ||
        module->hasAttr("ftlpu.vector_bf16_spill") || f.getOps<kernel::BatchMatmulOp>().empty()) return {};
    auto graph=kernel::match_decoder_graph(f);
    if (graph.attentions.size()!=1 || graph.ffns.size()>1) return {};
    auto &a=graph.attentions.front();
    auto norm=a.query.getLhs().getDefiningOp<kernel::RmsNormOp>();
    Value input=norm?norm.getInput():a.query.getLhs();
    const auto rows=a.query.getM();
    const auto capacity=cacheOption(module,"ftlpu.kv_cache_capacity");
    const auto past=cacheOption(module,"ftlpu.decode_past_len");
    const auto current=cacheOption(module,"ftlpu.decode_current_len");
    const bool decode=current==1 && rows==1 && past>0;
    if ((capacity || past || current) &&
        (capacity<=0 || capacity%mm::tile || capacity>matmul::vector_repeat ||
         ((past || current) && !decode) || past>=capacity || rows>capacity-past))
        throw std::invalid_argument("NMX2 KV requires tile-aligned resident capacity and a valid token range");
    if (!mlir::isa<BlockArgument>(input) || a.output_gate || !rows || (!decode && rows%mm::tile) ||
        rows>hw::kMxmAccumulatorRows ||
        a.key.getLhs()!=a.query.getLhs() || a.value.getLhs()!=a.query.getLhs() ||
        !a.softmax.getCausal() || a.softmax.getAxisAttr().getInt()!=-1 ||
        a.query_rope.getHeadDim()%64 || a.query_rope.getHeadDim()!=a.key_rope.getHeadDim() ||
        a.query_rope.getHeads()%a.key_rope.getHeads() ||
        bool(a.query_norm)!=bool(a.key_norm)) return {};
    // Multi-tile prefix attention has no decoder residuals or normalization.
    if (!decode && rows!=mm::tile && (norm || a.query_norm || a.query_bias || a.key_bias ||
                          a.value_bias || !graph.ffns.empty())) return {};
    for (auto op:{a.query_transpose,a.key_transpose,a.value_transpose,a.context_transpose})
        if (op.getPermutation()!=ArrayRef<int64_t>({1,0,2})) return {};
    for (auto op:{norm,a.query_norm,a.key_norm})
        if (op && (op.getAxis()!=-1 || !mlir::isa<BlockArgument>(op.getWeight()))) return {};
    for (auto op:{a.query_bias,a.key_bias,a.value_bias})
        if (op && !mlir::isa<BlockArgument>(op.getBias())) return {};
    const auto d=a.query_rope.getHeadDim();
    if (a.query.getN()!=d*a.query_rope.getHeads() || a.key.getN()!=d*a.key_rope.getHeads() ||
        a.value.getN()!=a.key.getN() || a.output.getK()!=a.query.getN() ||
        (a.query_norm && (a.query_norm.getInput().getType().getDimSize(1)!=d ||
                          a.key_norm.getInput().getType().getDimSize(1)!=d))) return {};
    for (auto rope:{a.query_rope,a.key_rope}) {
        auto width=rope->getAttrOfType<IntegerAttr>("rotary_dim");
        if ((width && width.getInt()!=int64_t(rope.getHeadDim())) ||
            rope->hasAttr("inverse_frequencies") || rope->hasAttr("position_offset") ||
            rope->getAttr("attention_factor")!=a.query_rope->getAttr("attention_factor")) return {};
    }
    for (auto op:f.getOps<kernel::MatmulOp>()) {
        if (!mlir::isa<BlockArgument>(op.getRhs()) || !op.getRhs().getType().getElementType().isInteger(8) ||
            op.getM()!=rows || op.getK()%mm::tile || op.getN()%mm::tile || op->hasAttr("rhs_block_scales") ||
            op->hasAttr("ftlpu.fp8_scale_parameter")) return {};
    }
    for (auto op:{a.query,a.key,a.value,a.output})
        if (!op.getResult().getType().getElementType().isBF16()) return {};
    const auto ret=cast<func::ReturnOp>(f.front().getTerminator()).getOperand(0);
    const auto count=a.operations.size()+1+bool(norm);
    if (graph.ffns.empty()) {
        if (ret!=a.output.getResult() || f.front().getOperations().size()!=count) return {};
        return AttentionGroup{a,norm,{},{}};
    }
    auto &ff=graph.ffns.front();
    auto post=ff.gate.getLhs().getDefiningOp<kernel::RmsNormOp>();
    if (!post || !norm || post.getAxis()!=-1 || !mlir::isa<BlockArgument>(post.getWeight()) ||
        ff.up.getLhs()!=post.getResult() ||
        !ff.output.getResult().getType().getElementType().isBF16() ||
        f.front().getOperations().size()!=count+ff.operations.size()+3) return {};
    auto sum=[](Value v,Value x,Value y) {
        auto op=v.getDefiningOp<kernel::ElementwiseOp>();
        return op && op.getKind()=="add" && ((op.getLhs()==x && op.getRhs()==y) ||
                                             (op.getLhs()==y && op.getRhs()==x));
    };
    if (!sum(post.getInput(),input,a.output.getResult()) ||
        !sum(ret,post.getInput(),ff.output.getResult())) return {};
    return AttentionGroup{a,norm,post,ff};
}

// Use the same resource solver for a projection inside a graph and for
// standalone Kernel IR. The temporary function contains only SSA operators.
DictionaryAttr projectionRegion(func::FuncOp f, kernel::MatmulOp root,
                                const PlanPassOptions &options,kernel::FfnGraph *ff=nullptr) {
    OpBuilder b(f.getContext());
    auto loc=f.getLoc();
    OwningOpRef<ModuleOp> scope=ModuleOp::create(loc);
    (*scope)->setAttrs(f->getParentOfType<ModuleOp>()->getAttrs());
    SmallVector<Value> args{root.getLhs(),root.getRhs()};
    if (ff) args={ff->gate.getLhs(),ff->gate.getRhs(),ff->up.getRhs(),root.getRhs()};
    SmallVector<Type> types;
    for (auto arg:args) types.push_back(arg.getType());
    auto region=func::FuncOp::create(loc,"projection",b.getFunctionType(types,{root.getResult().getType()}));
    scope->push_back(region);
    b.setInsertionPointToStart(region.addEntryBlock());
    IRMapping mapping;
    for (auto [v,arg]:llvm::zip(args,region.getArguments())) mapping.map(v,arg);
    for (auto &op:f.front()) {
        if (&op!=root.getOperation() && (!ff || !llvm::is_contained(ff->operations,&op))) continue;
        auto *copy=b.clone(op,mapping);
        if (auto columns=copy->getAttr("ftlpu.attention_projection_tile_n"))
            copy->setAttr("ftlpu.output_tile_n",columns);
    }
    func::ReturnOp::create(b,loc,mapping.lookup(root.getResult()));
    auto record=plan::planResidentMatmuls(region,options);
    (*scope)->setAttr("ftlpu.plan.entry",b.getStringAttr("native"));
    (*scope)->setAttr("ftlpu.plan.word_lanes",b.getI64IntegerAttr(mm::tile));
    if (!record || failed(plan::verifyResidentMatmuls(*scope,record)))
        throw std::invalid_argument("invalid attention projection Plan");
    return record;
}

} // namespace

DictionaryAttr attentionStreamBindings(func::FuncOp f) {
    auto group=attentionGroup(f);
    if (!group) throw std::invalid_argument("attention graph changed after planning");
    auto &a=group->attention;
    native::AttentionProgram p{};
    auto module=f->getParentOfType<ModuleOp>();
    p.capacity=U(cacheOption(module,"ftlpu.kv_cache_capacity"));
    p.past=U(cacheOption(module,"ftlpu.decode_past_len"));
    auto arg=[](Value v) {
        auto input=dyn_cast<BlockArgument>(v);
        if (!input) throw std::invalid_argument("native attention expects a public argument");
        return input.getArgNumber();
    };
    auto norm=[&](kernel::RmsNormOp op) {
        native::AttentionProgram::Norm n;
        if (op) n={int(arg(op.getWeight())),op.getEpsilon().convertToFloat()};
        return n;
    };
    p.pre=norm(group->pre); p.post=norm(group->post);
    p.query=norm(a.query_norm); p.key=norm(a.key_norm);
    p.input=arg(group->pre?group->pre.getInput():a.query.getLhs());
    p.heads=U(a.query_rope.getHeads()); p.kv_heads=U(a.key_rope.getHeads());
    auto headGroup=[](kernel::RopeOp op) {
        auto group=op->getAttrOfType<IntegerAttr>("ftlpu.triton_rope_head_group");
        if (!group) return 1u;
        if (group.getInt()!=2 || op.getHeads()%2 || op.getHeadDim()!=128)
            throw std::invalid_argument("invalid native RoPE head group");
        return 2u;
    };
    p.query_group=headGroup(a.query_rope);
    p.key_group=headGroup(a.key_rope);
    p.dim=U(a.query_rope.getHeadDim());
    p.theta=a.query_rope.getTheta().convertToFloat();
    auto factor=a.query_rope->getAttrOfType<FloatAttr>("attention_factor");
    p.factor=factor?factor.getValue().convertToFloat():1.f;
    p.score_scale=a.softmax.getScale().convertToFloat();
    unsigned i=0;
    for (auto bias:{a.query_bias,a.key_bias,a.value_bias}) {
        if (bias) p.bias[i]=arg(bias.getBias());
        ++i;
    }
    SmallVector<kernel::MatmulOp> ops{a.query,a.key,a.value,a.output};
    if (group->ffn) ops.append({group->ffn->gate,group->ffn->up,group->ffn->output});
    Builder b(f.getContext());
    NamedAttrList config;
    SmallVector<int64_t> weights;
    for(auto op:ops)weights.push_back(arg(op.getRhs()));
    config.set("weights",b.getDenseI64ArrayAttr(weights));
    for (auto name:{"weight_page_slices","weight_slice_bases","weight_alternate_bases"}) {
        auto bound=f->getAttr(std::string("ftlpu.")+name);
        if (!bound) throw std::invalid_argument("missing attention weight placement");
        config.set(name,bound);
    }
    config.set("bias",b.getDenseI32ArrayAttr(p.bias));
    config.set("input",b.getI64IntegerAttr(p.input));
    config.set("heads",b.getI64IntegerAttr(p.heads));
    config.set("kv_heads",b.getI64IntegerAttr(p.kv_heads));
    config.set("dim",b.getI64IntegerAttr(p.dim));
    config.set("capacity",b.getI64IntegerAttr(p.capacity));
    config.set("past",b.getI64IntegerAttr(p.past));
    config.set("query_group",b.getI64IntegerAttr(p.query_group));
    config.set("key_group",b.getI64IntegerAttr(p.key_group));
    config.set("theta",b.getF32FloatAttr(p.theta));
    config.set("factor",b.getF32FloatAttr(p.factor));
    config.set("score_scale",b.getF32FloatAttr(p.score_scale));
    config.set("pre_gamma",b.getI64IntegerAttr(p.pre.gamma));
    config.set("pre_epsilon",b.getF32FloatAttr(p.pre.epsilon));
    config.set("query_gamma",b.getI64IntegerAttr(p.query.gamma));
    config.set("query_epsilon",b.getF32FloatAttr(p.query.epsilon));
    config.set("key_gamma",b.getI64IntegerAttr(p.key.gamma));
    config.set("key_epsilon",b.getF32FloatAttr(p.key.epsilon));
    config.set("post_gamma",b.getI64IntegerAttr(p.post.gamma));
    config.set("post_epsilon",b.getF32FloatAttr(p.post.epsilon));
    return config.getDictionary(f.getContext());
}
namespace {
rt::BinaryProgram emitAttentionProgram(func::FuncOp f,ArrayAttr plans,rt::OperatorMap *map) {
    auto region=cast<device::TaskView>(f.front().front());
    auto config=region->getAttrOfType<DictionaryAttr>("config");
    auto ports=cast<DictionaryAttr>(region.getInputPorts()[0]);
    auto weights=ports.getAs<DenseI64ArrayAttr>("weights");
    auto bias=ports.getAs<DenseI32ArrayAttr>("bias");
    if(!weights || !bias || bias.size()!=3 || region.getNumOperands()!=f.getNumArguments() ||
       !llvm::equal(region.getOperands(),f.getArguments()))
        throw std::invalid_argument("invalid resident attention ports");
    native::AttentionProgram p{};
    llvm::copy(bias.asArrayRef(),p.bias);
    p.input=ports.getAs<IntegerAttr>("input").getInt();
    p.heads=config.getAs<IntegerAttr>("heads").getInt();
    p.kv_heads=config.getAs<IntegerAttr>("kv_heads").getInt();
    p.dim=config.getAs<IntegerAttr>("dim").getInt();
    p.capacity=config.getAs<IntegerAttr>("capacity").getInt();
    p.past=config.getAs<IntegerAttr>("past").getInt();
    p.query_group=config.getAs<IntegerAttr>("query_group").getInt();
    p.key_group=config.getAs<IntegerAttr>("key_group").getInt();
    p.theta=config.getAs<FloatAttr>("theta").getValue().convertToFloat();
    p.factor=config.getAs<FloatAttr>("factor").getValue().convertToFloat();
    p.score_scale=config.getAs<FloatAttr>("score_scale").getValue().convertToFloat();
    p.pre.gamma=ports.getAs<IntegerAttr>("pre_gamma").getInt();
    p.pre.epsilon=config.getAs<FloatAttr>("pre_epsilon").getValue().convertToFloat();
    p.query.gamma=ports.getAs<IntegerAttr>("query_gamma").getInt();
    p.query.epsilon=config.getAs<FloatAttr>("query_epsilon").getValue().convertToFloat();
    p.key.gamma=ports.getAs<IntegerAttr>("key_gamma").getInt();
    p.key.epsilon=config.getAs<FloatAttr>("key_epsilon").getValue().convertToFloat();
    p.post.gamma=ports.getAs<IntegerAttr>("post_gamma").getInt();
    p.post.epsilon=config.getAs<FloatAttr>("post_epsilon").getValue().convertToFloat();
    auto module=f->getParentOfType<ModuleOp>();
    if(p.capacity!=cacheOption(module,"ftlpu.kv_cache_capacity") ||
       p.past!=cacheOption(module,"ftlpu.decode_past_len"))
        throw std::invalid_argument("resident Stream KV cache policy mismatch");
    unsigned weightBank=U(f->getAttrOfType<IntegerAttr>("ftlpu.nmx2_weight_bank").getInt());
    const auto width=config.getAs<IntegerAttr>("weight_page_slices");
    const auto bases=config.getAs<DenseI64ArrayAttr>("weight_slice_bases");
    const auto alt=config.getAs<DenseI64ArrayAttr>("weight_alternate_bases");
    if (!alt || alt.size()!=weights.size() || !bases || bases.size()!=weights.size() || !width ||
        (width.getInt()!=1 && width.getInt()!=rt::Nmx2Page::max_slices))
        throw std::invalid_argument("invalid resident attention weight slice count");
    for (auto item:plans) {
        auto record=cast<DictionaryAttr>(item);
        auto stages=record.getAs<ArrayAttr>("stages");
        if (stages.size()==3) {
            p.scratch_rows=U(number(record,"scratch_rows"));
            p.panel_batch=U(number(record,"panel_batch"));
            p.overlap=flag(record,"overlap_swiglu");
        }
        for (auto s:stages) {
            const auto index=p.projections.size();
            auto task=decodeStage(cast<DictionaryAttr>(s),streams(record),U(mm::resident_units.unit(1)));
            task.spec.page_slices=U(width.getInt());
            if (task.spec.page_slices>1 && (!task.spec.int8_weight || !AxiProfile::distributed))
                throw std::invalid_argument("striped attention requires distributed INT8 pages");
            if (index>=bases.size() || bases[index]!=20+index*task.spec.page_slices)
                throw std::invalid_argument("invalid resident attention weight group");
            task.spec.weight={U(bases[index]),weightBank,0};
            if (alt[index] != -1) {
                if (task.plan.page_count() < 2 || !llvm::is_contained(bases.asArrayRef(),alt[index]))
                    throw std::invalid_argument("invalid alternate attention weight group");
                task.spec.alternate_slice=U(alt[index]);
            }
            task.spec.scale={20+4*U(index),1-weightBank,0};
            if(index>=weights.size() || weights[index]<0 || weights[index]>=f.getNumArguments())
                throw std::invalid_argument("invalid attention weight port");
            p.projections.push_back({U(weights[index]),task});
        }
    }
    // A borrowed group must itself be paged and dead throughout the
    // borrowing region. Recheck this on independently replayed Stream IR.
    unsigned regionStart=0;
    for (auto item:plans) {
        auto stages=cast<DictionaryAttr>(item).getAs<ArrayAttr>("stages");
        const auto end=regionStart+stages.size();
        for (unsigned i=regionStart; i<end; ++i) {
            if (alt[i]==-1) continue;
            const auto j=std::distance(bases.asArrayRef().begin(),
                llvm::find(bases.asArrayRef(),alt[i]));
            if ((j>=regionStart && j<end) || p.projections.at(j).task.plan.page_count()<2 ||
                llvm::count(alt.asArrayRef().slice(regionStart,stages.size()),alt[i])!=1)
                throw std::invalid_argument("invalid resident attention weight buffer lifetime");
        }
        regionStart=unsigned(end);
    }
    if(weights.size()!=p.projections.size() || (weights.size()!=4 && weights.size()!=7))
        throw std::invalid_argument("incomplete resident attention projections");
    auto result=native::emit_attention(p,map);
    for (unsigned i=0;i<f.getNumArguments();++i)
        if (llvm::count_if(result.bindings,[i](auto &b){return b.access==rt::BindingAccess::Input && b.index==i;})!=1)
            throw std::invalid_argument("native attention requires distinct inputs without unused arguments");
    return result;
}
} // namespace

bool has_resident_attention(func::FuncOp f) { return attentionGroup(f).has_value(); }

ArrayAttr plan_attention(func::FuncOp f,const PlanPassOptions &options) {
    if (options.io!=PlanPassOptions::Io::Resident) return {};
    auto group=attentionGroup(f);
    if (!group) return {};
    auto &a=group->attention;
    SmallVector<Attribute> plans;
    for (auto op:{a.query,a.key,a.value,a.output})
        plans.push_back(projectionRegion(f,op,options));
    if (group->ffn) plans.push_back(projectionRegion(f,group->ffn->output,options,&*group->ffn));
    auto module=f->getParentOfType<ModuleOp>();
    for (auto [index,op]:llvm::enumerate(std::array{a.query_rope,a.key_rope})) {
        if (auto group=op->getAttr("ftlpu.triton_rope_head_group")) {
            NamedAttrList record(cast<DictionaryAttr>(plans[index]));
            record.set("rope_head_group",group);
            plans[index]=record.getDictionary(f.getContext());
        }
    }
    if (module->hasAttr("ftlpu.kv_cache_capacity")) {
        NamedAttrList record(cast<DictionaryAttr>(plans.front()));
        Builder b(f.getContext());
        for (auto name:{"ftlpu.kv_cache_capacity","ftlpu.decode_past_len","ftlpu.decode_current_len"})
            record.set(name,b.getI64IntegerAttr(cacheOption(module,name)));
        plans.front()=record.getDictionary(f.getContext());
    }
    return ArrayAttr::get(f.getContext(),plans);
}
