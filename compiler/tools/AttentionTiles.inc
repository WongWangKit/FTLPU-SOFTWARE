// Materialize reusable logical fragments before the connected planner expands
// individual rows. These are typed Kernel templates, not executable images.
// The same Q/K/V templates produce every stripe, including the short last one.
// Keys are never truncated to the query interval.
namespace attention_tiles {
using I = std::int64_t;
namespace fc = ftlpu::compiler;
namespace fs = std::filesystem;
using Type = mlir::RankedTensorType;
using Op = mlir::Operation;
using Value = mlir::Value;

static void require(bool ok,const char *why) {
    if(!ok) throw std::runtime_error(std::string("attention tiling: ")+why);
}
static Type tensor(Value v) {
    auto t=llvm::dyn_cast<Type>(v.getType());
    require(t && t.hasStaticShape() && t.getRank()>0 && t.getNumElements()>0,"static tensors required");
    return t;
}
static Op *producer(Value v,llvm::StringRef expected) {
    auto *p=v.getDefiningOp();
    require(p && p->getName().getStringRef()==expected && p->getNumResults()==1,"unexpected operand producer");
    return p;
}

// A row projection has no reduction over tokens. Rebuild only the leading
// dimension, retaining the complete hidden axis, scale grid and head order.
struct Projection {
    Value x,w,gain,pos;
    std::vector<Op *> ops,chain;
    I tokens,heads,width;
    Projection(Value value,bool rotary,I s,I h,I d):tokens(s),heads(h),width(d) {
        auto peel=[&](llvm::StringRef name,std::initializer_list<I> dims) {
            require(value.hasOneUse() && tensor(value).getShape()==llvm::ArrayRef<I>(dims),
                    "shared or interleaved head view");
            auto *op=producer(value,name);
            ops.push_back(op);
            value=op->getOperand(0);
            return op;
        };
        peel("ftlpu.kernel.reshape",{1,s,h,d});
        if(rotary) {
            pos=peel("ftlpu.kernel.multi_axis_rope",{s,h,d})->getOperand(1);
            peel("ftlpu.kernel.reshape",{s,h,d});
            auto *rms=peel("ftlpu.kernel.rms_norm",{s*h,d});
            gain=rms->getOperand(1);
            require(llvm::isa<mlir::BlockArgument>(pos) && llvm::isa<mlir::BlockArgument>(gain) &&
                    tensor(pos).getRank()==2 && tensor(pos).getDimSize(0)==s &&
                    tensor(gain).getShape()==llvm::ArrayRef<I>({d}),"external positions and head gain required");
        }
        peel("ftlpu.kernel.reshape",{s*h,d});
        require(tensor(value).getElementType().isBF16(),"BF16 activation required");
        auto *cast=peel("ftlpu.kernel.vector_alu",{s,h*d});
        require(cast->getOperand(1)==value && cast->getAttrOfType<mlir::StringAttr>("kind") &&
                cast->getAttrOfType<mlir::StringAttr>("kind").getValue()=="cast" &&
                tensor(value).getElementType().isF32() && tensor(value).getShape()==llvm::ArrayRef<I>({s,h*d}),
                "expected FP32 to BF16 cast");
        for(auto *u:value.getUsers()) require(u==cast,"shared projection");
        auto *mm=producer(value,"ftlpu.kernel.matmul");
        ops.push_back(mm);
        x=mm->getOperand(0);
        w=mm->getOperand(1);
        require(llvm::isa<mlir::BlockArgument>(x) && llvm::isa<mlir::BlockArgument>(w) &&
                tensor(x).getRank()==2 && tensor(x).getDimSize(0)==s &&
                tensor(x).getElementType().isBF16() && tensor(w).getElementType().isInteger(8) &&
                mm->hasAttr("rhs_block_scales"),"expected packed W8 projection");
        chain=ops;
        // Drop only the no-op terminal batch and V head views at the ABI.
        ops.erase(ops.begin(),ops.begin()+(rotary?1:2));
        std::reverse(ops.begin(),ops.end());
    }
};

// Template files have no bindings. Their argument roles are recorded in the
// manifest so a physical caller never substitutes an FFN boundary for K/V.
static void emit(const fs::path &file,mlir::MLIRContext *ctx,llvm::ArrayRef<Op *> body,
                 llvm::ArrayRef<Value> args,llvm::ArrayRef<Type> types,llvm::ArrayRef<Type> results) {
    auto loc=mlir::UnknownLoc::get(ctx);
    mlir::OwningOpRef<mlir::ModuleOp> mod(mlir::ModuleOp::create(loc));
    mlir::OpBuilder b(ctx);
    llvm::SmallVector<mlir::Type> in(types.begin(),types.end());
    auto fn=mlir::func::FuncOp::create(loc,"forward",b.getFunctionType(in,{results.back()}));
    mod->push_back(fn);
    b.setInsertionPointToStart(fn.addEntryBlock());
    mlir::IRMapping mapping;
    for(size_t i=0;i<args.size();++i) mapping.map(args[i],fn.getArgument(i));
    for(size_t i=0;i<body.size();++i) {
        for(auto v:body[i]->getOperands())require(mapping.contains(v),"unbound operand in fragment");
        auto *op=b.clone(*body[i],mapping);
        op->getResult(0).setType(results[i]);
        if(llvm::isa<fc::kernel::MatmulOp>(op))
            op->setAttr("m",b.getI64IntegerAttr(results[i].getDimSize(0)));
    }
    b.create<mlir::func::ReturnOp>(loc,mlir::ValueRange{mapping.lookup(body.back()->getResult(0))});
    require(mlir::succeeded(mlir::verify(*mod)),"invalid specialized Kernel");
    std::error_code ec;
    llvm::raw_fd_ostream os(file.string(),ec);
    if(ec) throw std::runtime_error(ec.message());
    mod->print(os);
    os.close();
    require(!os.has_error(),"cannot write Kernel");
}

// Serialize compact, typed element views alongside the Kernel templates.
// Physical routes are not inferred from a filename or from the host buffers.
static std::string kernelName(const fc::plan::ProjectedAttentionProgram::Task &t) {
    static const char *kind[]={"q","k","v","context","out"};
    if(t.kind==fc::plan::ProjectedAttentionProgram::Context)
        return "queries-"+std::to_string(t.rows)+".mlir";
    return std::to_string(t.rows)+"/"+kind[t.kind]+".mlir";
}
static void emitProgram(const fs::path &path,const fc::plan::ProjectedAttentionProgram &p) {
    using Program=fc::plan::ProjectedAttentionProgram;
    using A=llvm::json::Array;
    using J=llvm::json::Object;
    A tasks,slots;
    I views=0;
    for(auto bytes:p.storage.bytes)slots.push_back(bytes);
    for(const auto &t:p.tasks) {
        const char *kind[]={"q","k","v","context","out"};
        auto file=kernelName(t);
        A links;
        for(auto &r:t.links) {
            links.push_back(A{r.producer,r.operand,r.rows,r.columns,
                              r.from.offset,r.from.pitch,r.to.offset,r.to.pitch});
            ++views;
        }
        tasks.push_back(J{{"kind",kind[t.kind]},{"kernel",std::move(file)},
            {"row",t.row},{"live",t.rows},{"head",t.head},{"slot",t.lifetime.slot},
            {"last",t.lifetime.last},{"links",std::move(links)}});
    }
    J manifest{{"format","projected-rows-v1"},{"rows",p.rows},{"heads",p.heads},
        {"width",p.width},{"stripe",p.stripe},{"group",p.group},
        {"link_fields",A{"source_call","input","rows","columns",
            "source_offset","source_pitch","destination_offset","destination_pitch"}},
        {"offset_unit","bf16_elements"},{"views",views},{"peak_live_bytes",p.storage.peak},
        {"logical_storage_bytes",p.storage.allocated},{"slots",std::move(slots)},
        {"calls",std::move(tasks)}};
    if(p.wave>1) {
        manifest["query_groups_per_session"]=p.wave;
        A sessions;
        for(I i=0;i<I(p.tasks.size());) {
            const auto &start=p.tasks[i];
            I j=i+1;
            if(start.kind==Program::Context) {
                while(j<I(p.tasks.size()) && j-i<p.wave && p.tasks[j].kind==Program::Context &&
                      p.tasks[j].head==start.head)++j;
                if(j>i+1)sessions.push_back(J{{"first",i},{"count",j-i},{"head",start.head}});
            }
            i=j;
        }
        manifest["sessions"]=std::move(sessions);
    }
    std::error_code ec;
    llvm::raw_fd_ostream os(path.string(),ec);
    if(ec)throw std::runtime_error(ec.message());
    os<<llvm::formatv("{0}",llvm::json::Value(std::move(manifest)))<<"\n";
    os.close();
    require(!os.has_error(),"cannot write row program");
}

using QueryEmitter=std::function<void(I,const fs::path &)>;
struct QueryChoice {
    I main=0, wave=1, storageBytes=0;
    I expectedAllocation=0;
};
using QuerySelector=std::function<QueryChoice(fc::plan::RowTileProblem,I,I,const QueryEmitter &)>;
struct Partition {
    I calls,keys,width,uniqueBytes=0,referencedBytes=0;
    std::vector<bool> contexts;
    std::vector<row_files::MacWork> work;
};
static Partition partition(mlir::ModuleOp module,const fc::target::LPUTargetModel &target,const fs::path &root,
                      const row_files::Request &req,const QuerySelector &select={}) {
    require(mlir::succeeded(mlir::verify(module)) && llvm::hasSingleElement(module.getBody()->getOperations()),
            "expected one verified Kernel");
    require(module->getAttrs().empty(),"explicit module policies require separate lowering");
    auto f=llvm::dyn_cast<mlir::func::FuncOp>(module.getBody()->front());
    require(f && llvm::hasSingleElement(f.getBody()) && f.getNumResults()==1 &&
            llvm::hasSingleElement(f.getOps<fc::kernel::FlashAttentionOp>()),"expected one attention");
    for(auto attr:f->getAttrs()) require(!attr.getName().getValue().starts_with("ftlpu.") ||
            attr.getName().getValue()=="ftlpu.logical_inputs" ||
            attr.getName().getValue()=="ftlpu.artifact_directory","explicit policy needs separate lowering");
    auto op=*f.getOps<fc::kernel::FlashAttentionOp>().begin();
    const auto p=op->getAttrOfType<mlir::StringAttr>("operand_precision");
    auto q=op.getQuery(),k=op.getKey(),v=op.getValue();
    auto dims=tensor(q);
    require(p && p.getValue()=="bf16_qkp" && !op.getCausal() && !op.getQueryPosition() &&
            dims.getRank()==4 && dims.getDimSize(0)==1 && dims.getElementType().isBF16() &&
            tensor(k)==dims && tensor(v)==dims && op->getResult(0).getType()==dims &&
            op->getResult(0).hasOneUse(),"requires stateless noncausal BF16 self attention");
    I s=dims.getDimSize(1),h=dims.getDimSize(2),d=dims.getDimSize(3);
    const auto &mem=target.memory();
    const I word=mem.bytes_per_word;
    require(word>0 && word==target.throughput().mxm_rows && s>word && s<=(1LL<<31) &&
            h>1 && h<=65536 && d>0 && d<=word && word<=65536,"unsupported geometry");
    Projection Q(q,true,s,h,d),K(k,true,s,h,d),V(v,false,s,h,d);
    require(Q.x==K.x && K.x==V.x && Q.pos==K.pos,"different activation or position domains");
    auto out=f.front().getTerminator()->getOperand(0);
    auto *o=producer(out,"ftlpu.kernel.matmul");
    auto ctx=o->getOperand(0),wo=o->getOperand(1);
    auto *flat=producer(ctx,"ftlpu.kernel.reshape");
    const I hidden=tensor(Q.x).getDimSize(1);
    require(flat->getOperand(0)==op->getResult(0) && tensor(ctx).getShape()==llvm::ArrayRef<I>({s,h*d}) &&
            ctx.hasOneUse() && llvm::isa<mlir::BlockArgument>(wo) && tensor(wo).getElementType().isInteger(8) &&
            o->hasAttr("rhs_block_scales") && tensor(out).getElementType().isF32() &&
            tensor(out).getShape()==tensor(Q.x).getShape(),"unexpected output projection");
    std::set<Op *> covered{o,flat,op.getOperation()};
    for(const auto *a:{&Q,&K,&V}) covered.insert(a->chain.begin(),a->chain.end());
    for(auto &step:f.front().without_terminator())
        require(covered.count(&step),"extra operations outside the closed region");
    const auto id=[](Value v){return I(llvm::cast<mlir::BlockArgument>(v).getArgNumber());};
    const auto &ddr=target.external_memory();
    const auto &hw=target.throughput();
    auto ceil=fc::plan::RowTileProblem::ceilDiv;
    // Keep the original single-word projection interfaces. Independently
    // rank query groups below, amortizing K/V residency across Q panels.
    fc::plan::RowTileProblem shape{s,word,word,hw.mxm_accumulator_blocks*word,1,word,
        mem.hemispheres*hw.mxms_per_hemisphere,ceil(hidden,word)*ceil(h*d,word),
        hidden*h*d,2*hidden,2*h*d,ddr.lpu_clock_mhz,ddr.ddr_peak_bandwidth_mbytes_per_second,
        ddr.ddr_scheduling_efficiency_percent,ddr.ddr_read_latency_cycles};
    auto choice=fc::plan::rankRowTiles(shape).front();
    require(choice.calls<=65536,"too many fragments");
    require(!fs::exists(root) && fs::create_directories(root),"need a new output directory");
    auto *ir=module.getContext();
    llvm::json::Array rows;
    for(I i=0;i<choice.calls;++i) {
        I offset=i*choice.main, n=std::min(choice.main,s-offset);
        rows.push_back(llvm::json::Object{{"row",offset},{"live",n},{"keys",s}});
    }
    auto resized=[](Value a,I n) {
        auto t=tensor(a);
        llvm::SmallVector<I> dim(t.getShape());
        dim[0]=n;
        return Type::get(dim,t.getElementType());
    };
    for(I n:std::set<I>{choice.main,choice.liveTail}) {
        const auto path=root/std::to_string(n);
        fs::create_directory(path);
        auto projection=[&](const char *name,const Projection &a) {
            std::vector<Value> args{a.x,a.w};
            std::vector<Type> types{resized(a.x,n),tensor(a.w)},results;
            if(a.gain) {
                args.insert(args.end(),{a.gain,a.pos});
                types.insert(types.end(),{tensor(a.gain),resized(a.pos,n)});
            }
            for(auto *step:a.ops) {
                auto val=step->getResult(0);
                I leading=tensor(val).getDimSize(0);
                require(leading==s || leading==s*h,"unexpected projection view");
                results.push_back(resized(val,n*(leading/s)));
            }
            emit(path/name,ir,a.ops,args,types,results);
        };
        projection("q.mlir",Q); projection("k.mlir",K); projection("v.mlir",V);
        auto head=[&](I count){return Type::get({1,count,1,d},dims.getElementType());};
        emit(path/"attention.mlir",ir,{op.getOperation()},{q,k,v},{head(n),head(s),head(s)},{head(n)});
        emit(path/"out.mlir",ir,{o},{ctx,wo},{resized(ctx,n),tensor(wo)},{resized(out,n)});
    }
    // These optional head templates consume the exact S rows of K/V.
    // Each inner QK has its own ACC lifetime. Reuse the common row cost,
    // charging a cold K/V read once per group, not once per Q word.
    I words=1;
    if(fc::plan::supportsPanelQueryWords() && op.getScale().convertToFloat()!=1.f)
        words=fc::plan::panelQueryWords(target,s,d,true);
    const I bound=std::min<I>(words,65536/word)*word;
    auto group=shape;
    group.maxRows=group.accRows=bound;
    group.matrixTiles=2*ceil(s,word)*ceil(d,word);
    group.weightBytes=4*s*d;
    group.ingressBytesPerRow=group.outputBytesPerRow=2*d;
    auto emitQuery=[&](I n,const fs::path &file) {
        require(n>0 && n<=s && n<=bound,"query extent exceeds target capacity");
        auto head=[&](I count){return Type::get({1,count,1,d},dims.getElementType());};
        emit(file,ir,{op.getOperation()},{q,k,v},{head(n),head(s),head(s)},{head(n)});
    };
    auto choices=fc::plan::rankRowTiles(group);
    auto picked=choices.front();
    QueryChoice chosen;
    if(select) {
        chosen=select(group,h,d,emitQuery);
        I main=chosen.main;
        auto it=std::find_if(choices.begin(),choices.end(),
                             [&](auto &candidate){return candidate.main==main;});
        require(it!=choices.end(),"selected query group is not legal");
        picked=*it;
    }
    llvm::json::Array groups;
    std::set<I> emitted;
    for(I i=0;i<picked.calls;++i) {
        I begin=i*picked.main,n=std::min(picked.main,s-begin);
        auto name="queries-"+std::to_string(n)+".mlir";
        groups.push_back(llvm::json::Object{{"row",begin},{"live",n},{"keys",s},{"kernel",name}});
        if(emitted.insert(n).second)emitQuery(n,root/name);
    }
    using Graph=fc::plan::ProjectedAttentionProgram;
    auto program=Graph::make(s,h,d,choice.main,picked.main,chosen.wave);
    require(!chosen.expectedAllocation || program.storage.allocated==chosen.expectedAllocation,
            "recorded row storage does not match physical grouping");
    require(!chosen.storageBytes || (chosen.storageBytes>0 && program.storage.allocated<=chosen.storageBytes),
            "logical row storage budget exceeded");
    emitProgram(root/"program.json",program);
    llvm::json::Object plan{{"program","program.json"},{"format","kernel-tiles-v1"},{"device_program",false},{"rows",s},
        {"query_groups",std::move(groups)},{"query_group_limit",bound},
        {"heads",h},{"width",d},{"hidden",hidden},{"kv_panels",ceil(s,word)},{"word",word},
        {"q",llvm::json::Array{id(Q.x),id(Q.w),id(Q.gain),id(Q.pos)}},
        {"k",llvm::json::Array{id(K.x),id(K.w),id(K.gain),id(K.pos)}},
        {"v",llvm::json::Array{id(V.x),id(V.w)}},{"out_weight",id(wo)},
        {"views","BSHD, global K/V per head, concatenate heads before output projection"},
        {"stripes",std::move(rows)}};
    std::error_code ec;
    llvm::raw_fd_ostream os((root/"tiles.json").string(),ec);
    if(ec)throw std::runtime_error(ec.message());
    os<<llvm::formatv("{0:2}",llvm::json::Value(std::move(plan)))<<"\n";
    os.close();
    require(!os.has_error(),"cannot write manifest");
    using Program=fc::plan::ProjectedAttentionProgram;
    // One traversal defines all ABI edges for individual calls and
    // for validating a completed directory. The two modes differ only
    // in whether a logical input is emitted or matched to its receipt.
    auto bindTask=[&](I index,auto &io) {
        const auto &task=program.tasks[index];
        const auto project=[&](const Projection &a){
            io.stripe(id(a.x),s,task.row,task.rows);
            io.whole(id(a.w));
            if(a.gain) {
                io.whole(id(a.gain));
                io.stripe(id(a.pos),s,task.row,task.rows);
            }
        };
        if(task.kind==Program::Query)project(Q);
        else if(task.kind==Program::Key)project(K);
        else if(task.kind==Program::Value)project(V);
        else {
            const bool context=task.kind==Program::Context;
            for(I arg=0;arg<(context?3:1);++arg) {
                const auto elems=(arg?s:task.rows)*d*(context?1:h);
                std::vector<char> target(static_cast<size_t>(row_files::Image::checkedBytes(elems,2)));
                for(const auto &link:task.links)if(link.operand==arg) {
                    const auto size=program.tasks.at(link.producer).lifetime.bytes;
                    const auto &data=io.load(link.producer,size);
                    row_files::Image::copy(link,index,2,data,target);
                }
                io.append(target);
            }
            if(!context)io.whole(id(wo));
        }
        io.finish(index,kernelName(task),task.kind==Program::Output?
                  row_files::Image::checkedBytes(task.rows,4*hidden):task.lifetime.bytes);
        return task.kind==Program::Context;
    };
    if(req.collect()) {
        require(req.expectedProgram==row_files::hashFile(root/"program.json"),
                "row program layout mismatch");
        row_files::Arguments inputs(f,req,root);
        require(inputs.identity==req.expectedIdentity,"row program inputs changed");
        row_files::RowSelection selection(I(program.tasks.size()),program.rows,req.outputStarts,
            [&](I i) {
                const auto &task=program.tasks.at(i);
                return std::make_pair(task.row,task.kind==Program::Output?task.rows:I(0));
            },
            [&](I i,auto visit) {
                for(const auto &link:program.tasks.at(i).links)visit(link.producer);
            });
        row_files::publishSelection(selection,root,inputs.identity);
        if(!req.assemble)return {I(program.tasks.size()),program.rows,program.width};
        row_files::Assembly assembly(inputs,program,row_files::Image::checkedBytes(hidden,4),selection);
        for(I index=0;index<I(program.tasks.size());++index) {
            assembly.begin(index);
            if(selection.uses(index))bindTask(index,assembly);
        }
        assembly.publish();
    } else if(req.call>=0) {
        Partition result{I(program.tasks.size()),program.rows,program.width};
        require(req.count>0 && req.count<=result.calls && req.call<=result.calls-req.count,
                "call outside row program");
        // Every input predates this interval. All such inputs are live at
        // its first call, so the existing storage bound also covers them.
        for(I id=req.call;id<req.call+req.count;++id)
            for(const auto &link:program.tasks[id].links)
                require(link.producer<req.call,"dependent calls require separate row batches");
        row_files::Arguments io(f,req,root);
        if(req.count>1) {
            require(req.expectedIdentity==io.identity,"batch input identity mismatch");
            io.limit=program.storage.peak;
        }
        for(I id=req.call;id<req.call+req.count;++id) {
            if(req.count>1) {
                const auto child=fs::absolute(root)/std::to_string(id);
                const auto kernel=kernelName(program.tasks[id]);
                // A call index can equal a tile height. Both subtrees
                // belong to this freshly created output. A directory that
                // already holds the stripe templates is not a file clash.
                const auto parent=(child/kernel).parent_path();
                fs::create_directories(parent);
                require(fs::is_directory(fs::symlink_status(parent)) &&
                        fs::copy_file(root/kernel,child/kernel),"cannot stage batch Kernel");
                io.begin(child);
            }
            result.contexts.push_back(bindTask(id,io));
            const auto &task=program.tasks[id];
            const bool context=task.kind==Program::Context;
            const bool terminal=task.kind==Program::Output;
            result.work.push_back({task.rows,context?s:terminal?h*d:hidden,
                                   context?d:terminal?hidden:h*d,context?2:1,terminal});
        }
        result.uniqueBytes=io.uniqueBytes;
        result.referencedBytes=io.totalBytes;
        return result;
    }
    return {I(program.tasks.size()),program.rows,program.width};
}
} // namespace attention_tiles
