// Resident causal attention. All addresses below are in words.
// The two hemispheres alternate on vector operations. West owns NMX2.
namespace {
using P = ProjectionPlacement;
using H = Hemisphere;
using Op = rtl::VxmOperation;
constexpr H W = H::West, E = H::East;
constexpr U S = sxm_config::superlanes, K = sxm_config::lanes;
constexpr U guard = 2 * hw::kSystemStreamRegisterColumns + S + 2;
P offset(P p, U rows) { p.row += rows; return p; }

struct AttentionFrame {
    BinaryProgram block;
    VxmProgram vx;
    MxmProgram mx;
    IcuProgram sx;
    U cursor = guard;
    OperatorContext context;
    const char *name;
    U head;
    std::map<U,U> end;
    AttentionFrame(BinaryProgram &parent, OperatorMap *map, const char *op, U h=0)
        : context{map,"block",parent.native_blocks.size()},name(op),head(h) {}

    void mem(H side, P p, MemInstruction op, U at, U count=1, U interval=1,
             int stride=1, U groups=1, int pitch=0) {
        const auto queue=InstructionControlUnit::mem_queue(side,p.slice,p.bank);
        if (at<end[queue])
            throw std::invalid_argument(std::string(name)+" overlaps MEM queue "+std::to_string(queue)+
                " slice="+std::to_string(p.slice)+" cycle="+std::to_string(at)+" next="+std::to_string(end[queue]));
        end[queue]=at+(count*groups-1)*interval+1;
        vxm512::emit(block,QueueKind::Mem,queue,vxm512::mem_cmd(op),
            {at,count,interval,stride,groups,count*interval,pitch,IcuInductionTarget::MemAddress});
    }

    // The first pass transposes each K-lane square. The second transposes
    // the superlane grid. Physical row j*S+h represents logical row h*K+j.
    void transpose(P src, P dst, bool broadcast=false, U valid=tile) {
        const auto layout=make_configured_stream_layout();
        const auto east=StreamDirection::East, west=StreamDirection::West;
        const auto load=[&](P p) {
            return U(software::stream_timing::issue_distance(
                layout.mem_ports.output_column(p.slice,east),layout.sxm_ports.input_column(east)));
        };
        const auto store=[&](P p) {
            return U(software::stream_timing::issue_distance(layout.sxm_ports.output_column(west),
                layout.mem_ports.input_column(p.slice,west)));
        };
        if (dst.row%S || sxm_config::transpose_issue_interval!=K || sxm_config::rotate_issue_interval!=1)
            throw std::invalid_argument("unsupported attention SXM geometry");
        for (U i=0;i<S;++i)
            sx.emit_sxm_transpose(cursor+i*K,W,SxmInstruction::LocalTranspose(
                {StreamId::East(0).packed()},{StreamId::West(2).packed()}));
        for (U b=0;b<2;++b,++src.slice,++dst.slice) {
            mem(W,src,MemInstruction::Read(src.row,StreamId::East(b)),cursor-load(src),valid,1,!broadcast);
            // Future cache slots may contain NaNs. Fill the mandatory SXM
            // tile with a live value whose probability is already zero.
            if (valid<tile)
                mem(W,src,MemInstruction::Read(src.row+valid-1,StreamId::East(b)),
                    cursor-load(src)+valid,tile-valid,1,0);
            mem(W,dst,MemInstruction::Write(dst.row,StreamId::West(2+b)),
                cursor+sxm_config::transpose_latency+store(dst),K,1,S,S,1);
        }
        dst.slice-=2;
        cursor+=tile+guard+sxm_config::transpose_latency;
        for (U j=0;j<K;++j) {
            for (U h=0;h<S;++h)
                sx.emit_sxm_permute(cursor+h,W,SxmInstruction::VectorRotate(
                    {StreamId::East(20).packed()},{StreamId::West(6).packed()},(S-h)%S));
            for (U b=0;b<2;++b) {
                P d{dst.slice+b,dst.bank,dst.row+j*S};
                U t=cursor-load(d);
                mem(W,d,MemInstruction::DiagonalRead(d.row,StreamId::East(20+b)),t);
                mem(W,d,MemInstruction::DiagonalRead(d.row+S-1,StreamId::East(20+b)),t+1,S-1,1,-1);
                mem(W,d,MemInstruction::DiagonalWrite(d.row,StreamId::West(6+b)),
                    cursor+sxm_config::rotate_latency+store(d),S);
            }
            // All chains reuse the same pair of banks. Drain the diagonal
            // writes before the next diagonal read enters their ICU queues.
            cursor+=S+sxm_config::rotate_latency+load(dst)+store(dst);
        }
        cursor+=guard;
    }

    struct Read { P p; U bytes=2; int stride=1; bool transposed=false; };
    void run(H side, Read lhs, P dst, U n, std::initializer_list<VectorStage> stages,
             Read rhs={P{},0,1,false}, bool reduce=false, bool narrow=false) {
        using Source=VectorOperandKind;
        using F=rtl::Format;
        const U length=U(stages.size());
        VxmCommand cmd;
        auto &r=cmd.resident;
        r.count=n;
        r.accumulate=reduce;
        r.output_each=!reduce;
        auto &cfg=r.config;
        auto &g=cfg.global;
        g.chain=std::countr_zero(length)-1;
        g.compute=narrow?F::Bf16:F::Fp32;
        g.lhs=lhs.bytes==4?F::Fp32:F::Bf16;
        g.rhs=rhs.bytes==4?F::Fp32:F::Bf16;
        g.lhs_bits=lhs.bytes==4;
        g.rhs_bits=rhs.bytes==4;
        U mult=0,special=0,q=0;
        for (auto [op,arg]:stages) {
            mult+=op==Op::Multiply;
            special+=op>=Op::Special0;
            U rc=0;
            if (arg.kind==Source::Immediate) {
                rc=q?2:1;
                cmd.immediate[q]=std::bit_cast<U>(arg.immediate);
            } else if (arg.kind==Source::Auxiliary) rc=1;
            else if (arg.kind==Source::Accumulator) rc=3;
            cfg.active[q]=true;
            cfg.words[q]=U(op)|(rc<<(q%2?3:5));
            ++q;
        }
        validate_vxm_command(cmd);
        constexpr U input=SwiGLUFrame::input;
        const auto timing=resident_vector_timing(input,hw::kTileRows,n,length,
            g.lhs_bits||g.rhs_bits,mult,special,(stages.end()-1)->operation>=Op::Special0,1);
        const U ii=U(timing.ii), at=cursor+input;
        vx.runs.push_back({cursor+input-4,cmd,false});
        if (context.map)
            context.map->runs.push_back({"block",context.block,name,head,"VXM","Command",
                vx.runs.size()-1,vx.runs.back().start,1,1,false,{}});
        const auto layout=make_configured_stream_layout();
        const auto other=side==W?E:W;
        auto read=[&](H h, Read x, U arg) {
            for (U b=0;b<x.bytes;++b) {
                P p=x.p;
                p.slice+=b;
                const auto delay=software::stream_timing::issue_distance(
                    layout.mem_ports.output_column(p.slice,StreamDirection::West),layout.vxm_input.column);
                const auto id=StreamId::West((h==W?16:0)+arg*2+b%2);
                mem(h,p,MemInstruction::Read(p.row,id),at+(h==W)+b/2-U(delay),
                    x.transposed?K:n,ii,x.transposed?int(S):x.stride,x.transposed?S:1,1);
            }
        };
        for (U i=0;i<2;++i) {
            auto x=i?rhs:lhs;
            read(side,x,i);
            read(other,{other==W?P{12+4*i,1,depth-1}:P{4*i,0,0},x.bytes,0},i);
        }
        for (U b=0;b<(narrow?2u:4u);++b,++dst.slice) {
            const auto delay=software::stream_timing::issue_distance(layout.vxm_output.column,
                layout.mem_ports.input_column(dst.slice,StreamDirection::East));
            const auto id=StreamId::East((side==W?8:0)+length-2+b%2);
            mem(other,dst,MemInstruction::Write(dst.row,id),at+(side==W)+U(timing.latency)+
                U(delay)+b/2+(reduce?(n-1)*ii:0),reduce?1:n,ii);
        }
        cursor+=U(timing.frame)+guard;
    }

    void copy(H side, Read a, P dst, U rows, bool narrow=true) {
        run(side,a,dst,rows,{{Op::Bypass},{Op::Bypass}},{{},0},false,narrow);
    }
    void binary(H side, Op op, Read a, Read b, P dst, U rows=tile) {
        run(side,a,dst,rows,{{op,VectorOperand::StreamFloat32()},{Op::Bypass}},b);
    }
    void finish(BinaryProgram &parent) {
        for (auto &queue:sx.encode_queues())
            if (!queue.commands.empty()) block.queues.push_back(std::move(queue));
        finish_block(parent,block,cursor,mx,vx);
    }
    // QK writes [key, query]. In PV both operands are transposed tiles.
    // Consume the physical SXM permutation directly in the two MEM sweeps.
    void product(const ProjectionTask &task,P x,P w,P y,U panels,bool pv,U prefix,U kvStride) {
        const U stride=U(task.spec.m);
        const bool decode=stride==1;
        const U rows=pv && decode?1:tile;
        const auto ports=task.spec.streams;
        mx.unit=task.unit;
        ports.bind(mx);
        matmul::ResidentTimeline timeline{cursor};
        timeline.activation_stream=static_cast<uint8_t>(ports.activation);
        const U terms=pv?prefix/tile:panels;
        for (U col=0;col<(pv?panels:1u);++col)
        for (U k=0;k<terms;++k) {
            auto reduction=matmul::Reduction{true,true}.part(k,terms);
            auto launch=timeline.next(rows,rtl::WeightFormat::Bf16Direct,reduction,true);
            const auto from=mx.runs.size();
            auto t=matmul::append(mx,launch);
            record_runs(context,pv?"PV":"QK",head,mx,from);
            for (U b=0;b<2;++b) {
                P weight{w.slice+b,w.bank,w.row+(pv?col*prefix+k*tile:k*stride)+(pv||!decode?tile-1:0)};
                P activation{x.slice+b,x.bank,x.row+k*(pv?tile:kvStride)};
                P output{y.slice+b,y.bank,y.row+col*stride};
                const U id=b?rtl::Config::raw_weight_hi:rtl::Config::raw_weight_lo;
                mem(W,weight,MemInstruction::Read(weight.row,StreamId::East(id)).with_delay3(),
                    t.load-matmul::distance+weight.slice/hw::kMemSlicesPerGroup,
                    pv?K:tile,1,pv?-int(S):decode?0:-1,pv?S:1,-1);
                mem(W,activation,MemInstruction::Read(activation.row,StreamId::East(ports.activation+b)).with_delay3(),
                    t.compute-matmul::distance+activation.slice/hw::kMemSlicesPerGroup,
                    pv&&!decode?K:rows,1,pv?S:1,pv&&!decode?S:1,1);
                if (reduction.last)
                    mem(W,output,MemInstruction::Write(output.row,StreamId::West(ports.result+b)),
                        t.backend+matmul::result_latency+matmul::distance-output.slice/hw::kMemSlicesPerGroup,rows);
            }
            cursor=t.backend+tile+matmul::result_latency+matmul::distance+guard;
        }
    }
};

using A=VectorOperand;
// Activation and FP32 scratch planes occupy slices 0..19. West bank
// zero keeps the main edges. Q/K become dead after RoPE, so context
// and O reuse those pairs. The input stays live to the first residual,
// then becomes the Down destination. Constant planes use bank one.
constexpr P e0{8,0,0},e1{12,0,0};
constexpr P temp{0,1,0},aux{4,1,0},mask{8,1,0};
constexpr P input{0,0,0},normalized{2,0,0},qkv[]={{4,0,0},{6,0,0},{8,0,0}};
constexpr P query{10,0,0},key{12,0,0},context{4,0,0},output{6,0,0},residual{18,0,0};
constexpr P table{10,1,0};
// The seven projections reserve weight/scale slices 20..47. Cache
// addresses must outlive all FFN scratch and every weight page.
constexpr P cacheK{48,0,0},cacheV{50,0,0};

struct AttentionEmitter {
    const AttentionProgram &p;
    OperatorMap *map;
    BinaryProgram program;
    const U sequence=U(p.projections.front().task.spec.m);
    const U kvStride=p.capacity?p.capacity:sequence;
    const U positions=p.past+sequence;
    U next_gamma=tile;
    U internal=0;

    void constant(BinaryBinding b, BindingInitializer init) {
        b.initializer=init;
        b.access=BindingAccess::Internal;
        b.index=internal++;
        program.bindings.push_back(std::move(b));
    }
    P vector(U index,U width,H side) {
        P v{8,1,next_gamma};
        check_placement(v,2,width/tile);
        auto b=matrix(v,1,width,width/tile,2,"vector",BindingLayout::Fp16PairPlanar);
        b.index=index;
        b.hemisphere_mask=1u<<U(side);
        b.name="arg"+std::to_string(index);
        program.bindings.push_back(std::move(b));
        next_gamma+=width/tile;
        return v;
    }
    void init() {
        if (p.capacity) {
            const U width=p.kv_heads*p.dim;
            for (U i=0;i<2;++i) {
                const auto address=i?cacheV:cacheK;
                check_placement(address,2,p.capacity*(width/tile));
                auto state=matrix(address,p.capacity,width,p.capacity*(width/tile),2,
                    i?"state.kv.value":"state.kv.key",BindingLayout::Fp16PairPlanar);
                state.name=i?"attention.value_cache":"attention.key_cache";
                state.access=BindingAccess::Internal;
                state.index=65536+i;
                program.bindings.push_back(std::move(state));
            }
        }
        check_placement(table,4,positions*(p.dim/(2*tile)));
        auto rope=matrix(table,positions,p.dim,positions*(p.dim/(2*tile)),4,"rope",BindingLayout::Fp16RopeTable);
        rope.shape={positions,p.dim/2,2};
        rope.element_type=BindingElementType::BF16;
        rope.byte_size=2*positions*p.dim;
        rope.rope_theta=p.theta;
        rope.rope_head_dim=p.dim;
        rope.rope_attention_factor=p.factor;
        constant(std::move(rope),BindingInitializer::RopeTable);
        auto causal=matrix(offset(mask,1),tile-1,tile,tile-1,4,"mask",BindingLayout::Fp32CausalMaskTile);
        causal.hemisphere_mask=1;
        constant(std::move(causal),BindingInitializer::CausalMask);
        bind_zero(program,internal++,mask,E,"unmasked");
        bind_zero(program,internal++,{12,1,depth-1},W,"mirror_l");
        bind_zero(program,internal++,{16,1,depth-1},W,"mirror_r");
        if (p.projections.size()==4) {
            bind_zero(program,internal++,{0,0,0},E,"zero_l");
            bind_zero(program,internal++,{4,0,0},E,"zero_r");
        }
    }
    // Linear inputs and results are internal graph edges. Only weights are
    // imported, with the original function indices on every page use.
    void linear(U index,P src,P dst) {
        auto task=[&](U i,P x,P y) {
            auto t=p.projections.at(i).task;
            auto &s=t.spec;
            s.activation=x;
            s.result=y;
            // Independent page destinations. Four scale bytes per weight
            // occupy the opposite bank, separate from all activation edges.
            s.weight.slice=20+i;
            s.scale={20+4*i,1-s.weight.bank,0};
            return t;
        };
        OperatorMap local;
        auto *m=map?&local:nullptr;
        BinaryProgram child;
        if (index==4) {
            SwiGLUPorts ports{{4,0,0},{8,0,0},{12,0,0},e0,{14,0,0},{0,0,0}};
            child=emit_ffn({task(4,src,ports.gate_result),task(5,src,ports.up_result),
                task(6,ports.hidden,dst),ports,p.scratch_rows,p.panel_batch,p.overlap},m);
        } else child=emit_projection(task(index,src,dst),{m});
        auto remap=[&](U id){return p.projections.at(index+id-1).weight;};
        for (auto &b:child.bindings) {
            if (b.access==BindingAccess::Input && b.index) b.index=remap(b.index);
            else if (b.access==BindingAccess::Internal && b.initializer!=BindingInitializer::None)
                b.index=internal++;
            else continue;
            b.name="linear"+std::to_string(index)+"_"+b.name;
            program.bindings.push_back(std::move(b));
        }
        if (map) {
            constexpr const char *roles[]={"Query","Key","Value","Output"};
            const auto rebase=[&](auto &items,auto &dest) {
                for (auto &item:items) {
                    if (index<4) item.op=roles[index];
                    item.block+=program.native_blocks.size();
                    dest.push_back(std::move(item));
                }
            };
            rebase(local.runs,map->runs);
            rebase(local.bindings,map->bindings);
        }
        auto append=[&](BinaryProgram &block) {
            for (auto &use:block.weight_page_uses) use.binding_index=remap(use.binding_index);
            program.max_cycle+=block.max_cycle;
            program.native_blocks.push_back(std::move(block));
        };
        child.bindings.clear();
        if (child.native_blocks.empty()) append(child);
        else for (auto &block:child.native_blocks) append(block);
    }

    void norm(P src,P dst,U width,U groups,AttentionProgram::Norm spec) {
        auto gamma=vector(spec.gamma,width,E);
        const auto word=[&](U group,U column) { return ((group*width+column)/tile)*sequence; };
        for (U group=0;group<groups;++group) {
            AttentionFrame f(program,map,"RMSNorm",group);
            // Reduce over features with a lane per token. Expand the inverse
            // RMS back to one SRAM word per token, repeated across features.
            for (U i=0;i<width;i+=tile) {
                f.transpose(offset(src,word(group,i)),temp,sequence==1);
                f.run(W,{temp},offset(e0,i/tile),tile,
                    {{Op::Bypass},{Op::Multiply,A::Original()},{Op::Bypass},{Op::Add,A::Acc()}},
                    {{},0},true);
            }
            f.run(E,{e0,4},temp,width/tile,{{Op::Bypass},{Op::Add,A::Acc()}},{{},0},true);
            f.run(W,{temp,4},e0,1,{{Op::Multiply,A::Imm(1.f/width)},{Op::Add,A::Imm(spec.epsilon)},
                                    {Op::Bypass},{Op::Special1}});
            f.copy(E,{e0,4},aux,1,false);
            f.transpose(aux,temp,true);
            f.transpose({aux.slice+2,1,0},{temp.slice+2,1,0},true);
            for (U i=0;i<width;i+=tile) {
                f.binary(W,Op::Multiply,{offset(src,word(group,i))},{temp,4,1,sequence==tile},e0,sequence);
                f.binary(E,Op::Multiply,{e0,4},{offset(gamma,i/tile),2,0},aux,sequence);
                f.copy(W,{aux,4},e0,sequence);
                f.copy(E,{e0},offset(dst,word(group,i)),sequence);
            }
            f.finish(program);
        }
    }

    void bias(U i,U width) {
        auto b=vector(p.bias[i],width,W);
        AttentionFrame f(program,map,"BiasAdd",i);
        for (U j=0;j<width;j+=tile) {
            auto x=offset(qkv[i],j/tile*sequence);
            f.binary(W,Op::Add,{x},{offset(b,j/tile),2,0},e0,sequence);
            f.copy(E,{e0,4},x,sequence);
        }
        f.finish(program);
    }
    void rope(P src,P dst,U heads,U group) {
        for (U first=0;first<heads;first+=group) {
            AttentionFrame f(program,map,"RoPE",first);
            const U span=sequence*(p.dim/tile);
            for (U stripe=0;stripe<group*span;stripe+=sequence) {
                const U h=first+stripe/span, i=stripe%span;
                f.head=h;
                U j=(i%(span/2))/sequence*positions+p.past;
                f.binary(W,Op::Multiply,{offset(src,h*span+i)},{offset(table,j)},e0,sequence);
                f.binary(W,Op::Multiply,{offset(src,h*span+(i+span/2)%span)},{{12,1,j}},e1,sequence);
                f.binary(E,i<span/2?Op::Subtract:Op::Add,{e0,4},{e1,4},temp,sequence);
                f.copy(W,{temp,4},e0,sequence);
                U row=h*span+i;
                if (p.capacity && dst.slice==cacheK.slice) row=row/sequence*kvStride+p.past;
                f.copy(E,{e0},offset(dst,row),sequence);
            }
            f.finish(program);
        }
    }
    void attention(U h,U first) {
        const U kv=h/(p.heads/p.kv_heads);
        AttentionFrame f(program,map,"Attention",h);
        const auto &task=p.projections.front().task;
        const U live=p.past?positions:first+tile, panels=p.dim/tile;
        const U prefix=(live+tile-1)/tile*tile;
        const U qBase=h*panels*sequence+first, kvBase=kv*panels*kvStride;
        // Suppress future tiles by construction. Earlier keys are visible
        // to the entire query tile. Normalize across the whole live prefix.
        for (U j=0;j<prefix;j+=tile)
            f.product(task,offset(p.capacity?cacheK:key,kvBase+j),offset(query,qBase),offset(temp,j),
                      panels,false,prefix,kvStride);
        f.run(W,{temp},e0,live,{{Op::Multiply,A::Imm(p.score_scale)},{Op::Bypass}});
        if (p.past) f.copy(E,{e0,4},temp,live,false);
        else {
            if (first) f.copy(E,{e0,4},temp,first,false);
            f.binary(E,Op::Add,{offset(e0,first),4},{mask,4},offset(temp,first));
        }
        f.run(W,{temp,4},e0,live,{{Op::Bypass},{Op::Max,A::Acc()}},{{},0},true);
        f.copy(E,{e0,4},aux,1,false);
        f.run(W,{temp,4},e0,live,{{Op::Subtract,A::StreamFloat32()},{Op::Special0}},{aux,4,0});
        f.run(E,{e0,4},temp,live,{{Op::Bypass},{Op::Add,A::Acc()}},{{},0},true);
        f.run(W,{temp,4},e1,1,{{Op::Bypass},{Op::Bypass},{Op::Bypass},{Op::Special0}});
        f.binary(E,Op::Multiply,{e0,4},{e1,4,0},temp,live);
        f.copy(W,{temp,4},e0,live);
        f.copy(E,{e0},temp,live);
        // Only valid keys participate in max and sum. Complete the SXM
        // tile with zero probabilities without overwriting future KV rows.
        if (live<prefix) f.copy(E,{mask,2,0},offset(temp,live),prefix-live);
        for (U j=0;j<prefix;j+=tile)
            f.transpose(offset(temp,j),offset(aux,j));
        for (U i=0;i<panels;++i)
            for (U j=0;j<prefix;j+=tile)
                f.transpose(offset(p.capacity?cacheV:qkv[2],kvBase+i*kvStride+j),offset(temp,i*prefix+j),
                            false,std::min<U>(tile,live-j));
        f.product(task,aux,temp,offset(context,qBase),panels,true,prefix,kvStride);
        f.finish(program);
    }
    void add(P x,P y,P dst,U width) {
        width=width/tile*sequence;
        AttentionFrame f(program,map,"Residual");
        for (U i=0;i<width;i+=matmul::vector_repeat) {
            U count=std::min(width-i,U(matmul::vector_repeat));
            f.binary(W,Op::Add,{offset(x,i)},{offset(y,i)},e0,count);
            f.copy(E,{e0,4},offset(dst,i),count);
        }
        f.finish(program);
    }
    BinaryProgram build() {
        const auto &first=p.projections.front().task.spec;
        const U width=U(first.k);
        if (tile!=32 || width>depth || p.heads*p.dim>depth || p.dim%tile ||
            first.weight.bank>1 || hw::kMemSliceColumns<(p.capacity?52:48) || hw::kMemBanksPerSlice<2)
            throw std::invalid_argument("unsupported resident attention geometry");
        auto x=first;
        x.activation=input;
        bind_input(program,x);
        program.bindings.back().index=p.input;
        init();
        if (p.pre.gamma>=0) norm(input,normalized,width,1,p.pre);
        for (U i=0;i<3;++i) {
            linear(i,p.pre.gamma>=0?normalized:input,qkv[i]);
            if (p.bias[i]>=0) bias(i,U(p.projections[i].task.spec.n));
        }
        if (p.query.gamma>=0) {
            norm(qkv[0],qkv[0],p.dim,p.heads,p.query);
            norm(qkv[1],qkv[1],p.dim,p.kv_heads,p.key);
        }
        rope(qkv[0],query,p.heads,p.query_group);
        rope(qkv[1],p.capacity?cacheK:key,p.kv_heads,p.key_group);
        if (p.capacity) {
            AttentionFrame f(program,map,"AppendV");
            for (U i=0;i<p.kv_heads*p.dim/tile;++i) {
                f.copy(W,{offset(qkv[2],i*sequence)},e0,sequence);
                f.copy(E,{e0},offset(cacheV,i*kvStride+p.past),sequence);
            }
            f.finish(program);
        }
        for (U h=0;h<p.heads;++h)
            for (U first=0;first<sequence;first+=tile) attention(h,first);
        linear(3,context,output);
        auto result=p.projections.back().task.spec;
        result.result=output;
        if (p.post.gamma>=0) {
            add(input,output,residual,width);
            norm(residual,normalized,width,1,p.post);
            linear(4,normalized,input);
            add(input,residual,normalized,width);
            result.result=normalized;
        }
        bind_result(program,result);
        return std::move(program);
    }
};
} // namespace

BinaryProgram emit_attention(const AttentionProgram &spec, OperatorMap *map) {
    return AttentionEmitter{spec,map}.build();
}
