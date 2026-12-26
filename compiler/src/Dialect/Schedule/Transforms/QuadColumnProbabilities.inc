// Two independent pairs can consume four numerators and four inverses
// at once. This uses all 16 input pairs. A score or a row reduction
// cannot be added here: its FP32 feedback needs a dedicated return.
auto packQuadProbabilities=[&]() {
  using Addr=std::tuple<I,I,I,I>;
  struct Change { Op op; I stream,at; };
  auto candidate=[&](I index) {
    Job *g=jobs.data()+index;
    const I firstId=g[0].id;
    // Only accept the complete pair implementation produced above.
    // Do not cross an outstanding MXM, an unpaired inverse or a split FIFO.
    for(I pair=0;pair<2;++pair) {
      const I id=firstId+14*pair;
      auto p=g+6*pair;
      if(p[0].ids!=V{id,id+1,id+7,id+8} || p[1].ids!=V{id+2,id+3,id+9,id+10} ||
         p[2].ids!=V{id+4,id+11} || p[3].ids!=V{id+5,id+12} ||
         p[4].ids!=V{id+6} || p[5].ids!=V{id+13})return false;
      for(I j=0;j<6;++j)if(p[j].unit!=(j<4?5:4))return false;
      for(I side=0;side<2;++side) {
        const I base=id+side*7;
        const auto &fifo=planner.nodes[base+6];
        if(fifo.fifoCaptureSide!=side || !fifo.mirroredJoin ||
           !linked(base+4,base+5) || !linked(base+5,base+6) ||
           !columnPairs.shift.count(base+5) || !columnPairs.end.count(base+5))return false;
      }
    }
    // [P0,F0,F1] crosses [scale1,exp1,inverse1]. Both captures
    // also cross P1. Preserve every RAW, WAR and WAW edge, including
    // the two replicas of the FIFO and all repeated row broadcasts.
    std::map<Addr,unsigned> prior;
    for(I j=3;j<=9;++j)for(auto op:g[j].ops) {
      auto m=llvm::dyn_cast<MemTransferOp>(op);
      if(!m)continue;
      if(op->hasAttr("delay3") || op->hasAttr("address_binding") ||
         op->hasAttr("runtime_prefetch") || op->hasAttr("weight_page") ||
         integer(op,"repeat_interval")!=1 || integer(op,"group_count")!=1 ||
         integer(op,"wave_count")!=1)return false;
      const bool read=m.getOpcode()=="read";
      if(!read && m.getOpcode()!="write" && m.getOpcode()!="write_tap")return false;
      I row=integer(op,"address");
      const I count=integer(op,"repeat_count"),step=integer(op,"address_stride");
      if(count<=0 || count>word || step< -1 || step>1)return false;
      for(I r=0;r<count;++r,row+=step) {
        if(row<0 || row>=s.target.memory().sram_depth_rows)return false;
        Addr a{I(m.getHemisphere()),integer(op,"slice"),integer(op,"bank"),row};
        if(j<6)prior[a]|=read?1u:2u;
        else if(auto it=prior.find(a);it!=prior.end() && (!read || (it->second&2u)))
          return false;
      }
    }
    Op a=frameOp(g[3]),b=frameOp(g[9]);
    if(!a || !b)return false;
    auto image=readProgram(a),other=readProgram(b);
    auto valid=[](const auto &p) {
      return p.runs.size()==1 && p.runs[0].command.columns &&
             p.runs[0].command.columns->first_column==0;
    };
    if(!valid(image) || !valid(other))return false;
    auto &plan=*image.runs[0].command.columns;
    std::set<Port> queues;
    std::vector<Change> edits;
    Job merged=g[3];
    merged.ops={a};
    merged.ids.insert(merged.ids.end(),g[9].ids.begin(),g[9].ids.end());
    I duration=0;
    for(I pair=0;pair<2;++pair) {
      auto &job=g[pair?9:3];
      auto &cols=(pair?other:image).runs[0].command.columns->columns;
      for(I k=0;k<16;++k)if(cols[k].active!=(k<4))return false;
      std::map<I,Op> lanes;
      for(auto op:job.ops)if(op!=(pair?b:a)) {
        auto m=llvm::dyn_cast<MemTransferOp>(op);
        if(!m || !queues.insert(port(op)).second ||
           !lanes.emplace(I(m.getPackedStream()),op).second)return false;
      }
      if(lanes.size()!=20)return false;
      for(I side=0;side<2;++side) {
        const I oldInput=side?12:0,input=oldInput+(side?-4:4)*pair;
        const I oldOutput=side?0:4,output=oldOutput+pair;
        const I from=2*side,to=from+4*pair;
        auto mul=cols[from],ret=cols[from+1];
        auto source=[](const auto &arg,I slot) {
          return arg.source==Src::Stream && I(arg.index)==slot &&
                 arg.format==F::Fp32 && !arg.delay;
        };
        if(mul.op!=Alu::Multiply || mul.output!=F::Bf16 || mul.emit ||
           !source(mul.lhs,oldInput) || !source(mul.rhs,oldInput+2) ||
           ret.op!=Alu::Bypass || ret.output!=F::Bf16 || !ret.emit ||
           I(ret.output_pair)!=oldOutput || ret.lhs.source!=Src::Column ||
           ret.lhs.format!=F::Bf16 || I(ret.lhs.index)!=from)return false;
        mul.lhs.index=input;mul.rhs.index=input+2;
        ret.lhs.index=to;ret.output_pair=output;
        plan.columns[to]=mul;plan.columns[to+1]=ret;
        // Changing a pair on the same side does not change transport
        // latency. Column distance remains one in every multiply path.
        for(I n=0;n<10;++n) {
          const bool read=n<8;
          const I old=read?32+2*oldInput+n:2*oldOutput+n-8;
          const I sr=read?32+2*input+n:2*output+n-8;
          if(!lanes.count(old))return false;
          auto op=lanes.at(old);
          auto m=llvm::cast<MemTransferOp>(op);
          const I at=integer(op,"cycle")-job.at;
          if(I(m.getHemisphere())!=side || integer(op,"repeat_count")!=word ||
             integer(op,"address_stride")!=I(!read || n<4) ||
             m.getOpcode()!=(read?"read":"write") || at<0 ||
             at+word>job.end-job.at)return false;
          merged.ops.push_back(op);
          edits.push_back({op,sr,at});
          duration=std::max(duration,at+word);
        }
      }
    }
    mlir::DenseI32ArrayAttr bits;
    try {
      ftlpu::validate_vxm_columns(plan,word,1);
      const auto raw=ftlpu::encode_vxm_program_image(image);
      bits=s.b.getDenseI32ArrayAttr(llvm::ArrayRef<int32_t>(
          reinterpret_cast<const int32_t*>(raw.data()),raw.size()));
    } catch(const std::invalid_argument &) {return false;}
    duration=std::max<I>(duration,ftlpu::vxm_column_last_result(plan,word,1)+sl+1);
    merged.end=merged.at+duration;
    // The outer placement owns rollback, including all earlier pair edits.
    columnPairs.save(a);
    a->setAttr("ftlpu.column_program",bits);
    s.set(a,"frame_interval",duration);
    for(auto &x:edits) {
      columnPairs.save(x.op);
      s.set(x.op,"packed_stream",x.stream);
      s.set(x.op,"cycle",merged.at+x.at);
    }
    const I delta=merged.at-g[9].at;
    for(I id:g[9].ids) {
      columnPairs.shift.at(id)+=delta;
      columnPairs.end.at(id)+=delta;
    }
    columnPairs.remove.push_back(b);
    // S0 E0 I0 S1 E1 I1 P0123 F0 F1 F2 F3. Leave external producers
    // and downstream consumers in place. Rebuild every shifted owner.
    std::rotate(g+3,g+6,g+9);
    g[6]=std::move(merged);
    jobs.erase(jobs.begin()+index+9);
    for(I i=index;i<I(jobs.size());++i)for(I id:jobs[i].ids)owner.at(id)=i;
    return true;
  };
  // Preserve the leading score pair for the early projection frontier.
  bool context=false;
  for(I i=0;i+11<I(jobs.size());++i) {
    const auto &j=jobs[i];
    if(j.unit<4 && planner.nodes[j.id].outputs.front().dtype=="bf16")context=true;
    if(context && j.unit==5 && j.ids.size()==4 && candidate(i))i+=10;
  }
};
packQuadProbabilities();
