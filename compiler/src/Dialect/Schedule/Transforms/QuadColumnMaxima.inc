// Four heads expose four full precision reductions without a fifth
// return port. Preserve the exact rounded multiply feeding Max, then
// rematerialize that one FP32 value on the subtract path. Both reads
// see the same direct result. Never contract or reassociate either chain.
auto mergeHeadMaxima=[&]() {
  using Columns=ftlpu::VxmColumnProgram;
  using Addr=std::tuple<I,I,I,I>;
  using Lane=std::map<I,Op>;
  struct Edit { Op op,source; I sr,offset; };
  auto candidate=[&](I index) {
    auto *g=jobs.data()+index;
    const I start=g->id;
    const I span=g[3].ids.size()==4?3:6;
    if(index+span+1>=I(jobs.size()))return false;
    // Require both pairs to be the already checked dual-column form.
    // With coalesced probabilities the second pair directly follows I0.
    for(I p=0;p<2;++p) {
      const I base=start+p*14;
      if(g[p*span].ids!=V{base,base+1,base+7,base+8} ||
         g[p*span+1].ids!=V{base+2,base+3,base+9,base+10})return false;
    }
    auto laneMap=[](const Job &j,Lane &m) {
      for(auto op:j.ops)if(!llvm::isa<NativeVxmFramesOp>(op)) {
        auto tr=llvm::dyn_cast<MemTransferOp>(op);
        if(!tr || !m.emplace(tr.getPackedStream(),op).second ||
           op->hasAttr("delay3") || op->hasAttr("address_binding") ||
           op->hasAttr("runtime_prefetch") || integer(op,"wave_count")!=1 ||
           integer(op,"group_count")!=1 || integer(op,"repeat_interval")!=1)return false;
      }
      return true;
    };
    // An input must remain the last physical definition through exp.
    // A Max moved earlier may not touch any intervening live row.
    std::set<Addr> reads,writes;
    auto touch=[&](Op op,auto fn) {
      auto m=llvm::cast<MemTransferOp>(op);
      const I rows=m.getRepeatCount();
      I row=integer(op,"address"),stride=integer(op,"address_stride");
      if(rows<1 || rows>word || stride< -1 || stride>1)return false;
      for(I k=0;k<rows;++k,row+=stride)
        if(!fn(Addr{m.getHemisphere(),integer(op,"slice"),integer(op,"bank"),row}))return false;
      return true;
    };
    for(I j=0;j<span;++j)for(auto op:g[j].ops)
      if(auto m=llvm::dyn_cast<MemTransferOp>(op))
        if(!touch(op,[&](Addr a){
          (m.getOpcode()=="read"?reads:writes).insert(a);return true;
        }))return false;
    std::array<Job,3> out{g[0],g[1],g[span+1]};
    std::array<std::vector<Edit>,3> edit;
    std::array<Columns,3> program{};
    std::array<mlir::DenseI32ArrayAttr,3> raw;
    std::vector<Op> dead;
    std::map<I,I> end;
    auto sample=[](auto &operand,I i) {
      return operand.source==Src::Stream && operand.format==F::Fp32 &&
             I(operand.index)==i;
    };
    auto arrival=[](const auto &cols,I src,I dst)->I {
      return ftlpu::vxm_column_result(cols[src])+ftlpu::vxm_column_distance(src,dst);
    };
    for(I p=0;p<2;++p) {
      Job &score=g[p*span],&exp=g[p*span+1];
      auto sf=frameOp(score),ef=frameOp(exp);
      Lane a,b;
      if(!sf || !ef || !laneMap(score,a) || !laneMap(exp,b) ||
         a.size()!=24 || b.size()!=32)return false;
      auto sp=readProgram(sf),ep=readProgram(ef);
      if(sp.runs.size()!=1 || ep.runs.size()!=1 || !sp.runs[0].command.columns ||
         !ep.runs[0].command.columns)return false;
      auto &scols=*sp.runs[0].command.columns;
      auto &ecols=*ep.runs[0].command.columns;
      if(scols.first_column || ecols.first_column)return false;
      auto &sc=scols.columns,&ec=ecols.columns;
      auto &max=program[0].columns,&num=program[p+1].columns;
      if(p) {
        out[0].ids.insert(out[0].ids.end(),score.ids.begin(),score.ids.end());
        dead.push_back(sf);
      }
      for(I h=0;h<2;++h) {
        const I head=2*p+h,m=2*head,k=7*h;
        const I startId=start+7*head;
        const I oldOut=8*(1-h),newOut=oldOut+4*(1-p);
        const I a0=2*h,fb=11+2*h,e0=5*h,sum=10+5*h;
        auto factor=sc[a0],maximum=sc[fb];
        if(!factor.active || factor.emit || factor.op!=Alu::Multiply ||
           !sample(factor.lhs,2*h) || factor.rhs.source!=Src::Immediate ||
           factor.output!=F::Fp32 || !ftlpu::vxm_column_reduce(maximum,fb) ||
           maximum.op!=Alu::Max || maximum.lhs.index!=a0 ||
           !ftlpu::vxm_column_reduce(ec[sum],sum) || ec[sum].op!=Alu::Add ||
           ec[sum].lhs.index!=e0+3 || ec[e0].op!=Alu::Subtract ||
           !sample(ec[e0].lhs,12*h) || !sample(ec[e0].rhs,12*h+2))return false;
        max[m]=factor;max[m].lhs.index=m;
        max[m+1]=maximum;max[m+1].lhs.index=m;max[m+1].rhs.index=m+1;
        max[m+1].output_pair=newOut/2;
        max[m+1].issue=arrival(max,m,m+1);
        num[k]=factor;
        num[k+1]=ec[e0];
        num[k+1].lhs={Src::Column,unsigned(k),F::Fp32};
        num[k+1].rhs.index=h?14:4;
        num[k+1].issue=arrival(num,k,k+1);
        for(I j=1;j<5;++j) {
          auto &c=num[k+1+j];c=ec[e0+j];
          if(c.lhs.source!=Src::Column || c.lhs.index!=e0+j-1)return false;
          c.lhs.index=k+j;
          if(c.rhs.source==Src::Column) {
            if(c.rhs.index!=e0+j-1)return false;
            c.rhs.index=k+j;
          }
          if(c.op>=Alu::Special0)c.special_function=ftlpu::vxm_column_lut(e0+j,c);
          c.issue=arrival(num,k+j,k+1+j);
        }
        num[k+6]=ec[sum];num[k+6].lhs.index=k+4;num[k+6].rhs.index=k+6;
        num[k+6].issue=arrival(num,k+4,k+6);
        auto delta=[](const auto &next,const auto &old)->I {
          return I(ftlpu::vxm_column_result(next))-I(ftlpu::vxm_column_result(old));
        };

        const I lag=I(num[k+1].issue)-I(ec[e0].issue);
        for(I z=0;z<4;++z) {
          const I rd=32+4*h+z,old=32+24*h+z;
          if(!a.count(rd) || !a.count(oldOut+z) || !a.count(oldOut+4+z) ||
             !b.count(old) || !b.count(old+4) || !b.count(oldOut+z) ||
             !b.count(oldOut+4+z))return false;
          auto src=a.at(rd),feed=a.at(oldOut+4+z),maxRead=b.at(old+4);
          if(integer(src,"hemisphere") || integer(src,"repeat_count")!=word ||
             integer(src,"address_stride")!=1 || integer(feed,"repeat_count")!=1 ||
             integer(maxRead,"address_stride")!=0 || integer(maxRead,"repeat_count")!=word)
            return false;
          if(p && (!touch(src,[&](Addr key){return !writes.count(key);}) ||
                   !touch(feed,[&](Addr key){return !writes.count(key) && !reads.count(key);})))
            return false;
          // Replace the old score read with a read of the raw FP32
          // matrix. Matching the macro, not just its address, preserves
          // both the plane-by-plane skew and the original slot timing.
          const I sampleAt=integer(src,"cycle")-score.at;
          const I retire=integer(feed,"cycle")-score.at+delta(max[m+1],sc[fb]);
          edit[0].push_back({src,src,32+4*head+z,sampleAt});
          edit[0].push_back({feed,feed,newOut+z,retire});
          dead.push_back(a.at(oldOut+z));
          end[startId]=end[startId+1]=std::max(end[startId],out[0].at+retire+1);
          auto &e=edit[p+1];
          e.push_back({b.at(old),src,rd,sampleAt});
          e.push_back({maxRead,maxRead,(h?60:40)+z,integer(maxRead,"cycle")-exp.at+lag});
          for(I j=0;j<2;++j) {
            auto op=b.at(oldOut+4*j+z);
            const I at=integer(op,"cycle")-exp.at+delta(num[k+5+j],ec[j?sum:e0+4]);
            e.push_back({op,op,oldOut+4*j+z,at});
            const I id=startId+2+j;
            end[id]=std::max(end[id],exp.at+at+integer(op,"repeat_count"));
          }
        }
      }
    }
    for(I j=0;j<3;++j) {
      auto &q=out[j];
      auto frame=frameOp(q);
      auto image=readProgram(frame);
      image.runs.front().command.columns=program[j];
      try {
        ftlpu::validate_vxm_columns(program[j],word,1);
        auto code=ftlpu::encode_vxm_program_image(image);
        raw[j]=s.b.getDenseI32ArrayAttr(llvm::ArrayRef<int32_t>(
             reinterpret_cast<const int32_t*>(code.data()),code.size()));
      } catch(const std::invalid_argument &){return false;}
      std::set<Port> queues;
      I duration=ftlpu::vxm_column_last_result(program[j],word,1)+sl+1;
      q.ops.clear();q.ops.push_back(frame);
      for(auto &x:edit[j]) {
        if(x.offset<0 || !queues.insert(port(x.source)).second)return false;
        q.ops.push_back(x.op);
        duration=std::max(duration,x.offset+integer(x.source,"repeat_count"));
      }
      q.end=q.at+duration;
    }
    // Ensure every retained direct input is still intact at replay,
    // including a potential intervening write to another view.
    for(I pair=0;pair<2;++pair) {
      const I p=pair*span;
      for(auto &op:edit[1+pair])if(op.source!=op.op) {
        if(!touch(op.source,[&](Addr key){
          for(I j=0;j<=p;++j)
            for(auto m:g[j].ops)if(auto tr=llvm::dyn_cast<MemTransferOp>(m))
              if(tr.getOpcode()!="read" && integer(m,"slice")==std::get<1>(key) &&
                 integer(m,"bank")==std::get<2>(key) && integer(m,"hemisphere")==std::get<0>(key) &&
                 !touch(m,[&](Addr a){return a!=key;}))return false;
          return true;
        }))return false;
      }
    }
    for(I j=0;j<3;++j) {
      auto op=out[j].ops.front();
      columnPairs.save(op);
      op->setAttr("ftlpu.column_program",raw[j]);
      s.set(op,"frame_interval",out[j].end-out[j].at);
      for(auto &x:edit[j]) {
        columnPairs.save(x.op);
        if(x.op!=x.source)x.op->setAttrs(x.source->getAttrDictionary());
        s.set(x.op,"packed_stream",x.sr);
        s.set(x.op,"cycle",out[j].at+x.offset);
      }
    }
    for(I id:g[span].ids)columnPairs.shift.at(id)+=g[0].at-g[span].at;
    for(auto [id,t]:end)columnPairs.end[id]=t;
    columnPairs.remove.insert(columnPairs.remove.end(),dead.begin(),dead.end());
    g[0]=std::move(out[0]);g[1]=std::move(out[1]);g[span+1]=std::move(out[2]);
    jobs.erase(jobs.begin()+index+span);
    for(I i=index;i<I(jobs.size());++i)for(I id:jobs[i].ids)owner.at(id)=i;
    return true;
  };
  bool core=false;
  for(I i=0;i+4<I(jobs.size());++i) {
    if(jobs[i].unit<4 && planner.nodes[jobs[i].id].outputs.front().dtype=="bf16")core=true;
    if(core && jobs[i].unit==5 && jobs[i].ids.size()==4 && candidate(i))i+=3;
  }
};
mergeHeadMaxima();
