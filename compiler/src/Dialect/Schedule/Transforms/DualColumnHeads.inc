// Two complete independent reductions can share the same frame when
// each has an entire hemisphere for its score, numerator and feedback.
// Each probability returns directly to its declared FIFO side.
// No Tensor homes are newly allocated. Prove the physical definitions
// of every retained read and every live-out byte before editing the IR.
auto pairColumnHeads=[&]() {
  using Columns=ftlpu::VxmColumnProgram;
  using Lane=std::map<I,Op>;
  using Addr=std::tuple<I,I,I,I>;
  struct Transfer { Op op; I side,sr,at; };
  struct Phase {
    Op frame=nullptr;
    ftlpu::VxmProgram image;
    Lane mem;
    I source=0,feedback=-1;
  };
  std::map<Port,std::vector<Op>> future;
  for(auto &op:s.function.front())if(llvm::isa<MemTransferOp>(op) && integer(&op,"cycle")>=left)
    future[port(&op)].push_back(&op);
  auto same=[](Op a,Op b) {
    for(auto key:{"slice","bank","address"})if(integer(a,key)!=integer(b,key))return false;
    return true;
  };
  const auto plain=[](Op op) {
    return !op->hasAttr("delay3") && !op->hasAttr("address_binding") &&
           !op->hasAttr("runtime_prefetch") && integer(op,"wave_count")==1 &&
           integer(op,"group_count")==1 && integer(op,"repeat_interval")==1;
  };
  auto candidate=[&](I index) {
    Job *group=&jobs[index];
    Phase phases[2][4];
    std::map<Op,Op> value;
    const I start=group->id;
    for(I h=0;h<2;++h) {
      auto *head=group+5*h;
      const I base=start+h*7;
      if(head[0].ids!=V{base,base+1} || head[1].ids!=V{base+2,base+3} ||
         head[2].ids!=V{base+4} || head[3].ids!=V{base+5} ||
         head[4].ids!=V{base+6} || head[4].unit!=4 ||
         !planner.nodes[base+6].mirroredJoin)return false;
      const auto &node=planner.nodes[base];
      if(node.inputs.size()!=1 || node.inputs[0].refs.empty())return false;
      const auto ref=node.inputs[0].refs.front();
      if(ref.node<first || ref.node>=start || ref.output || ref.index ||
         !planner.nodes[ref.node].planarBf16Product ||
         !node.inputs[0].refs.isWholeProducer(ref,word*word))return false;
      for(I j:{I(0),I(2)}) {
        const I id=base+j,consumer=base+(j?5:2);
        auto u=consumersByValue.find({id,0});
        if(u==consumersByValue.end() || u->second!=V{id+1,consumer} ||
           !this->last.count({id,0}) || this->last.at({id,0})!=consumer ||
           retainedOutputHomes.count({id,0}) || !linked(id+1,id+2))return false;
      }
      if(!linked(base+4,base+5) || !linked(base+5,base+6))return false;
      for(I k=0;k<4;++k) {
        auto &p=phases[h][k];
        auto &job=head[k];
        if(job.unit!=5)return false;
        for(auto op:job.ops) {
          if(llvm::isa<NativeVxmFramesOp>(op)) {
            if(p.frame || integer(op,"cycle")!=job.at || integer(op,"frames")!=1 ||
               integer(op,"resident_count")!=(k==2?1:word) || integer(op,"resident_interval")!=1 ||
               !op->getAttrOfType<mlir::DenseI32ArrayAttr>("ftlpu.column_program"))return false;
            p.frame=op;continue;
          }
          auto m=llvm::dyn_cast<MemTransferOp>(op);
          if(!m || !plain(op) || (m.getOpcode()!="read" && m.getOpcode()!="write"))return false;
          const I sr=m.getPackedStream();
          if(!p.mem.emplace(sr,op).second)return false;
        }
        if(!p.frame)return false;
        p.image=readProgram(p.frame);
        if(p.image.runs.size()!=1 || !p.image.runs.front().command.columns)return false;
        const auto &plan=*p.image.runs.front().command.columns;
        auto &cols=plan.columns;
        p.source=plan.first_column;
        const I width=k==0?2:k==1?5:k==2?8:2;
        if(p.source<0 || p.source+width>16 || (k>=2 && p.source))return false;
        for(I j=0;j<16;++j) {
          auto &col=cols[j];
          if(j>=p.source && j<p.source+width) {
            if(!col.active)return false;
          } else if(col.active) {
            if(k>=2 || !ftlpu::vxm_column_reduce(col,j) ||
               col.lhs.source!=Src::Column || I(col.lhs.index)!=p.source+width-2 ||
               col.op!=(k?Alu::Add:Alu::Max))return false;
            if(col.output_pair==6)p.feedback=j;
            else if(col.output_pair!=2)return false;
          }
        }
        auto c=cols.data()+p.source;
        auto input=[](const auto &x,I pair) {
          return x.source==Src::Stream && I(x.index)==pair && x.format==F::Fp32 && !x.delay;
        };
        auto edge=[](const auto &x,I j){return x.source==Src::Column && I(x.index)==j;};
        const auto &ret=c[width-1];
        if(!input(c[0].lhs,0) || ret.op!=Alu::Bypass || !ret.emit || ret.output_pair!=4 ||
           !edge(ret.lhs,p.source+width-2) || ret.output!=(k==3?F::Bf16:F::Fp32))return false;
        if(k<2 && p.feedback<0)return false;
        if(k==0 && (c[0].op!=Alu::Multiply || c[0].rhs.source!=Src::Immediate ||
                    (c[0].emit && c[0].output_pair)))return false;
        const bool mirroredScore=k==0 && c[0].emit;
        if(k==1 && (c[0].op!=Alu::Subtract || !input(c[0].rhs,2) ||
                    c[1].op!=Alu::Multiply || !edge(c[1].lhs,p.source) ||
                    c[1].rhs.source!=Src::Immediate || c[2].op<Alu::Special0 ||
                    ftlpu::vxm_column_lut(p.source+2,c[2])!=0 ||
                    !edge(c[2].lhs,p.source+1) || c[3].op!=Alu::Multiply ||
                    !edge(c[3].lhs,p.source+2) || !edge(c[3].rhs,p.source+2)))return false;
        if(k==2 && (c[0].op<Alu::Special0 || ftlpu::vxm_column_lut(0,c[0])!=1 ||
                    c[1].op!=Alu::Multiply || !edge(c[1].lhs,0) || !input(c[1].rhs,8)))return false;
        if(k==3 && (c[0].op!=Alu::Multiply || !input(c[0].rhs,2) ||
                    c[0].output!=F::Bf16))return false;
        // Match both byte planes of BF16 and all four planes of FP32.
        unsigned lanes=0;
        auto check=[&](I sr,I bytes,I side,bool read,I count,I stride) {
          for(I b=0;b<bytes;++b) {
            if(!p.mem.count(sr+b))return false;
            auto op=p.mem.at(sr+b);
            if(integer(op,"hemisphere")!=side || integer(op,"repeat_count")!=count ||
               (count!=1 && integer(op,"address_stride")!=stride) ||
               llvm::cast<MemTransferOp>(op).getOpcode()!=(read?"read":"write"))return false;
            ++lanes;
            if(!read) {
              if(side && (!p.mem.count(sr+b+8) || !same(op,p.mem.at(sr+b+8))))return false;
              value[op]=side?p.mem.at(sr+b+8):op;
            }
          }
          return true;
        };
        const I count=k==2?1:word,bytes=k==3?2:4;
        if(!check(32,4,0,true,count,1) || !check(8,bytes,0,false,count,1) ||
           ((k || mirroredScore) && !check(0,bytes,1,false,count,1)) ||
           (k<2 && !check(12,4,0,false,1,1)) ||
           ((k==1 || mirroredScore) && !check(4,4,1,false,1,1)) ||
           ((k==1 || k==3) && !check(36,4,0,true,word,0)) ||
           (k==2 && !check(48,4,1,true,1,1)) || lanes!=p.mem.size())return false;
      }
      for(I b=0;b<4;++b) {
        auto &p=phases[h];
        if(!same(p[0].mem.at(8+b),p[1].mem.at(32+b)) ||
           !same(p[0].mem.at(12+b),p[1].mem.at(36+b)) ||
           !same(p[1].mem.at(12+b),p[2].mem.at(32+b)) ||
           !same(p[1].mem.at(4+b),p[2].mem.at(48+b)) ||
           !same(p[1].mem.at(8+b),p[3].mem.at(32+b)) ||
           !same(p[2].mem.at(8+b),p[3].mem.at(36+b)))return false;
      }
    }
    // The correction samples SUM once. Its unmodified value travels
    // eight registers on the bypass while the RCP traverses seven ALU
    // cycles and one hop. Both operands must arrive on the very same edge.
    if(ftlpu::rtl::vxm_operation_cycles(Alu::Special0)!=8 ||
       ftlpu::rtl::vxm_operation_cycles(Alu::Bypass)!=1)return false;
    // Keep the FIFO read side fixed. If the two BF16 outputs use
    // the same MEM queue, issue them separately around the first FIFO.
    auto alias=[&](I left,I right,I k,I a,I b,I width) {
      for(I p=0;p<width;++p)for(I q=0;q<width;++q)
        if(port(phases[left][k].mem.at(a+p))==port(phases[right][k].mem.at(b+q)))return true;
      return false;
    };
    const auto &firstFifo=planner.nodes[start+6],&secondFifo=planner.nodes[start+13];
    if(firstFifo.fifoCaptureSide!=0 || secondFifo.fifoCaptureSide<0 ||
       secondFifo.fifoCaptureSide>1)return false;
    const bool west=secondFifo.fifoCaptureSide==1;
    const bool split=!west && alias(0,1,3,8,8,2);
    const bool returnMax=alias(0,0,0,12,32,4) || alias(0,1,0,12,32,4);
    const auto &exp=phases[0][1];
    const auto &ec=exp.image.runs.front().command.columns->columns;
    const I sumShift=I(ftlpu::vxm_column_result(ec[exp.source+3]))+7-
                     I(ftlpu::vxm_column_result(ec[exp.feedback]));
    bool returnSum=false;
    for(I w=12;w<16;++w)for(I r=32;r<40;++r)
      if(port(exp.mem.at(w))==port(exp.mem.at(r)) &&
         integer(exp.mem.at(w),"cycle")+sumShift<
         integer(exp.mem.at(r),"cycle")+word+sl-1+physicalIcuRefill())returnSum=true;
    Columns programs[6]{};
    if(returnMax)programs[0].first_column=12;
    if(returnSum)programs[1].first_column=10;
    std::vector<Transfer> routes[6];
    const I sourceJob[]={0,1,2,7,3,8};
    // Keep the east score pair below both DirectOut result trains
    // (40..43 and 44..47). The west correction operands sit above
    // the 52..55 FIFO returns. Moving a stream within one side does
    // not change its physical delay. All spans are reserved by pack.
    auto inputPair=[](I h,I stage)->I {return h?(stage?12:2):0;};
    std::set<Op> keep;
    for(I h=0;h<2;++h)for(I k=0;k<4;++k) {
      auto &p=phases[h][k];
      auto &old=*p.image.runs.front().command.columns;
      const I stage=k<2?k:(k==2?2+h:4+split*h);
      auto &cols=programs[stage].columns;
      const I width=k==0?2:k==1?5:k==2?8:2;
      I base=k==2?7:(k==1?5:2)*h;
      I fb=k?10+5*h:11+2*h;
      if(k==0 && returnMax){base=h?3:12;fb=h?11:2;}
      if(k==1 && returnSum){base=h?0:10;fb=h?9:6;}
      if(k==3 && split)base=0;
      const I output=k==3 && !west?4+(!split)*h:4*(1-h);
      const I input=inputPair(h,k);
      auto relocate=[&](I from,I to) {
        auto &col=cols[to];
        col=old.columns[from];
        if(col.op>=Alu::Special0) {
          col.special_function=ftlpu::vxm_column_lut(from,col);col.op=Alu::Special0;
        }
        for(auto *arg:{&col.lhs,&col.rhs}) {
          if(arg->source==Src::Stream)arg->index+=input;
          if(arg->source==Src::Column)arg->index=arg->index-p.source+base;
        }
        if(k==2 && to==8)col.rhs={Src::Column,0,F::Fp32};
        if(from==p.feedback)col.rhs.index=to;
        if(col.lhs.source==Src::Column)
          col.issue=ftlpu::vxm_column_result(cols[col.lhs.index])+
                    ftlpu::vxm_column_distance(col.lhs.index,to);
        if(from==p.feedback)col.output_pair=output+2;
        else {
          col.emit=to==base+width-1;
          col.output_pair=col.emit?output:0;
        }
      };
      for(I j=0;j<width;++j)relocate(p.source+j,base+j);
      if(k<2)relocate(p.feedback,fb);
      if(k==2) {
        auto &den=cols[0];
        den.active=true;
        den.op=Alu::Bypass;
        den.issue=cols[7].issue;
        den.lhs=cols[7].lhs;
      }
      auto delta=[&](I from,I to) {
        return I(ftlpu::vxm_column_result(cols[to]))-
               I(ftlpu::vxm_column_result(old.columns[from]));
      };
      for(auto [sr,op]:p.mem) {
        if(sr<8 || sr>=48)continue;
        I side=0,stream=sr,shift=0;
        if(sr>=32) {
          stream+=2*input;side=k==0?0:h;
        } else {
          stream+=2*(output-4);side=k==3 && !west?0:h;
          shift=sr>=12?delta(p.feedback,fb):delta(p.source+width-1,base+width-1);
        }
        I cycle=integer(op,"cycle")-group[5*h+k].at+shift;
        if(cycle<0 || !keep.insert(op).second)return false;
        routes[stage].push_back({op,side,stream,cycle});
      }
    }
    // Return the two reciprocal seeds across 15 -> 0. A fresh scalar
    // sample per side meets each seed at the correction multiplier.
    // This uses exactly the original two denominator loads per head,
    // both from the selected, proven replica. No column stores a token.
    auto pairInverses=[&]() {
      Columns plan{};
      plan.first_column=14;
      auto &c=plan.columns;
      std::vector<Transfer> train;
      const I count=1;
      for(I h=0;h<2;++h) {
        const auto &p=phases[h][2];
        auto &old=p.image.runs.front().command.columns->columns;
        const unsigned seed=14+h,base=7*h;
        const I input=inputPair(h,2);
        auto column=[&](I from)->unsigned{return from?base+from-1:seed;};
        for(I j=0;j<8;++j) {
          unsigned to=column(j);
          auto &op=c[to];
          op=old[j];
          if(!j) {
            op.op=Alu::Special0;op.special_function=1;
            op.lhs.index=input;
            continue;
          }
          if(op.lhs.source!=Src::Column || op.lhs.index>=j)return false;
          op.lhs.index=column(op.lhs.index);
          if(j==1)op.rhs.index=input+2;
          else if(op.rhs.source==Src::Column) {
            if(op.rhs.index>=j)return false;
            op.rhs.index=column(op.rhs.index);
          }
          op.issue=ftlpu::vxm_column_result(c[op.lhs.index])+
                   ftlpu::vxm_column_distance(op.lhs.index,to);
          op.emit=j==7;op.output_pair=j==7?4*(1-h):0;
        }
        const I revisit=I(c[base].issue)-c[seed].issue;
        if(revisit<count+physicalIcuRefill())return false;
        const I shift=I(ftlpu::vxm_column_result(c[base+6]))-
                      I(ftlpu::vxm_column_result(old[7]));
        const I origin=group[5*h+2].at;
        for(I b=0;b<4;++b) {
          auto first=p.mem.at(32+b),second=p.mem.at(48+b),out=p.mem.at(8+b);
          const I when=integer(first,"cycle")-origin;
          if(!same(first,second) || keep.count(second))return false;
          train.push_back({first,h,32+2*input+b,when});
          train.push_back({second,h,36+2*input+b,when+revisit});
          train.push_back({out,h,8*(1-h)+b,integer(out,"cycle")-origin+shift});
        }
      }
      try {
        ftlpu::validate_vxm_columns(plan,1,1);
      } catch(const std::invalid_argument &) {return false;}
      const I duration=ftlpu::vxm_column_last_result(plan,1,1)+sl+1;
      if(duration>=integer(phases[0][2].frame,"frame_interval")+
                   integer(phases[1][2].frame,"frame_interval")+physicalIcuRefill())return false;
      for(auto &r:train)keep.insert(r.op);
      programs[2]=plan;routes[2]=std::move(train);routes[3].clear();
      return true;
    };
    const bool joint=pairInverses();
    // Check the full queue interval, including the final superlane.
    // A scalar feedback write may reuse an input only after drain/refill.
    std::array<Job,8> packed;
    std::array<mlir::DenseI32ArrayAttr,6> bits;
    const I numFrames=split?6:5;
    for(I k=0;k<numFrames;++k) {
      if(joint && k==3)continue;
      auto &job=packed[k==5?6:k];
      job=group[sourceJob[k]];
      auto &phase=phases[sourceJob[k]/5][sourceJob[k]%5];
      auto image=phase.image;
      image.runs.front().command.columns=programs[k];
      const I rows=k==2 || k==3?1:word;
      try {
        ftlpu::validate_vxm_columns(programs[k],rows,1);
        auto raw=ftlpu::encode_vxm_program_image(image);
        bits[k]=s.b.getDenseI32ArrayAttr(llvm::ArrayRef<int32_t>(
            reinterpret_cast<const int32_t*>(raw.data()),raw.size()));
      } catch(const std::invalid_argument &) {return false;}
      if(k<2 || (k==2 && joint) || (k==4 && !split)) {
        const auto &other=group[sourceJob[k]+5];
        job.ids.insert(job.ids.end(),other.ids.begin(),other.ids.end());
      }
      auto frame=phase.frame;
      job.ops.clear();job.ops.push_back(frame);
      job.end=job.at+ftlpu::vxm_column_last_result(programs[k],rows,1)+sl+1;
      std::set<std::pair<I,I>> streams;
      std::map<Port,I> free;
      std::map<Port,Transfer> prior;
      auto &train=routes[k];
      std::sort(train.begin(),train.end(),[](const auto &x,const auto &y) {
        return std::tie(x.at,x.sr)<std::tie(y.at,y.sr);
      });
      for(auto &r:train) {
        Port key{r.side,integer(r.op,"slice"),integer(r.op,"bank")};
        if(!streams.emplace(r.side,r.sr).second)return false;
        if(free[key]>r.at) {
          // Only a repeated, non-delayed scalar read may overlap the
          // previous read's propagation to the other superlanes. The
          // physical bank must still finish its own entire ICU refill.
          if(!joint || k!=2 || !prior.count(key))return false;
          const auto &old=prior.at(key);
          if(old.sr<32 || r.sr!=old.sr+4 || !same(old.op,r.op) ||
             integer(old.op,"repeat_count")!=1 || integer(r.op,"repeat_count")!=1 ||
             old.at+1+physicalIcuRefill()>r.at)return false;
        }
        prior.insert_or_assign(key,r);
        const I end=r.at+integer(r.op,"repeat_count");
        free[key]=end+sl-1+physicalIcuRefill();
        job.end=std::max(job.end,job.at+end);
        job.ops.push_back(r.op);
      }
    }
    packed[5]=group[4];packed[numFrames+1]=group[9];
    // Compare definitions in the original order and in the new order,
    // including the two FIFO captures. A moved read must see the same
    // producer and element. An external read must keep its address.
    using Definition=std::pair<Op,I>;
    std::map<Addr,Definition> original,after;
    std::map<Op,std::vector<Definition>> reads;
    auto trace=[&](Op op,I side,bool trial) {
      auto m=llvm::dyn_cast<MemTransferOp>(op);
      if(!m)return true;
      if(!plain(op))return false;
      auto &state=trial?after:original;
      const bool read=m.getOpcode()=="read";
      if(!read && m.getOpcode()!="write" && m.getOpcode()!="write_tap")return false;
      I row=integer(op,"address");
      const I n=integer(op,"repeat_count");
      if(n<=0 || n>word)return false;
      for(I r=0;r<n;++r,row+=integer(op,"address_stride")) {
        Addr a{side,integer(op,"slice"),integer(op,"bank"),row};
        if(!read)state[a]={value.count(op)?value.at(op):op,r};
        else if(!trial)reads[op].push_back(state[a]);
        else {
          if(!reads.count(op) || reads.at(op).at(r)!=state[a] ||
             (!state[a].first && side!=I(m.getHemisphere())))return false;
        }
      }
      return true;
    };
    for(I i=0;i<10;++i)for(auto op:group[i].ops)
      if(llvm::isa<MemTransferOp>(op) && !trace(op,integer(op,"hemisphere"),false))return false;
    for(I i=0;i<numFrames+2;++i) {
      if(joint && i==3)continue;
      if(packed[i].unit==4) {
        for(auto op:packed[i].ops)
          if(llvm::isa<MemTransferOp>(op) && !trace(op,integer(op,"hemisphere"),true))return false;
      } else for(auto &r:routes[i==6?5:i])if(!trace(r.op,r.side,true))return false;
    }
    std::map<Port,std::set<I>> changed;
    auto compare=[&](const auto &state,auto &other) {
      for(const auto &[a,token]:state) {
        auto [side,slice,bank,row]=a;
        if(other[a]!=token)changed[{side,slice,bank}].insert(row);
      }
    };
    compare(original,after);compare(after,original);
    for(auto &[key,rows]:changed) {
      for(auto m:future[key]) {
        if(integer(m,"cycle")<group[9].end)continue;
        const auto opcode=llvm::cast<MemTransferOp>(m).getOpcode();
        I row=integer(m,"address");
        // A delayed read from another word cannot observe this write.
        // Require a single explicit run and prove the whole row range is
        // disjoint. A relocatable load additionally needs the physical
        // page reservation to be above every changed row on this queue.
        if(!plain(m)) {
          const I n=integer(m,"repeat_count"),stride=integer(m,"address_stride");
          if(opcode!="read" || integer(m,"wave_count")!=1 || integer(m,"group_count")!=1 ||
             n<=0 || n>word || row<0 || row>=s.target.memory().sram_depth_rows ||
             stride < -I(s.target.memory().sram_depth_rows) ||
             stride > I(s.target.memory().sram_depth_rows))return false;
          const I tail=row+(n-1)*stride;
          const I low=std::min(row,tail),high=std::max(row,tail);
          if(low<0 || high>=s.target.memory().sram_depth_rows)return false;
          if(m->hasAttr("address_binding") || m->hasAttr("runtime_prefetch") ||
             m->hasAttr("weight_page")) {
            if(!weightPingPong || !weightSlotSlices.count(integer(m,"slice")) ||
               !m->hasAttr("address_binding") || !m->hasAttr("runtime_prefetch") ||
               !m->hasAttr("weight_page") || *rows.rbegin()>=weightPolicy.base_row ||
               low<weightPolicy.base_row || high>=weightPolicy.base_row+weightPolicy.rows)
              return false;
          }
          for(I r=0;r<n;++r)if(rows.count(row+r*stride))return false;
          continue;
        }
        for(I r=0;r<integer(m,"repeat_count");++r,row+=integer(m,"address_stride"))
          if(rows.count(row)) {
            if(opcode!="write" && opcode!="write_tap")return false;
            rows.erase(row);
          }
        if(rows.empty())break;
      }
    }
    // The full candidate is now closed. Commit once, or restore the
    // original attributes if the outer resource calendar rejects it.
    for(I k=0;k<numFrames;++k) {
      if(joint && k==3)continue;
      auto &job=packed[k==5?6:k];
      auto frame=job.ops.front();
      columnPairs.save(frame);
      frame->setAttr("ftlpu.column_program",bits[k]);
      s.set(frame,"frame_interval",job.end-job.at);
      for(auto &r:routes[k]) {
        columnPairs.save(r.op);
        s.set(r.op,"cycle",job.at+r.at);
        s.set(r.op,"hemisphere",r.side);
        s.set(r.op,"packed_stream",r.sr);
        if(r.sr<16) {
          const I h=k<2 || (joint && k==2)?r.side:k<4?k-2:(west?r.side:split?k-4:(r.sr-8)/2);
          const I id=start+7*h+(k<2?2*k+I(r.sr%8>=4):k<4?4:5);
          auto &end=columnPairs.end[id];
          end=std::max(end,job.at+r.at+integer(r.op,"repeat_count"));
        }
      }
      for(I id:job.ids)columnPairs.shift[id]=job.at-group[owner.at(id)-index].at;
    }
    for(I i:{0,1,2,3,5,6,7,8})for(auto op:group[i].ops)
      if(llvm::isa<MemTransferOp>(op)?!keep.count(op):(i==5 || i==6 || (i==7 && joint) || (i==8 && !split)))columnPairs.remove.push_back(op);
    I n=0;
    for(I i=0;i<numFrames+2;++i)if(!joint || i!=3)group[n++]=std::move(packed[i]);
    jobs.erase(jobs.begin()+index+n,jobs.begin()+index+10);
    for(I i=index;i<I(jobs.size());++i)for(I id:jobs[i].ids)owner[id]=i;
    return true;
  };
  for(auto &[_,q]:future)
    std::sort(q.begin(),q.end(),[](Op a,Op b){return integer(a,"cycle")<integer(b,"cycle");});
  // When independent accumulator waves are available, the early
  // projection calendar can schedule a complete pair as one train.
  bool retired=s.target.throughput().mxm_accumulator_blocks>1;
  for(I i=0;i+9<I(jobs.size());++i) {
    if(jobs[i].unit<4 && planner.nodes[jobs[i].id].outputs.front().dtype=="bf16")retired=true;
    if(retired && jobs[i].unit==5 && jobs[i].ids.size()==2 && candidate(i))i+=5;
  }
};
pairColumnHeads();
