// Keep the exact emitted packets until the page cuts have been compacted.
// A time range alone cannot distinguish an overlapped reduction from a
// concurrent projection (or from the previous page's pending result).
struct TerminalSumPacket {
  I owner;
  mlir::Operation *command;
  std::vector<mlir::Operation *> transfers;
};
std::vector<TerminalSumPacket> terminalSumPackets;
I terminalPageGuard=0;

// Lower an entire terminal chain of split projection sums in one transaction.
// Leave the original program intact unless both the column graph and every
// physical port in the replacement can be proven from the linked schedule.
void fuseTerminalPageSums() {
#ifdef FTLPU_EXPERIMENTAL_VXM_FP32_IO
  // A BF16-only NVX3 header must fail at build time if this option is requested.
  static_assert(requires { ftlpu::vxm_column_pairs(ftlpu::rtl::Format::Fp32); });
  using Op=mlir::Operation*;
  using End=fc::target::StreamEndpoint;
  using Dir=fc::target::StreamDirection;
  using Input=ftlpu::VxmColumnInput;
  using S=ftlpu::VxmColumnSource;
  using F=ftlpu::rtl::Format;
  using O=ftlpu::rtl::VxmOperation;
  auto rejectSum = [](int line) {
    if (std::getenv("FTLPU_GRAPH_PROGRESS"))
      llvm::errs() << "terminal sum fallback " << line << "\n";
  };
  const I word=s.target.memory().bytes_per_word;
  const I rows=planner.columnRows(), count=rows/4;
  const I sl=s.target.throughput().tile_rows, refill=physicalIcuRefill();
  const I n=planner.nodes.size();
  if(!planner.pipelinedColumns || !planner.independentHalfScales ||
     !weightPingPong || terminalBands.empty() || !graphScheduleEnabled ||
     !graphScheduleBoundary.empty() || word%8 || rows%8 || count<=0 ||
     (rows!=word && !fc::target::NativeProjectionTiming::supportsLongSweep(s.target,rows)) ||
     s.target.streams().streams_per_direction!=32)return rejectSum(__LINE__);
  I first=*terminalBands.begin()-3;
  if(first<0 || n-first<4 || (n-first)%4)return rejectSum(__LINE__);
  std::map<I,llvm::json::Object*> info;
  for(auto &v:nodeRanges)if(auto obj=v.getAsObject())
    if(auto id=obj->getInteger("node"))info[*id]=obj;
  const bool narrow=!terminalBands.count(n-1);
  const I stop=n-(narrow?4:0);
  for(I i=first;i<n;++i) {
    auto &u=planner.nodes[i];
    I stage=(i-first)%4;
    if(!info.count(i) || !info[i]->getInteger("nominal_start") ||
       !u.function || u.deviceTaskDrain || u.parallel>=0 || u.activationWindow>=0 ||
       u.function->hasAttr("ftlpu.imem_drain_after") ||
       u.outputs.size()!=1 || u.outputs[0].shape!=V{i<stop?rows:rows/2,2*word} ||
       u.outputs[0].dtype!=(stage==3?"bf16":"f32") ||
       u.inputs.size()!=(stage==3?1:2) || retainedOutputHomes.count({i,0}))return rejectSum(__LINE__);
    if(stage && (u.inputs[0].refs.empty() || u.inputs[0].refs.front().node!=i-1))return rejectSum(__LINE__);
    if(stage<3) {
      auto it=consumersByValue.find({i,0});
      if(!u.projectionPageSum || it==consumersByValue.end() ||
         it->second.size()!=1 || !llvm::is_contained(it->second,i+1) ||
         (i<stop && (!projectedRight.count(i) || (!stage && !projectedLeft.count(i)))))return rejectSum(__LINE__);
    } else if(!pairedSumRounds.count(i) || (i<stop && !terminalBands.count(i)) ||
              consumersByValue.count({i,0}) || !last.count({i,0}) || last.at({i,0})!=n)return rejectSum(__LINE__);
  }
  auto start=[&](I i){return *info.at(i)->getInteger("nominal_start");};
  const I begin=start(first);
  std::vector<Op> obsolete,frames,mem;
  for(auto &op:s.function.front()) {
    if(auto line=llvm::dyn_cast<fc::schedule::TimelineOp>(op)) {
      if(integer(&op,"end")<=begin)continue;
      if(integer(&op,"start")<begin || !line.getName().starts_with("mem_materialize."))return rejectSum(__LINE__);
    } else {
      if(!op.hasAttr("cycle") || integer(&op,"cycle")<begin)continue;
      if(llvm::isa<fc::schedule::MemTransferOp>(op))mem.push_back(&op);
      else if(llvm::isa<fc::schedule::NativeVxmFramesOp>(op))frames.push_back(&op);
      else return rejectSum(__LINE__);
      if(op.hasAttr("delay3") || op.hasAttr("runtime_prefetch") ||
         op.hasAttr("weight_ready_cycle"))return rejectSum(__LINE__);
    }
    obsolete.push_back(&op);
  }
  if(I(frames.size())!=n-first)return rejectSum(__LINE__);
  auto cycle=[](Op p){return integer(p,"cycle");};
  llvm::sort(frames,[&](Op a,Op b){return cycle(a)<cycle(b);});
  I moves=0,cut=s.cursor;
  for(auto &r:s.transportDomains) {
    auto obj=r.getAsObject();
    if(!obj || !obj->getInteger("start"))return rejectSum(__LINE__);
    if(*obj->getInteger("start")<begin){if(moves)return rejectSum(__LINE__);continue;}
    const I i=stop+std::max<I>(0,moves/2-1);
    if(!narrow || moves>=8 || obj->getInteger("byte_planes")!=4 ||
       obj->getInteger("vectors")!=rows/2 || obj->getString("phase")!=llvm::StringRef(planner.nodes[i].name))
      return rejectSum(__LINE__);
    cut=std::min(cut,*obj->getInteger("start"));
    ++moves;
  }
  if(moves!=(narrow?8:0))return rejectSum(__LINE__);
  using Port=std::tuple<I,I,I>;
  auto port=[](Op p){return Port{integer(p,"hemisphere"),integer(p,"bank"),integer(p,"slice")};};
  auto addr=[](Op p){return integer(p,"address");};
  auto stream=[](Op p){return integer(p,"packed_stream");};
  auto read=[](Op p){return p->getAttrOfType<mlir::StringAttr>("opcode").getValue()=="read";};
  // Retain the exact linked byte planes. The original NVX3 chain changes
  // hemisphere at every operation, including the last RNE conversion.
  using Key4=std::tuple<I,I,I,I>; // node, physical side, head, operand (2=output)
  std::map<Key4,std::vector<Op>> planes;
  std::array<std::vector<Op>,8> tail;
  std::array<std::vector<Op>,2> tailOut;
  for(I i=first;i<n;++i) {
    auto p=frames[i-first];
    bool round=(i-first)%4==3;
    if(cycle(p)<start(i) || (i+1<n && cycle(p)>=start(i+1)) ||
       integer(p,"frames")!=1 || integer(p,"resident_count")!=(i<stop?count:count/2) ||
       integer(p,"global_word")!=(round?353:614) || integer(p,"active_mask")!=255 ||
       p->hasAttr("ftlpu.column_program"))return rejectSum(__LINE__);
  }
  for(auto p:mem) {
    if(integer(p,"address_stride")!=1 || integer(p,"group_count")!=1 ||
       integer(p,"wave_count")!=1)return rejectSum(__LINE__);
    I side=integer(p,"hemisphere"),sr=stream(p);
    if(side<0 || side>1)return rejectSum(__LINE__);
    if(cycle(p)>=cut) {
      if(!narrow)return rejectSum(__LINE__);
      if(read(p) && integer(p,"repeat_count")==rows/2) {
        for(I j=0;j<moves;++j) {
          auto &r=*s.transportDomains[s.transportDomains.size()-moves+j].getAsObject();
          if(cycle(p)>=*r.getInteger("start") && cycle(p)<*r.getInteger("end") &&
             r.getInteger("source_row")==addr(p) && r.getInteger("source_bank")==integer(p,"bank") &&
             r.getString("source_side")==llvm::StringRef(side?"west":"east"))
            tail[j].push_back(p);
        }
      }
      if(!read(p) && cycle(p)>=cycle(frames.back()) && integer(p,"repeat_interval")==6 &&
         sr/2==(1-side)*4)tailOut[side].push_back(p);
      continue;
    }
    I i=first;
    while(i+1<stop && start(i+1)<=cycle(p))++i;
    if(integer(p,"repeat_count")!=count || integer(p,"repeat_interval")!=6)return rejectSum(__LINE__);
    if(read(p)) {
      I pos=sr-32-16*side;
      if(pos<0 || pos>=16)return rejectSum(__LINE__);
      planes[{i,side,pos/4,(pos%4)/2}].push_back(p);
    } else {
      I pos=sr-8*(1-side);
      if(pos<0 || pos>=8)return rejectSum(__LINE__);
      planes[{i,side,pos/2,2}].push_back(p);
    }
  }
  auto order=[](std::vector<Op> &ps,I width){
    if(I(ps.size())!=width)return false;
    llvm::sort(ps,[](Op a,Op b){return integer(a,"slice")<integer(b,"slice");});
    for(I b=0;b<width;++b)
      if(integer(ps[b],"slice")!=integer(ps.front(),"slice")+b ||
         integer(ps[b],"bank")!=integer(ps.front(),"bank") ||
         integer(ps[b],"address")!=integer(ps.front(),"address"))return false;
    return true;
  };
  for(auto &[key,ps]:planes)
    if(!order(ps,(std::get<0>(key)-first)%4==3 && std::get<3>(key)==2?2:4))return rejectSum(__LINE__);
  for(I i=first;i<stop;++i)for(I side=0;side<2;++side)for(I h=0;h<4;++h) {
    for(I arg=0;arg<3;++arg)if(((i-first)%4!=3 || arg!=1) && !planes.count({i,side,h,arg}))return rejectSum(__LINE__);
    if((i-first)%4) {
      auto a=planes.at({i-1,side,h,2}).front(),b=planes.at({i,side,h,0}).front();
      if(port(a)!=port(b) || addr(a)!=addr(b))return rejectSum(__LINE__);
    }
  }
  if(narrow) {
    for(auto &ps:tail)if(!order(ps,4))return rejectSum(__LINE__);
    for(auto &ps:tailOut)if(!order(ps,2))return rejectSum(__LINE__);
  }

  struct Transfer { Op original; I at,sr,offset; };
  struct Frame {
    I launch,interval,owner;
    ftlpu::VxmCommand cmd;
    std::vector<Transfer> transfers;
  };
  std::vector<Frame> program;
  std::map<I,std::pair<I,I>> windows;
  std::map<Port,I> freeAt;
  std::map<Port,std::vector<std::pair<I,I>>> outputs;
  I now=begin;
  for(I i=first;i<n;i+=4) {
    const bool partial=i==stop;
    const I base=now;
    for(I h=0;h<4;++h) {
      Frame f{};
      f.owner=i;
      ftlpu::VxmColumnProgram graph{};
      std::map<Port,I> used;
      // Each chain consumes four independent FP32 words. Queue reuse
      // constrains the sampling edge, not the entire preceding operation.
      for(I side=0;side<(partial?1:2);++side) {
        const I outSide=partial?h/2:side;
        auto &out=partial?tailOut[outSide]:planes.at({i+3,side,h,2});
        std::array<Input,4> operands;
        std::array<I,4> samples;
        for(I arg=0;arg<4;++arg) {
          auto &in=partial?tail[2*arg+h/2]:
             planes.at({i+std::max<I>(0,arg-1),arg==2?1-side:side,h,arg?1:0});
          I src=integer(in.front(),"hemisphere"), offset=partial?h%2*count:0;
          I sample=(s.target.memory().slices_per_hemisphere+s.group-1)/s.group;
          V hops;
          for(Op p:in) {
            auto hop=s.target.transport_latency(End::Mem,End::VxmInput,Dir::West,integer(p,"slice"));
            if(!hop)return rejectSum(__LINE__);
            hops.push_back(*hop);
            sample=std::max<I>(sample,used[port(p)]+*hop);
            for(auto [a,b]:outputs[port(p)])
              if(addr(p)+offset<b && a<addr(p)+offset+count)return rejectSum(__LINE__);
          }
          // A single-hop chain samples its first two inputs together.
          // Later operands arrive on the next two physical add edges.
          if constexpr(ftlpu::kVxmColumnMaxDelay==0)
            if(arg>=2)sample=std::max(sample,samples[0]+arg-1);
          I pair=8*src+2*arg;
          operands[arg]={S::Stream,unsigned(pair),F::Fp32};
          samples[arg]=sample;
          for(I b=0;b<4;++b) {
            I t=sample-hops[b];
            f.transfers.push_back({in[b],t,32+2*pair+b,offset});
            used[port(in[b])]=t+count+refill;
          }
        }
        unsigned ready=0;
        for(unsigned j=0;j<4;++j) {
          unsigned col=unsigned(4*side)+j;
          auto &c=graph.columns[col];
          c.active=true;
          c.op=j==3?O::Bypass:O::Add;
          I issue=j?ready+1:samples[0]+1;
          if(j!=3)issue=std::max(issue,samples[j+1]+1);
          else {
            c.emit=true;
            c.output=F::Bf16;
            c.output_pair=unsigned((1-outSide)*4);
            for(auto p:out) {
              auto hop=s.target.transport_latency(End::VxmResult,End::Mem,Dir::East,integer(p,"slice"));
              if(!hop)return rejectSum(__LINE__);
              issue=std::max<I>(issue,used[port(p)]-*hop);
            }
          }
          if(issue>ftlpu::kVxmColumnMaxIssue ||
             (j && issue-ready-1>ftlpu::kVxmColumnMaxDelay))return rejectSum(__LINE__);
          c.issue=unsigned(issue);
          if(j)c.lhs={S::Column,col-1,F::Fp32};
          else {
            c.lhs=operands[0];
            c.lhs.delay=unsigned(issue-1-samples[0]);
          }
          if(j<3) {
            c.rhs=operands[j+1];
            c.rhs.delay=unsigned(issue-1-samples[j+1]);
          }
          if(std::max(c.lhs.delay,c.rhs.delay)>ftlpu::kVxmColumnMaxDelay)return rejectSum(__LINE__);
          ready=ftlpu::vxm_column_result(c);
        }
        for(I b=0;b<2;++b) {
          Op p=out[b];
          I hop=*s.target.transport_latency(End::VxmResult,End::Mem,Dir::East,integer(p,"slice"));
          I offset=partial?h%2*count:0;
          outputs[port(p)].emplace_back(addr(p)+offset,addr(p)+offset+count);
          f.transfers.push_back({p,ready+hop,8*(1-outSide)+b,offset});
        }
      }
      auto &cmd=f.cmd;
      cmd.resident.config={};
      cmd.resident.output=true;
      cmd.resident.output_each=true;
      cmd.resident.count=count;
      cmd.resident.interval=1;
      cmd.columns=graph;
      ftlpu::validate_vxm_candidate(cmd);
      f.interval=ftlpu::vxm_column_last_result(graph,count,1)+sl+1;
      I earliest=begin;
      for(auto &t:f.transfers)earliest=std::max(earliest,freeAt[port(t.original)]-t.at);
      // Adjacent quarters with the same physical column program and
      // compatible ports can form one uninterrupted II=1 row domain.
      if(h && !partial) {
        auto &prev=program.back();
        const I offset=prev.cmd.resident.count;
        std::vector<std::uint32_t> a,b;
        ftlpu::encode_vxm_columns(a,*prev.cmd.columns);
        ftlpu::encode_vxm_columns(b,graph);
        if(prev.launch+offset>=earliest && a==b &&
           offset+count<=ftlpu::kVxmResidentMaxCount) {
          for(auto t:f.transfers) {
            t.at+=offset;
            freeAt[port(t.original)]=prev.launch+t.at+count+refill;
            prev.transfers.push_back(t);
          }
          prev.cmd.resident.count+=count;
          prev.interval+=count;
          ftlpu::validate_vxm_candidate(prev.cmd);
          now+=count;
          continue;
        }
      }
      now=std::max(now,earliest);
      f.launch=now;
      for(auto &t:f.transfers)
        freeAt[port(t.original)]=now+t.at+count+refill;
      now+=f.interval;
      program.push_back(std::move(f));
    }
    windows.emplace(i,std::make_pair(base,now));
  }
  I end=now;
  for(auto [port,t]:freeAt)end=std::max<I>(end,t-refill+sl-1);
  if(end>=s.cursor)return rejectSum(__LINE__);
#ifdef FTLPU_EXPERIMENTAL_PAGE_HOLD
  // Run already materialized reductions during the final, input-only
  // MXM sweep. The first reverse result occupies the same SRs as the
  // vector inputs and is an absolute end to this opportunity. Keep the
  // complete frame, MEM tails, and all superlanes inside the free region.
  auto overlapPrefix=[&] {
    I cut=0;
    const I flight=physicalStreamFlight();
    for(auto &op:s.function.front())
      if(auto tl=llvm::dyn_cast<fc::schedule::TimelineOp>(op))
        if(tl.getName().starts_with("c2c.window.binding:")) {
          terminalPageGuard=std::max(terminalPageGuard,integer(&op,"end")-integer(&op,"start"));
          cut=std::max(cut,integer(&op,"end"));
        }
    // Long sweeps have a load in flight across HOLD. Place reductions
    // against the final matrix calendar, after retiming these loads.
    if(rows>word || !cut || cut+2*flight>=begin)return;
    I limit=begin,launch=cut+flight+1;
    std::vector<Op> concurrent;
    for(auto &op:s.function.front()) {
      if(!op.hasAttr("cycle") || cycle(&op)>=begin)continue;
      if(auto m=llvm::dyn_cast<fc::schedule::MemTransferOp>(op)) {
        if(integer(&op,"group_count")!=1 || integer(&op,"wave_count")!=1)return;
        I release=cycle(&op)+(m.getRepeatCount()-1)*I(m.getRepeatInterval())+1+
            (op.hasAttr("delay3")?3:1)*(sl-1)+refill;
        if(release<=cut)continue;
        if(!read(&op)) {
          if(cycle(&op)<cut)return;
          limit=std::min(limit,cycle(&op)-flight);
        } else if(stream(&op)>=s.target.streams().streams_per_direction)return;
        concurrent.push_back(&op);
      } else if(llvm::isa<fc::schedule::NativeVxmFramesOp>(op)) {
        if(cycle(&op)+integer(&op,"frame_interval")+flight>cut)return;
      } else if(llvm::isa<fc::schedule::NativeW8TileOp>(op)) {
        auto name=op.getAttrOfType<mlir::StringAttr>("backend");
        if(!name)return;
        if(name.getValue()=="acc_out") {
          I first=cycle(&op)+integer(&op,"compute_offset")+
              fc::target::NativeProjectionTiming::resultOffset();
          if(first+integer(&op,"tokens")+flight>cut)
            limit=std::min(limit,first-flight);
        }
      } else return;
    }
    I split=begin;
    for(auto &f:program) {
      I t=launch+f.launch-begin;
      if(t+f.interval>limit)break;
      bool ok=true;
      for(const auto &r:f.transfers) {
        auto src=r.original;
        I first=t+r.at;
        if(first+count+sl-1>limit){ok=false;break;}
        for(auto peer:concurrent) {
          if(port(peer)==port(src)) {
            I time=cycle(peer),span=(integer(peer,"repeat_count")-1)*integer(peer,"repeat_interval")+1;
            if((time+span+refill>first && time<first+count+refill) ||
               ((!read(peer) || !read(src)) &&
                addr(peer)<addr(src)+r.offset+count &&
                addr(src)+r.offset<=addr(peer)+(integer(peer,"repeat_count")-1)*integer(peer,"address_stride")))
              ok=false;
          }
          if(integer(peer,"hemisphere")==integer(src,"hemisphere") && stream(peer)==r.sr &&
             cycle(peer)<first+count+flight &&
             cycle(peer)+(integer(peer,"repeat_count")-1)*integer(peer,"repeat_interval")+1+flight>first)
            ok=false;
        }
      }
      if(!ok)break;
      split=f.launch+f.interval;
    }
    if(split==begin || split>=now)return;
    const I saving=split-begin;
    auto move=[&](I x){return x<split?launch+x-begin:x-saving;};
    for(auto &f:program)f.launch=move(f.launch);
    for(auto &[owner,range]:windows) {
      range.first=move(range.first);
      range.second=move(range.second-1)+1;
    }
    end-=saving;
  };
  overlapPrefix();
#endif
  for(auto &f:program) {
    fc::schedule::emitResidentDomain(s.b,s.loc,f.cmd,1,f.interval,f.launch);
    auto *command=&*std::prev(s.b.getInsertionPoint());
    terminalSumPackets.push_back({f.owner,command,{}});
    for(auto &t:f.transfers) {
      auto p=s.b.clone(*t.original);
      terminalSumPackets.back().transfers.push_back(p);
      s.set(p,"cycle",f.launch+t.at);
      s.set(p,"packed_stream",t.sr);
      s.set(p,"address",addr(t.original)+t.offset);
      s.set(p,"repeat_interval",1);
      s.set(p,"repeat_count",count);
    }
  }
  for(Op p:obsolete)p->erase();
  for(I j=0;j<moves;++j)s.transportDomains.pop_back();
  for(auto [owner,range]:windows)for(I j=0;j<4;++j) {
    auto &record=*info.at(owner+j);
    record["nominal_start"]=range.first;
    record["nominal_end"]=owner+4==n?end:range.second;
    record["column_reduction_owner"]=owner;
  }
  s.cursor=end;
#endif
}

// Run only after the elastic cut pass. In particular a retained Load can
// move the last Drain into the next page. Admission uses the resulting
// physical train, never the nominal range of either producer.
enum class ReductionPlacement { Advance, BalanceReceivers };
void advanceTerminalPageSums(ReductionPlacement mode) {
#if defined(FTLPU_EXPERIMENTAL_VXM_FP32_IO) && defined(FTLPU_EXPERIMENTAL_PAGE_HOLD)
  using Op=mlir::Operation*;
  using Port=std::tuple<I,I,I>;
  using Span=std::pair<I,I>;
  using WS=fc::target::NativeProjectionTiming;
  if(terminalSumPackets.empty() || !WS::fits(s.target))return;
  const I sl=s.target.throughput().tile_rows, flight=physicalStreamFlight();
  const I refill=physicalIcuRefill();
  if(terminalPageGuard<flight+sl)return;
  auto at=[](Op op){return integer(op,"cycle");};
  auto queue=[](Op op){return Port{integer(op,"hemisphere"),integer(op,"bank"),integer(op,"slice")};};
  auto read=[](Op op){return op->getAttrOfType<mlir::StringAttr>("opcode").getValue()=="read";};
  auto length=[](Op op){return (integer(op,"repeat_count")-1)*integer(op,"repeat_interval")+1;};
  auto rows=[](Op op){
    I a=integer(op,"address"),b=a+(integer(op,"repeat_count")-1)*integer(op,"address_stride");
    return Span{std::min(a,b),std::max(a,b)+1};
  };
  std::set<Op> ours;
  std::set<I> destinations;
  for(const auto &p:terminalSumPackets) {
    if(!llvm::isa<fc::schedule::NativeVxmFramesOp>(p.command) ||
       p.transfers.empty())return;
    ours.insert(p.command);
    for(Op m:p.transfers) {
      ours.insert(m);
      if(!read(m))destinations.insert(integer(m,"packed_stream"));
    }
  }
  std::map<Port,std::vector<Op>> ports;
  std::vector<Span> unavailable;
  I floor=0,lastCompute=0,lastCut=0;
  for(auto &op:s.function.front()) {
    if(ours.count(&op))continue;
    if(auto line=llvm::dyn_cast<fc::schedule::TimelineOp>(op)) {
      if(line.getName().starts_with("c2c.window.binding:")) {
        const I stop=integer(&op,"end");
        if(stop-integer(&op,"start")!=1)return;
        lastCut=std::max(lastCut,stop);
        // A full-width return frame owns all RX lanes. Leave time for
        // the entire frame and its global transport guard before HOLD.
        unavailable.emplace_back(stop-terminalPageGuard,stop+flight+1);
      } else if(line.getName().contains("drain."))return;
      continue;
    }
    if(llvm::isa<fc::schedule::BindingOp>(op))continue;
    if(!op.hasAttr("cycle"))return;
    const I t=at(&op);
    if(llvm::isa<fc::schedule::NativeVxmFramesOp>(op)) {
      floor=std::max(floor,t+integer(&op,"frame_interval")+flight);
    } else if(llvm::isa<fc::schedule::NativeW8TileOp>(op)) {
      auto backend=op.getAttrOfType<mlir::StringAttr>("backend");
      if(!backend)return;
      const I compute=t+integer(&op,"compute_offset"),tokens=integer(&op,"tokens");
      lastCompute=std::max(lastCompute,compute+tokens);
      if(backend.getValue()=="acc_out") {
        const I first=compute+WS::resultOffset();
        unavailable.emplace_back(first-flight,first+tokens+sl-1+flight);
      }
    } else if(llvm::isa<fc::schedule::MemTransferOp>(op)) {
      if(integer(&op,"group_count")!=1 || integer(&op,"wave_count")!=1)return;
      ports[queue(&op)].push_back(&op);
      const I sr=integer(&op,"packed_stream");
      if(!read(&op) || sr>=s.target.streams().streams_per_direction || destinations.count(sr))
        unavailable.emplace_back(t-flight,t+length(&op)+(op.hasAttr("delay3")?3:1)*(sl-1)+flight);
    } else return;
  }
  if(!lastCut || lastCompute<=lastCut || floor>=lastCompute)return;
  // Every packet is a complete left-associated FP32 sum and BF16 cast.
  // Independent rows may issue out of logical order, but each packet and
  // its exact operand order stay intact. Keep the original post-projection
  // anchor for packets that cannot be placed under the matrix sweep.
  const size_t size=terminalSumPackets.size();
  size_t serial=0;
  auto launch=[&](size_t i){return at(terminalSumPackets[i].command);};
  while(serial<size && launch(serial)<lastCompute)++serial;
  if(serial==size)return;
  llvm::sort(unavailable);
  std::vector<Span> busy;
  for(auto [lo,hi]:unavailable) {
    if(hi<=floor)continue;
    if(!busy.empty() && lo<=busy.back().second)busy.back().second=std::max(busy.back().second,hi);
    else busy.emplace_back(lo,hi);
  }
  struct PacketWindow {
    I ready=0,span=0;
    std::vector<Span> conflicts;
    std::set<size_t> predecessors;
  };
  std::vector<PacketWindow> available(size);
  std::map<Port,std::vector<std::pair<size_t,Op>>> accesses;
  for(size_t i=0;i<size;++i) {
    const auto &packet=terminalSumPackets[i];
    auto &[first,span,conflicts,predecessors]=available[i];
    first=floor;
    span=integer(packet.command,"frame_interval");
    for(auto m:packet.transfers) {
      const auto q=queue(m);
      const auto [a,b]=rows(m);
      const I offset=at(m)-launch(i),tail=offset+length(m);
      if(offset<0)return;
      span=std::max(span,tail+sl-1);
      // A later output can reuse a row released by an earlier packet.
      // Do not move its write across that packet's last physical read.
      for(auto [j,peer]:accesses[q])if(j!=i && (!read(m) || !read(peer))) {
        auto [lo,hi]=rows(peer);
        if(a<hi && lo<b) {
          if(!read(peer))return;
          predecessors.insert(j);
        }
      }
      accesses[q].emplace_back(i,m);
      for(auto peer:ports[q]) {
        I release=at(peer)+length(peer)+(peer->hasAttr("delay3")?3:1)*(sl-1);
        if(release+std::max(flight,refill)<=floor)continue;
        auto [lo,hi]=rows(peer);
        // A pulled read must see its last writer. A pulled write must
        // wait for every old user of its rows, even in later epochs.
        if((!read(m) || !read(peer)) && a<hi && lo<b)
          first=std::max(first,release+std::max(flight,refill)-offset);
        conflicts.emplace_back(at(peer)-tail-refill+1,release+refill-offset);
      }
    }
    for(auto [a,b]:busy)conflicts.emplace_back(a-span+1,b);
    llvm::sort(conflicts);
  }
  V starts(size,-1);
  std::map<Port,I> nextIssue;
  I cursor=floor;
  auto earliest=[&](size_t i) -> I {
    const auto &w=available[i];
    I first=std::max(cursor,w.ready);
    for(auto j:w.predecessors) {
      if(starts[j]<0)return s.cursor;
      first=std::max(first,starts[j]+available[j].span+flight);
    }
    for(auto m:terminalSumPackets[i].transfers)
      first=std::max(first,nextIssue[queue(m)]-(at(m)-launch(i)));
    for(auto [a,b]:w.conflicts) {
      if(first<a)break;
      first=std::max(first,b);
    }
    return first;
  };
  auto place=[&](size_t i,I start) {
    starts[i]=start;
    for(auto m:terminalSumPackets[i].transfers) {
      auto &free=nextIssue[queue(m)];
      free=std::max(free,start+(at(m)-launch(i))+length(m)+refill);
    }
    cursor=start+integer(terminalSumPackets[i].command,"frame_interval");
  };
  I saving=0;
  if(mode==ReductionPlacement::BalanceReceivers) {
    // Panel interleaving can change both page lengths and HOLD cuts.
    // Rebuild the same physical constraints against that final layout.
    for(size_t i=0;i<size;++i)starts[i]=launch(i);
#include "BalanceReturnLeases.inc"
    if(llvm::all_of(llvm::seq<size_t>(0,size),[&](size_t i){return starts[i]==launch(i);}))return;
  } else {
    for(;;) {
      size_t pick=size;
      I best=lastCompute;
      for(size_t i=0;i<size;++i) {
        if(starts[i]>=0 || !terminalBands.count(terminalSumPackets[i].owner+3))continue;
        const I t=earliest(i);
        if(t<best && t+available[i].span<=lastCompute) {best=t;pick=i;}
      }
      if(pick==size)break;
      place(pick,best);
    }
    cursor=std::max(cursor,launch(serial));
    for(size_t i=0;i<size;++i)if(starts[i]<0)place(i,earliest(i));
    // Preserve the original final drain. The narrow tail stays in order.
    if(starts.back()<lastCompute)return;
    saving=launch(size-1)-starts.back();
    if(saving<=0)return;
  }
  std::map<I,Span> ranges;
  for(size_t i=0;i<size;++i) {
    const auto &packet=terminalSumPackets[i];
    const I shift=starts[i]-launch(i);
    s.set(packet.command,"cycle",starts[i]);
    for(auto m:packet.transfers)s.set(m,"cycle",at(m)+shift);
    auto &range=ranges.try_emplace(packet.owner,starts[i],starts[i]).first->second;
    range.first=std::min(range.first,starts[i]);
    range.second=std::max(range.second,starts[i]+integer(packet.command,"frame_interval"));
  }
  s.cursor-=saving;
  ranges.rbegin()->second.second=s.cursor;
  for(auto &entry:nodeRanges)if(auto obj=entry.getAsObject())
    if(auto id=obj->getInteger("column_reduction_owner")) {
      auto p=ranges.at(*id);
      (*obj)["nominal_start"]=p.first;
      (*obj)["nominal_end"]=p.second;
    }
#endif
}
