// The last elastic page has no successor RX lease. An independent, full
// reduction can run between the two result trains even if it could not
// share an earlier page. Join consecutive runs of the final, partial
// reduction only when every physical byte plane is contiguous.
void compactTerminalReductionTail() {
#if defined(FTLPU_EXPERIMENTAL_VXM_FP32_IO) && defined(FTLPU_EXPERIMENTAL_PAGE_HOLD)
  using Op=mlir::Operation *;
  using WS=fc::target::NativeProjectionTiming;
  using Port=std::tuple<I,I,I>;
  if(terminalSumPackets.empty() || !WS::fits(s.target) || !graphScheduleEnabled ||
     !graphScheduleBoundary.empty() || !weightPingPong)return;
  const I skew=s.target.throughput().tile_rows-1, flight=physicalStreamFlight();
  const I refill=physicalIcuRefill();
  auto at=[](Op p){return integer(p,"cycle");};
  auto port=[](Op p){return Port{integer(p,"hemisphere"),integer(p,"bank"),integer(p,"slice")};};
  auto sr=[](Op p){return integer(p,"packed_stream");};
  auto read=[](Op p){return p->getAttrOfType<mlir::StringAttr>("opcode").getValue()=="read";};
  auto count=[](Op p){return integer(p,"repeat_count");};
  auto addr=[](Op p){return integer(p,"address");};
  auto image=[](Op p){return p->getAttrOfType<mlir::DenseI32ArrayAttr>("ftlpu.column_program");};
  I cut=0,lastCompute=0,finalResult=0,done=0;
  for(auto &op:s.function.front()) {
    if(auto tl=llvm::dyn_cast<fc::schedule::TimelineOp>(op)) {
      if(tl.getName().starts_with("c2c.window.binding:")) {
        if(integer(&op,"end")-integer(&op,"start")!=1)return;
        cut=std::max(cut,integer(&op,"end"));
      } else if(tl.getName().contains("drain."))return;
      done=std::max(done,integer(&op,"end"));
    } else if(llvm::isa<fc::schedule::NativeW8TileOp>(op)) {
      I compute=at(&op)+integer(&op,"compute_offset");
      lastCompute=std::max(lastCompute,compute+integer(&op,"tokens"));
      auto backend=op.getAttrOfType<mlir::StringAttr>("backend");
      if(!backend)return;
      if(backend.getValue()=="acc_out")
        finalResult=std::max(finalResult,compute+WS::resultOffset());
    } else if(!llvm::isa<fc::schedule::BindingOp,fc::schedule::MemTransferOp,
                         fc::schedule::NativeVxmFramesOp>(op))return;
  }
  if(!cut || cut>=finalResult || finalResult>=lastCompute)return;
  using Packet=TerminalSumPacket;
  std::vector<Packet *> pending;
  std::set<Op> moving;
  for(auto &p:terminalSumPackets)if(at(p.command)>=lastCompute) {
    if(p.transfers.empty() || !image(p.command) || integer(p.command,"frames")!=1 ||
       integer(p.command,"resident_interval")!=1)return;
    pending.push_back(&p);
    moving.insert(p.command);
    for(Op m:p.transfers) {
      if(at(m)<at(p.command) || m->hasAttr("delay3") || m->hasAttr("runtime_prefetch") ||
         m->hasAttr("address_binding") || integer(m,"address_stride")!=1 ||
         integer(m,"repeat_interval")!=1 || integer(m,"wave_count")!=1 ||
         integer(m,"group_count")!=1 || !moving.insert(m).second)return;
    }
  }
  if(pending.empty())return;
  llvm::sort(pending,[&](Packet *a,Packet *b){return at(a->command)<at(b->command);});
  size_t split=0;
  while(split<pending.size() && terminalBands.count(pending[split]->owner+3))++split;
  if(split==pending.size() || (pending.size()-split)%2)return;
  const I owner=pending.back()->owner;
  struct Join {
    Packet *first,*second;
    mlir::DenseI32ArrayAttr program;
    I rows,interval;
  };
  std::vector<Join> joined;
  std::set<I> tailStreams;
  for(size_t i=split;i<pending.size();i+=2) {
    auto *a=pending[i],*b=pending[i+1];
    I n=integer(a->command,"resident_count");
    if(a->owner!=owner || b->owner!=owner || image(a->command)!=image(b->command) ||
       integer(b->command,"resident_count")!=n || n<=0 || 2*n>ftlpu::kVxmResidentMaxCount ||
       a->transfers.size()!=b->transfers.size())return;
    std::set<Port> used;
    for(size_t j=0;j<a->transfers.size();++j) {
      Op x=a->transfers[j],y=b->transfers[j];
      if(port(x)!=port(y) || !used.insert(port(x)).second || sr(x)!=sr(y) ||
         read(x)!=read(y) || count(x)!=n || count(y)!=n || addr(y)!=addr(x)+n ||
         at(x)-at(a->command)!=at(y)-at(b->command))return;
      tailStreams.insert(sr(x));
    }
    auto raw=image(a->command).asArrayRef();
    try {
      auto [program,rows]=ftlpu::decode_vxm_program_image({raw.begin(),raw.end()});
      if(rows!=1 || program.runs.size()!=1 || program.runs.front().per_token)return;
      auto &cmd=program.runs.front().command;
      if(!cmd.columns || cmd.resident.count!=n || cmd.resident.interval!=1)return;
      cmd.resident.count=2*n;
      I interval=ftlpu::vxm_column_last_result(*cmd.columns,2*n,1)+skew+2;
      auto data=ftlpu::encode_vxm_program_image(program);
      joined.push_back({a,b,s.b.getDenseI32ArrayAttr(llvm::ArrayRef<int32_t>(
          reinterpret_cast<const int32_t *>(data.data()),data.size())),2*n,interval});
    } catch(const std::invalid_argument &) {return;}
  }
  // Do not move across a page cut or another vector command. The end of
  // the previous reverse train and the start of the last result (at the
  // MXM, not at its eventual SRAM home) delimit the open interval.
  I first=cut+flight+1,limit=finalResult-flight;
  I after=std::max(done,lastCompute);
  std::vector<Op> concurrent;
  for(auto &op:s.function.front()) {
    if(moving.count(&op))continue;
    if(llvm::isa<fc::schedule::NativeVxmFramesOp>(op)) {
      if(integer(&op,"frames")!=1)return;
      first=std::max(first,at(&op)+integer(&op,"frame_interval")+flight);
    } else if(llvm::isa<fc::schedule::NativeW8TileOp>(op)) {
      if(op.getAttrOfType<mlir::StringAttr>("backend").getValue()!="acc_out")continue;
      I result=at(&op)+integer(&op,"compute_offset")+WS::resultOffset();
      I end=result+integer(&op,"tokens")+skew;
      if(result<finalResult)first=std::max(first,end+flight);
      after=std::max(after,end);
    } else if(llvm::isa<fc::schedule::MemTransferOp>(op)) {
      if(integer(&op,"wave_count")!=1 || integer(&op,"group_count")!=1)return;
      I start=at(&op),end=start+(count(&op)-1)*integer(&op,"repeat_interval")+1;
      I last=end+(op.hasAttr("delay3")?3:1)*skew;
      // The queue refills from its final issue, independently of the
      // downstream skew. Also wait through the last physical SL, and
      // through a full stream flight whenever a packed SR is reused.
      after=std::max({after,last,end+physicalTapWait(),end+refill});
      if(tailStreams.count(sr(&op)))after=std::max(after,last+flight);
      if(last+flight<=cut)continue;
      if(start<finalResult && (!read(&op) || sr(&op)>=s.target.streams().streams_per_direction))
        first=std::max(first,last+flight);
      concurrent.push_back(&op);
    }
  }
  after=std::max(after,first);
  // Full packets retain their relative order and every original offset.
  // The single-hop input/output SRs and all ICU queues must be disjoint
  // while the packet is live. A future matrix write may not alias a row
  // being read early, even when the two issue windows are disjoint.
  std::vector<I> launches;
  for(size_t i=0;i<split;++i) {
    const auto &p=*pending[i];
    I duration=integer(p.command,"frame_interval");
    bool fits=true;
    for(Op m:p.transfers) {
      I time=first+at(m)-at(p.command);
      duration=std::max(duration,time-first+count(m)+skew);
      for(Op peer:concurrent) {
        I start=at(peer),end=start+(count(peer)-1)*integer(peer,"repeat_interval")+1+
            (peer->hasAttr("delay3")?3:1)*skew;
        if(port(peer)==port(m)) {
          if(start<time+count(m)+skew+refill && time<end+refill)fits=false;
          I a=addr(peer),b=a+(count(peer)-1)*integer(peer,"address_stride");
          if(start>=time && (!read(peer) || !read(m)) &&
             std::min(a,b)<addr(m)+count(m) && addr(m)<=std::max(a,b))fits=false;
        }
        if(sr(peer)==sr(m) && start<time+count(m)+skew+flight && time<end+flight)fits=false;
      }
    }
    if(!fits || first+duration>limit) {
      launches.clear();
      break;
    }
    launches.push_back(first);
    first+=duration+flight;
  }
  // An activation train can bisect the available interval on just one
  // bank. Group the first halves of two returns before the train. Fill
  // the queue turnaround with independent rows of a matching program.
  // These rows are removed from their original run, never recomputed.
  struct Edit {
    Op op;
    I time,base,rows;
    bool extracted;
  };
  struct Run {
    Packet *packet;
    I time,rows,duration;
    mlir::DenseI32ArrayAttr bits;
  };
  std::vector<Edit> splice;
  std::vector<Run> runs;
  auto interleave=[&](Packet &a,Packet &b,Packet &other) {
    const I n=integer(other.command,"resident_count"),gap=refill;
    if(n<=gap || integer(a.command,"resident_count")!=2*n ||
       integer(b.command,"resident_count")!=2*n || image(a.command)!=image(b.command) ||
       !image(other.command) || at(other.command)>=cut ||
       !terminalBands.count(other.owner+3) || !terminalBands.count(a.owner+3) ||
       a.transfers.size()!=2*other.transfers.size() ||
       b.transfers.size()!=a.transfers.size())return false;
    std::vector<Run> plan;
    auto frame=[&](Packet &p,I time,I rows) {
      auto raw=image(p.command).asArrayRef();
      auto [program,numRows]=ftlpu::decode_vxm_program_image({raw.begin(),raw.end()});
      if(numRows!=1 || program.runs.size()!=1 || program.runs.front().per_token ||
         program.runs.front().start!=0 || rows>ftlpu::kVxmResidentMaxCount)return false;
      auto &cmd=program.runs.front().command;
      if(!cmd.columns || cmd.resident.interval!=1 ||
         cmd.resident.count!=integer(p.command,"resident_count"))return false;
      cmd.resident.count=rows;
      I span=ftlpu::vxm_column_last_result(*cmd.columns,rows,1)+skew+2;
      auto data=ftlpu::encode_vxm_program_image(program);
      auto bits=s.b.getDenseI32ArrayAttr(llvm::ArrayRef<int32_t>(
          reinterpret_cast<const int32_t *>(data.data()),data.size()));
      plan.push_back({&p,time,rows,span,bits});
      return true;
    };
    I start=cut+flight+1;
    std::set<Op> selected;
    for(auto p:{&a,&b,&other})selected.insert(p->transfers.begin(),p->transfers.end());
    std::map<Port,std::vector<Op>> history;
    for(auto &op:s.function.front()) {
      if(moving.count(&op) || &op==a.command || selected.count(&op))continue;
      if(llvm::isa<fc::schedule::NativeVxmFramesOp>(op))
        start=std::max(start,at(&op)+integer(&op,"frame_interval")+flight);
      if(!llvm::isa<fc::schedule::MemTransferOp>(op))continue;
      I end=at(&op)+(count(&op)-1)*integer(&op,"repeat_interval")+1;
      if(end+3*skew+flight<=at(other.command))continue;
      history[port(&op)].push_back(&op);
      if(at(&op)>=finalResult || read(&op))continue;
      // A normal write has consumed the returning stream. A tap has not.
      if(op.getAttrOfType<mlir::StringAttr>("opcode").getValue()!="write" ||
         op.hasAttr("delay3"))start=std::max(start,end+3*skew+flight);
      else start=std::max(start,end+std::max(skew,physicalTapWait()));
    }
    try {
      if(!frame(other,at(other.command),2*n) || plan.front().bits!=image(a.command))return false;
      plan.clear();
      if(!frame(other,at(other.command),n-gap) ||
         !frame(a,start,3*n+gap) ||
         !frame(b,start+plan.back().duration,n))return false;
    } catch(const std::invalid_argument &) {return false;}
    if(plan.back().time+plan.back().duration>limit)return false;
    std::vector<Edit> trial;
    auto append=[&](Packet &p,I begin,I stop,I time,bool extracted) {
      std::set<Port> used;
      for(Op m:p.transfers) {
        I offset=at(m)-at(p.command);
        if(offset<begin || offset>=stop)continue;
        if(m->hasAttr("delay3") || m->hasAttr("address_binding") ||
           m->hasAttr("runtime_prefetch") || count(m)!=n ||
           integer(m,"repeat_interval")!=1 || integer(m,"address_stride")!=1 ||
           !used.insert(port(m)).second)return false;
        // The extracted rows can cross live page leases. C2C writes do
        // not appear in the unlinked compute-side MEM command list.
        if(extracted && dynamicPageSlices.count(integer(m,"slice")))return false;
        trial.push_back({m,time+offset-begin,addr(m)+(extracted?n-gap:0),
                         extracted?gap:n,extracted});
      }
      return used.size()==other.transfers.size();
    };
    if(!append(a,0,n,start,false) || !append(other,0,n,start+n,true) ||
       !append(b,0,n,start+n+gap,false) || !append(a,n,2*n,start+2*n+gap,false) ||
       !append(b,n,2*n,plan.back().time,false))return false;
    for(const auto &x:trial) {
      I finish=x.time+x.rows;
      if(finish+skew>limit)return false;
      for(auto &y:trial)if(&x!=&y && port(x.op)==port(y.op)) {
        if(x.time<y.time+y.rows+refill && y.time<finish+refill)return false;
        if((!read(x.op) || !read(y.op)) && x.base<y.base+y.rows && y.base<x.base+x.rows)return false;
      }
      // Compare both the old and the proposed access times against real
      // reads and clobbers. No lifetime is inferred from the node index.
      for(Op m:history[port(x.op)]) {
        I lo=at(m),end=lo+(count(m)-1)*integer(m,"repeat_interval")+1;
        I hi=end+(m->hasAttr("delay3")?3:1)*skew;
        if(x.time<std::max(hi,end+refill) && lo<finish+refill)return false;
        if(std::min(x.time,at(x.op))>=hi ||
           std::max(finish,at(x.op)+n)+skew<=lo || (read(m) && read(x.op)))continue;
        I u=addr(m),v=u+(count(m)-1)*integer(m,"address_stride");
        if(std::min(u,v)<x.base+x.rows && x.base<=std::max(u,v))return false;
      }
      for(Op m:concurrent)if(!selected.count(m) && sr(m)==sr(x.op)) {
        I end=at(m)+(count(m)-1)*integer(m,"repeat_interval")+1+
              (m->hasAttr("delay3")?3:1)*skew;
        if(at(m)>=finish+skew+flight || x.time>=end+flight)continue;
        // Opposite local routes do not intersect. Even then require a
        // consuming write and a complete refill after its final SL.
        if(integer(m,"hemisphere")==integer(x.op,"hemisphere") || !read(x.op) ||
           m->getAttrOfType<mlir::StringAttr>("opcode").getValue()!="write" ||
           x.time<end+refill)return false;
      }
    }
    splice=std::move(trial);
    runs=std::move(plan);
    return true;
  };
  if(split && launches.empty()) {
    Packet *last=nullptr;
    for(auto &p:terminalSumPackets)if(at(p.command)<lastCompute &&
       (!last || at(p.command)>at(last->command)))last=&p;
    if(split==1 && last && at(last->command)>cut)
      for(auto it=terminalSumPackets.rbegin();it!=terminalSumPackets.rend();++it)
        if(interleave(*last,*pending.front(),*it))break;
    if(runs.empty())after=std::max(after,at(pending[split]->command));
  }
  I cursor=after,newEnd=after;
  std::map<Port,I> freeAt;
  for(auto &j:joined) {
    for(Op m:j.first->transfers) {
      I time=cursor+at(m)-at(j.first->command);
      if(time<freeAt[port(m)])return;
      freeAt[port(m)]=time+j.rows+refill;
      newEnd=std::max(newEnd,time+j.rows+skew);
    }
    cursor+=j.interval;
  }
  newEnd=std::max(newEnd,cursor);
  if(newEnd>=s.cursor)return;
  // Commit only after the entire suffix and final drain have been proven.
  if(!runs.empty()) {
    for(auto &r:runs) {
      auto cmd=r.packet->command;
      cmd->setAttr("ftlpu.column_program",r.bits);
      s.set(cmd,"frame_interval",r.duration);
      s.set(cmd,"resident_count",r.rows);
      s.set(cmd,"cycle",r.time);
    }
    auto *lead=runs[1].packet,*follow=runs[2].packet;
    lead->transfers.clear();
    follow->transfers.clear();
    mlir::OpBuilder::InsertionGuard guard(s.b);
    for(const auto &edit:splice) {
      auto *p=edit.time<runs[2].time?lead:follow;
      Op m=edit.op;
      if(edit.extracted) {
        s.b.setInsertionPointAfter(lead->command);
        s.set(m,"repeat_count",runs.front().rows);
        m=s.b.clone(*m);
      }
      s.set(m,"cycle",edit.time);
      s.set(m,"address",edit.base);
      s.set(m,"repeat_count",edit.rows);
      m->moveAfter(p->transfers.empty()?p->command:p->transfers.back());
      p->transfers.push_back(m);
    }
  }
  for(size_t i=0;i<launches.size();++i) {
    auto &p=*pending[i];
    I shift=launches[i]-at(p.command);
    for(Op m:p.transfers)s.set(m,"cycle",at(m)+shift);
    s.set(p.command,"cycle",launches[i]);
  }
  cursor=after;
  for(auto &j:joined) {
    auto cmd=j.first->command;
    I shift=cursor-at(cmd);
    for(Op m:j.first->transfers) {
      s.set(m,"cycle",at(m)+shift);
      s.set(m,"repeat_count",j.rows);
    }
    cmd->setAttr("ftlpu.column_program",j.program);
    s.set(cmd,"cycle",cursor);
    s.set(cmd,"frame_interval",j.interval);
    s.set(cmd,"resident_count",j.rows);
    for(Op m:j.second->transfers)m->erase();
    j.second->command->erase();
    j.second->command=nullptr;
    cursor+=j.interval;
  }
  terminalSumPackets.erase(std::remove_if(terminalSumPackets.begin(),terminalSumPackets.end(),
      [](const Packet &p){return !p.command;}),terminalSumPackets.end());
  std::map<I,std::pair<I,I>> ranges;
  for(const auto &p:terminalSumPackets) {
    I t=at(p.command);
    auto &r=ranges.try_emplace(p.owner,t,t).first->second;
    r.first=std::min(r.first,t);
    r.second=std::max(r.second,t+integer(p.command,"frame_interval"));
  }
  if(!runs.empty())for(auto &r:runs) {
    auto &range=ranges.at(r.packet->owner);
    range.first=std::min(range.first,runs[1].time);
    range.second=std::max(range.second,runs[1].time+runs[1].duration);
  }
  ranges.at(owner).second=s.cursor=newEnd;
  for(auto &entry:nodeRanges)if(auto obj=entry.getAsObject())
    if(auto id=obj->getInteger("column_reduction_owner")) {
      auto r=ranges.at(*id);
      (*obj)["nominal_start"]=r.first;
      (*obj)["nominal_end"]=r.second;
    }
#endif
}
