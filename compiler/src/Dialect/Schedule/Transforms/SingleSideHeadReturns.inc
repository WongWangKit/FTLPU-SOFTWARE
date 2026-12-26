// Remove a mirrored FIFO sink only after every physical DirectOut operand
// has been bound. The reservation of both addresses stays in the Tensor.
// The side reported here is the only one on which this schedule produces
// a value. A retained local Write consumes the inward stream before the
// bridge; for a remote reader no local tap is required.
void pruneSingleSideHeadReturns() {
#ifdef FTLPU_EXPERIMENTAL_VXM_COLUMNS
  using Op=mlir::Operation*;
  using E=fc::target::StreamEndpoint;
  using D=fc::target::StreamDirection;
  using Timing=fc::target::NativeProjectionTiming;
  using fc::schedule::MemTransferOp;
  using fc::schedule::SxmOp;
  using fc::schedule::TimelineOp;
  using fc::schedule::NativeW8TileOp;
  if(!planner.columnQK || !planner.splitMxmResults ||
     !graphScheduleEnabled || !graphScheduleBoundary.empty() || !weightPingPong ||
     wideWaveCapacity()!=4 || !Timing::fits(s.target) || planner.persistentState)return;
  const I word=s.target.memory().bytes_per_word,reverse=s.target.streams().streams_per_direction;
  const I sl=s.target.throughput().tile_rows;
  const I latency=ftlpu::sxm_fifo::first_output_cycle(word,sl);
  const I units=s.target.throughput().mxms_per_hemisphere;
  if(units!=2 || reverse!=32)return;
  std::map<std::string,Op> lines;
  std::map<I,llvm::json::Object*> report;
  std::map<Key,std::vector<Key>> readers;
  for(auto &r:nodeRanges)if(auto obj=r.getAsObject())
    if(auto id=obj->getInteger("node"))report[*id]=obj;
  for(I i=0;i<I(planner.nodes.size());++i) {
    const auto &n=planner.nodes[i];
    if(n.deviceTaskDrain)return;
    for(I k=0;k<I(n.inputs.size());++k)
      for(auto key:n.inputs[k].refs.producers())readers[key].emplace_back(i,k);
  }
  for(const auto &f:finals)
    for(auto key:f.refs.producers())readers[key].emplace_back(-1,-1);
  using Queue=std::tuple<I,I,I>;
  std::map<Queue,std::vector<Op>> queues;
  for(auto &op:s.function.front()) {
    if(auto tl=llvm::dyn_cast<TimelineOp>(op))lines[tl.getName().str()]=&op;
    if(auto m=llvm::dyn_cast<MemTransferOp>(op))
      queues[{m.getHemisphere(),integer(&op,"bank"),m.getSlice()}].push_back(&op);
  }
  auto simple=[&](Op m) {
    return integer(m,"wave_count")==1 && integer(m,"group_count")==1 &&
           integer(m,"repeat_interval")==1 && integer(m,"repeat_count")>0;
  };
  std::vector<Op> discard,local;
  auto prune=[&](I id) {
    const auto &n=planner.nodes[id];
    if(!n.gatheredFifo || !n.mirroredJoin || !n.in.empty() || n.fifoPanelRows ||
       n.outputs.empty() || n.outputs.size()!=n.out.size() ||
       !lines.count(n.name) || !report.count(id) || captureBirth.count(id))return;
    // The emitter produces one transpose, its input runs, the two return
    // legs and a named timeline in that order. Do not match by time alone.
    Op fifo=lines.at(n.name)->getPrevNode();
    std::set<Op> legs;
    while(fifo && llvm::isa<MemTransferOp>(fifo)) {
      if(llvm::cast<MemTransferOp>(fifo).getOpcode()!="read")legs.insert(fifo);
      fifo=fifo->getPrevNode();
    }
    if(!fifo || !llvm::isa<SxmOp>(fifo))return;
    auto sx=llvm::cast<SxmOp>(fifo);
    const I src=integer(fifo,"hemisphere"),at=integer(fifo,"cycle")+latency;
    auto ports=sx.getDestinationStreams();
    if(sx.getOpcode()!="transpose" || sx.getInputRow() || sx.getOutputRow() ||
       sx.getOutputTile() || ports.size()!=2 || src!=std::max<I>(0,n.fifoCaptureSide))return;
    const I sr=llvm::cast<mlir::IntegerAttr>(ports[0]).getInt();
    if(sr<reverse || sr+1>=2*reverse || llvm::cast<mlir::IntegerAttr>(ports[1]).getInt()!=sr+1)return;
    I dst=-1,first=0;
    std::vector<Op> drop,consume;
    for(I j=0;j<I(n.out.size());++j) {
      auto home=n.out[j];
      const auto ids=slices(home);
      const auto &value=n.outputs[j];
      const I bank=field(home,"bank"),base=field(home,"base_row");
      if(value.dtype!="bf16" || value.shape.size()!=2 || value.shape[1]!=word ||
         ids.size()!=2 || text(home,"hemisphere")!="both" || field(home,"bank_tile_rows"))return;
      const I rows=value.shape[0];
      if(rows<1 || rows>word-first || !readers.count({id,j}))return;
      // Every row must have exactly one physical consumer. A split V panel
      // may have several users, but only for disjoint ranges on one side.
      std::set<Op> actual;
      std::set<std::pair<I,I>> used;
      I last=0;
      for(auto [reader,k]:readers.at({id,j})) {
        if(reader<=id || k<0 || k>1 || !report.count(reader) ||
           !wideProductLanes.count(reader) || !wideProductLanes.at(reader).direct ||
           !wideProductReads.count(reader) || wideProductReads.at(reader).size()!=2)return;
        const auto &user=planner.nodes[reader];
        auto &r=*report.at(reader);
        const I unit=r.getInteger("mxm_unit").value_or(-1);
        if(!user.planarBf16Product || !lines.count(user.name) || unit<0 || unit>=2*units ||
           r.getInteger("bf16_reduction_words").value_or(0)!=1 ||
           r.getInteger("staged_operands").value_or(1) || (dst>=0 && dst!=unit/units))return;
        dst=unit/units;
        // Verify the bound read view and the actual delay3 MEM commands.
        const auto &bound=wideProductReads.at(reader)[k];
        for(const auto &q:bound)if(text(q.home,"hemisphere")!=(dst?"west":"east"))return;
        Op raw=lines.at(user.name)->getPrevNode();
        while(raw && llvm::isa<MemTransferOp>(raw))raw=raw->getPrevNode();
        if(!raw || !llvm::isa<NativeW8TileOp>(raw) || integer(raw,"unit_id")!=unit ||
           raw->getAttrOfType<mlir::StringAttr>("weight_format").getValue()!="raw_bf16" ||
           raw->getAttrOfType<mlir::StringAttr>("backend").getValue()!="direct_out")return;
        const I start=integer(raw,"cycle")+(k?0:integer(raw,"compute_offset"));
        const I limit=k?word:integer(raw,"tokens");
        bool observed=false;
        for(Op rd=raw->getPrevNode();rd && llvm::isa<MemTransferOp>(rd);rd=rd->getPrevNode()) {
          auto m=llvm::cast<MemTransferOp>(rd);
          if(m.getOpcode()!="read" || integer(rd,"bank")!=bank)continue;
          const I b=m.getSlice()==ids[0]?0:m.getSlice()==ids[1]?1:-1;
          if(b<0)continue;
          const I addr=m.getAddress(),count=m.getRepeatCount(),step=integer(rd,"address_stride");
          const I end=addr+step*(count-1);
          if(std::min(addr,end)>=base+rows || std::max(addr,end)<base)continue;
          const I expected=k?(b?ftlpu::rtl::Config::raw_weight_hi:ftlpu::rtl::Config::raw_weight_lo)
                            :integer(raw,"activation_stream")+b;
          const I beat=integer(rd,"cycle")+Timing::hop(ids[b])-start;
          if(m.getHemisphere()!=dst || !simple(rd) || !rd->hasAttr("delay3") ||
             m.getPackedStream()!=expected || step!=(k?-1:1) || beat<0 || beat+count>limit ||
             std::min(addr,end)<base || std::max(addr,end)>=base+rows)return;
          for(I pos=0;pos<count;++pos)if(!used.emplace(b,addr+pos*step).second)return;
          observed=true;
          actual.insert(rd);
          last=std::max(last,integer(rd,"cycle")+count);
        }
        if(!observed)return;
      }
      if(dst<0 || I(used.size())!=2*rows)return;
      for(I side=0;side<2;++side)for(I b=0;b<2;++b) {
        const bool near=side==src;
        const I travel=near?s.target.transport_latency(E::SxmResult,E::Mem,D::West,ids[b]).value():
            s.target.transport_latency(E::SxmResult,E::VxmInput,D::West,0).value()+1+ids[b]/s.group;
        const I wr=at+first+travel;
        Op sink=nullptr;
        for(auto op:queues[{side,bank,ids[b]}]) {
          const I t=integer(op,"cycle");
          if(t>=last)continue;
          // Older norm and projection trains may use blocked MEM runs.
          // Do not classify a completed train as a reader of this word.
          if(t<wr) {
            const I finish=t+1+(integer(op,"repeat_count")-1)*integer(op,"repeat_interval")+
                (integer(op,"group_count")-1)*integer(op,"group_interval")+
                (integer(op,"wave_count")-1)*integer(op,"wave_interval");
            if(finish+(op->hasAttr("delay3")?2*(sl-1):0)<=wr)continue;
          }
          const I addr=integer(op,"address"),count=integer(op,"repeat_count");
          I low=addr,high=addr;
          auto axis=[&](I extent,I step) {
            const I delta=(extent-1)*step;
            low+=std::min<I>(0,delta);
            high+=std::max<I>(0,delta);
          };
          axis(count,integer(op,"address_stride"));
          axis(integer(op,"group_count"),integer(op,"group_address_stride"));
          axis(integer(op,"wave_count"),integer(op,"wave_address_stride"));
          if(low>=base+rows || high<base)continue;
          if(!simple(op))return;
          if(actual.count(op)) {
            if(t<wr+rows)return;
            continue;
          }
          auto m=llvm::cast<MemTransferOp>(op);
          if(sink || t!=wr || !legs.erase(op) || addr!=base || count!=rows ||
             integer(op,"address_stride")!=1 || op->hasAttr("delay3") ||
             m.getOpcode()!=(near?"write_tap":"write") ||
             m.getPackedStream()!=sr+b-(near?0:reverse))return;
          sink=op;
        }
        if(!sink)return;
        if(side!=dst)drop.push_back(sink);
        else if(near)consume.push_back(sink);
      }
      first+=rows;
    }
    if(!legs.empty() || drop.empty())return;
    (*report.at(id))["fifo_consumer_hemisphere"]=dst?"west":"east";
    discard.insert(discard.end(),drop.begin(),drop.end());
    local.insert(local.end(),consume.begin(),consume.end());
  };
  for(I i=0;i<I(planner.nodes.size());++i)prune(i);
  for(auto op:local)op->setAttr("opcode",s.b.getStringAttr("write"));
  for(auto op:discard)op->erase();
#endif
}
