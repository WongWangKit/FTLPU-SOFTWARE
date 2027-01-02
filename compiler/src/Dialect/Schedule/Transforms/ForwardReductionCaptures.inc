// The fallback emits one complete mirrored word per FIFO. A directly
// connected reduction consumes each token at column zero. The opposite
// copy cannot coexist with that consume, even if its SRAM address is free.
struct ReductionFrame {
  I id,at,end;
  mlir::Operation *issue=nullptr;
  std::vector<mlir::Operation*> members;
};
struct ReductionGroup { I first,last,at,end;std::string reason; };
struct ReductionCapture {
  I id;
  mlir::Operation *timeline;
  std::vector<mlir::Operation*> ops;
};

// Only successful forwarding trials publish these FIFO-to-VXM connections.
// Keep operation identity until all graph-level retiming has finished.
std::map<mlir::Operation*, I> reductionFifoRows;
#if defined(FTLPU_EXPERIMENTAL_VXM_COLUMNS) && defined(FTLPU_EXPERIMENTAL_VXM_ALL_SPECIAL)
void forwardReductionCaptures(const std::vector<ReductionCapture> &captures,
                              const std::vector<ReductionFrame> &jobs,
                              std::vector<ReductionGroup> &groups,
                              std::vector<mlir::Operation*> &remove,
                              const std::map<I,J*> &nodes, const std::map<I,J*> &regions,
                              I &end) {
  using namespace fc::schedule;
  using Op=mlir::Operation*;
  using E=fc::target::StreamEndpoint;
  using D=fc::target::StreamDirection;
  using Src=ftlpu::VxmColumnSource;
  const I word=s.target.memory().bytes_per_word,sl=s.target.throughput().tile_rows;
  const I latency=ftlpu::sxm_fifo::first_output_cycle(word,sl);
  const auto hop=s.target.transport_latency(E::SxmResult,E::VxmInput,D::West,0);
  if(!hop || captures.empty() || sl<1 || word<=sl+physicalIcuRefill())return;
  I floor=std::numeric_limits<I>::max();
  std::map<I,const ReductionCapture*> sources;
  std::map<I,std::set<I>> users;
  for(auto &c:captures) {
    const auto &n=planner.nodes[c.id];
    floor=std::min(floor,I(*regions.at(c.id)->getInteger("start")));
    auto tl=llvm::dyn_cast<TimelineOp>(c.timeline);
    if(!n.mirroredJoin || n.inputs.size()!=1 || !n.in.empty() || n.out.size()!=1 ||
       n.fifoPanelRows || n.outputs.size()!=1 || n.outputs[0].dtype!="bf16" ||
       n.inputs[0].shape.size()!=2 || n.inputs[0].shape[0]!=word ||
       c.ops.size()!=7 || !tl || tl.getName()!=n.name ||
       !sources.emplace(c.id,&c).second)return;
  }
  // Do not remove a mirrored capture needed by another op, a drain or
  // the public exports. Check indirect SSA views as well as direct edges.
  for(I id=0;id<I(planner.nodes.size());++id)
    for(auto &v:planner.nodes[id].inputs)
      for(auto k:v.refs.producers())if(sources.count(k.first))users[k.first].insert(id);
  for(auto &v:finals)for(auto k:v.refs.producers())if(sources.count(k.first))return;

  // This trial starts from the already packed schedule. Roll back all
  // node attributes on a miss, including those of the paired frames.
  std::map<Op,mlir::DictionaryAttr> saved;
  auto rollback=llvm::make_scope_exit([&]{for(auto &[op,a]:saved)op->setAttrs(a);});
  auto keep=[&](Op op){saved.emplace(op,op->getAttrDictionary());};
  std::vector<Op> erase;
  auto trial=groups;
  struct Feed { I id,start,end,target; Op timeline,fifo; I rows; };
  std::vector<Feed> feeds;
  ResourceCalendar calendar;
  const I anchor=s.cursor+word+latency+physicalStreamFlight();
  I finish=floor,drain=0;
  for(auto &g:trial) {
    auto &first=jobs[g.first];
    const I rows=integer(first.issue,"resident_count");
    auto raw=first.issue->getAttrOfType<mlir::DenseI32ArrayAttr>("ftlpu.column_program").asArrayRef();
    auto encoded=ftlpu::decode_vxm_candidate(std::vector<uint32_t>(raw.begin(),raw.end())).first;
    auto &program=*encoded.runs.front().command.columns;
    std::vector<Op> ops;
    const I base=feeds.size();
    // Recovery latency is paid between commands. A forwarded operand has
    // no local MEM launch, so the first legal sample is issue_min - 1.
    I advance=0;
    const auto &operands=planner.nodes[first.id].inputs;
    if(operands.empty())return;
    const auto &inputs=operands.front().refs;
    if(!inputs.empty() && sources.count(inputs.front().node)) {
      advance=latency;
      for(auto &c:program.columns)if(c.active)advance=std::min<I>(advance,I(c.issue)-3);
      if(advance<0 || advance>=g.end-g.at)return;
    }
    std::set<I> sides;
    for(I j=g.first;j<g.last;++j) {
      auto &job=jobs[j];
      const auto &args=planner.nodes[job.id].inputs;
      auto src=sources.find(args.empty() || args[0].refs.empty()?-1:args[0].refs.front().node);
      const auto *capture=src==sources.end()?nullptr:src->second;
      I sample=-1;
      if(capture) {
        const I id=capture->id;
        if(id!=captures.at(feeds.size()).id || users[id]!=std::set<I>{job.id} ||
           rows<1 || rows>word || planner.nodes[id].outputs[0].shape!=V{rows,word})return;
        for(auto &arg:args)
          if(arg.dtype!="bf16" || !arg.refs.isWholeProducer({id,0,0},rows*word))return;
        auto fifo=llvm::dyn_cast<SxmOp>(capture->ops.front());
        if(!fifo || fifo.getOpcode()!="transpose" || fifo.getSourceStreams().size()!=2 ||
           fifo.getDestinationStreams().size()!=2)return;
        const I side=fifo.getHemisphere();
        if(side<0 || side>1 || !sides.insert(side).second)return;
        if(rows!=word && (side!=0 || sources.size()!=1))return;
        // E and W supply groups 0..7 and 8..15 respectively. Use two
        // parity sets of ports so the next transpose can accept input
        // during the previous train's return flight. Both bytes of each
        // sample come from the same data path.
        // Distinct inward SR pairs. The narrow tail may continue across
        // the bridge, so charge its unused suffix on both fabrics as well.
        const I phase=(base/2)%2;
        const I pair=side?14+phase:(rows==word?4+phase:6);
        const I feed=16+4*phase+2*side;
        for(auto &col:program.columns)if(col.active)
          for(auto *in:{&col.lhs,&col.rhs})if(in->source==Src::Stream && in->index==j-g.first) {
            if(in->format!=ftlpu::rtl::Format::Bf16 || (sample>=0 && sample+1!=col.issue))return;
            sample=I(col.issue)-1;
            in->index=pair;
          }
        if(sample<0 || sample>=latency)return;
        const I fire=anchor+sample-advance-latency-*hop;
        const I shift=fire-integer(fifo,"cycle");
        auto port=[](mlir::ArrayAttr ids, I b) {
          return llvm::cast<mlir::IntegerAttr>(ids[b]).getInt();
        };
        I start=fire;
        keep(fifo);
        s.set(fifo,"cycle",fire);
        ops.push_back(fifo);
        for(I b=0;b<2;++b) {
          auto rd=llvm::dyn_cast<MemTransferOp>(capture->ops[1+b]);
          if(!rd || rd.getOpcode()!="read" || rd.getHemisphere()!=side ||
             rd.getRepeatCount()!=word || rd.getPackedStream()!=16+2*side+b ||
             port(fifo.getSourceStreams(),b)!=rd.getPackedStream() || rd.getAddressBinding().has_value() ||
             integer(rd,"repeat_interval")!=1 || integer(rd,"wave_count")!=1 ||
             integer(rd,"group_count")!=1 || integer(rd,"address_stride")!=1 ||
             integer(rd,"cycle")+shift+s.target.transport_latency(E::Mem,E::SxmInput,D::East,rd.getSlice()).value()!=fire)
            return;
          keep(rd);
          s.set(rd,"packed_stream",feed+b);
          s.set(rd,"cycle",integer(rd,"cycle")+shift);
          start=std::min(start,integer(rd,"cycle"));
          ops.push_back(rd);
          for(I h=0;h<2;++h) {
            auto wr=llvm::dyn_cast<MemTransferOp>(capture->ops[3+2*h+b]);
            if(!wr || wr.getOpcode()!=(h==side?"write_tap":"write") ||
               wr.getHemisphere()!=h || wr.getRepeatCount()!=rows ||
               wr.getPackedStream()+(h==side?0:32)!=port(fifo.getDestinationStreams(),b) ||
               wr.getAddressBinding().has_value() || integer(wr,"repeat_interval")!=1 ||
               integer(wr,"address_stride")!=1 || integer(wr,"group_count")!=1 ||
               integer(wr,"wave_count")!=1)return;
            erase.push_back(wr);
          }
        }
        fifo->setAttr("source_streams",s.attr(s.array({feed,feed+1})));
        fifo->setAttr("destination_streams",s.attr(s.array({32+2*pair,33+2*pair})));
        feeds.push_back({id,start,fire+latency+word+sl-1+physicalStreamFlight(),job.id,capture->timeline,fifo.getOperation(),rows});
        sources.erase(src);
      } else if(g.last!=g.first+1)return;
      std::set<I> removed;
      for(auto op:job.members) {
        if(op==job.issue && op!=first.issue)continue;
        if(capture && op!=job.issue) {
          auto m=llvm::cast<MemTransferOp>(op);
          if(m.getOpcode()=="read") {
            const I b=m.getPackedStream()-32-2*(j-g.first);
            if(b<0 || b>1 || !removed.insert(b).second || m.getHemisphere() ||
               m.getAddressBinding().has_value() ||
               m.getRepeatCount()!=rows || integer(m,"address_stride")!=1 ||
               integer(m,"repeat_interval")!=1 || integer(m,"wave_count")!=1 ||
               integer(m,"group_count")!=1 ||
               integer(m,"cycle")+s.target.transport_latency(E::Mem,E::VxmInput,D::West,m.getSlice()).value()!=g.at+sample)
              return;
            for(auto key:{"address","slice","bank"})
              if(integer(m,key)!=integer(capture->ops[3+b],key))return;
            erase.push_back(op);
            continue;
          }
          if(m.getOpcode()!="write" || integer(m,"cycle")-g.at<sample+rows-1 ||
             m.getPackedStream()>=16 || m.getRepeatCount()!=1)return;
        }
        keep(op);
        s.set(op,"cycle",integer(op,"cycle")+anchor-g.at-(op==first.issue?0:advance));
        ops.push_back(op);
      }
      if(capture && removed.size()!=2)return;
    }
    if(base<I(feeds.size())) {
      try {
        for(auto &c:program.columns)if(c.active)c.issue-=advance;
        ftlpu::validate_vxm_columns(program,rows,1);
        if(I(ftlpu::vxm_column_last_result(program,rows,1))+sl+1>g.end-g.at-advance)return;
        s.set(first.issue,"frame_interval",g.end-g.at-advance);
        auto image=ftlpu::encode_vxm_candidate(encoded);
        first.issue->setAttr("ftlpu.column_program",s.b.getDenseI32ArrayAttr(llvm::ArrayRef<int32_t>(
          reinterpret_cast<const int32_t*>(image.data()),image.size())));
      } catch(const std::invalid_argument &){return;}
    }
    // Only the read and the FIFO may run ahead of the preceding frame.
    // Account for both endpoints, every superlane, refill, and SR flight.
    const bool local=base<I(feeds.size()) && rows==word;
    auto region=describePhysicalRegion(ops,false,/*knownPlanarRoutes=*/false,false,
                                      /*exactRows=*/true,/*directToVxm=*/local);
    if(region.empty() || !region.fenceReason.empty() || region.end!=anchor+g.end-g.at-advance)return;
    region.closed=true;
    std::string reason;
    const I delta=calendar.place(region,std::max(floor,finish+region.first-anchor),reason);
    if(delta>=0)return;
    calendar.commit(region,delta);
    for(auto op:ops)s.set(op,"cycle",integer(op,"cycle")+delta);
    for(I k=base;k<I(feeds.size());++k) {
      auto &f=feeds[k];
      f.start+=delta;
      f.end+=delta;
      drain=std::max(drain,f.end);
    }
    finish=region.end+delta;
    g.at=anchor+delta;
    g.end=finish;
    g.reason=std::move(reason);
  }
  if(!sources.empty() || finish>=end || drain>finish)return;
  for(auto &f:feeds) {
    reductionFifoRows.emplace(f.fifo,f.rows);
    s.set(f.timeline,"start",f.start);
    s.set(f.timeline,"end",f.end);
    auto &r=*regions.at(f.id);
    r["start"]=f.start;
    r["end"]=f.end;
    r["advanced_by"]=*r.getInteger("serial_start")-f.start;
    r["limiting_resource"]="vxm.sample";
    r["fifo_reduction_consumer"]=f.target;
    auto &node=*nodes.at(f.id);
    node["nominal_start"]=f.start;
    node["nominal_end"]=f.end;
    node["fifo_reduction_consumer"]=f.target;
  }
  saved.clear();
  remove.insert(remove.end(),erase.begin(),erase.end());
  groups=std::move(trial);
  end=finish;
}
#endif
