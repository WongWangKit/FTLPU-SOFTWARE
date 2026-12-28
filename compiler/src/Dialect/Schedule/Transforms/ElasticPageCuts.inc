// The elastic target stops the local clock between two adjacent issue
// edges. No compute instruction is allowed to advance during the wait.
// Preserve the proven load/compute association on every unit. A cut is
// admitted only for a closed chain of resident weight-buffer handoffs.
void compactResidentPageCuts() {
#ifdef FTLPU_EXPERIMENTAL_PAGE_HOLD
  using WS=fc::target::NativeProjectionTiming;
  using Op=mlir::Operation*;
  if(!planner.pipelinedColumns || !planner.independentHalfScales ||
     !weightPingPong || !graphScheduleEnabled || !graphScheduleBoundary.empty() ||
     !WS::fits(s.target) || s.target.throughput().mxm_weight_buffers!=2)return;
  const I width=s.target.throughput().mxm_rows;
  const I rows=planner.directColumnRows ? planner.columnRows() : width;
  const bool traceLong=rows>width && std::getenv("FTLPU_GRAPH_PROGRESS");
  auto rejected=[&](int line) {
    if(traceLong)llvm::errs()<<"long page fallback "<<line<<"\n";
  };
  if(rows!=width && !WS::supportsLongSweep(s.target,rows))return;
  // The opening load shifts K columns. The retained buffer and the two
  // adjacent compute trains must cover the full M-token span instead.
  const I lead=WS::computeOffset(width);
  if(rows%2 || ftlpu::rtl::Config::accumulator_banks!=2 || !(ftlpu::rtl::Config::read_to_write%2))return;
  const I reuse=lead+1+rows+1-WS::loadOffset-ftlpu::rtl::Config::dequant_stages;
  const I step=std::max<I>(rows,2*((reuse+3)/4));
  std::map<I,Op> cuts;
  std::map<I,std::vector<Op>> waves;
  std::vector<Op> packets;
  std::vector<Op> transfers;
  auto at=[](Op op){return integer(op,"cycle");};
  for(auto &op:s.function.front()) {
    if(auto line=llvm::dyn_cast<fc::schedule::TimelineOp>(op)) {
      if(line.getName().starts_with("c2c.window.binding:")) {
        if(!cuts.emplace(integer(&op,"end"),&op).second)return;
      } else if(line.getName().contains("drain."))return;
    } else if(llvm::isa<fc::schedule::NativeW8TileOp>(op)) {
      if(integer(&op,"tokens")!=rows || op.hasAttr("second_scale_at"))return;
      waves[at(&op)+integer(&op,"compute_offset")].push_back(&op);
    } else if(llvm::isa<fc::schedule::NativeVxmFramesOp>(op)) {
      if(!op.hasAttr("ftlpu.column_program") || integer(&op,"frames")!=1)return rejected(__LINE__);
      packets.push_back(&op);
    } else if(llvm::isa<fc::schedule::MemTransferOp>(op)) {
      if(rows>width)transfers.push_back(&op);
    } else if(!llvm::isa<fc::schedule::BindingOp>(op))return;
  }
  if(cuts.size()<2 || waves.empty() || packets.empty())return;
  // A column packet in the *new* epoch moves with the entire epoch. Only
  // accept a closed BF16 pair of inputs and one BF16 output. Check the
  // actual serialized sample edges, not the name of the graph operation.
  const auto newColumn=[&](Op packet,const std::map<I,Op> &ports,
                           I stop,I cut,I ready)->bool {
#ifdef FTLPU_EXPERIMENTAL_VXM_COLUMNS
    using E=fc::target::StreamEndpoint;
    using D=fc::target::StreamDirection;
    using F=ftlpu::rtl::Format;
    const I sl=s.target.throughput().tile_rows;
    if(!packet || ports.size()!=6 || at(packet)<=ready || ready<stop ||
       integer(packet,"resident_count")!=rows || integer(packet,"resident_interval")!=1)
      return false;
    auto data=packet->getAttrOfType<mlir::DenseI32ArrayAttr>("ftlpu.column_program");
    if(!data)return false;
    auto words=data.asArrayRef();
    auto program=ftlpu::decode_vxm_program_image({words.begin(),words.end()});
    if(program.first.runs.size()!=1 || program.second!=1)return false;
    const auto &run=program.first.runs.front();
    if(!run.command.columns || run.start || run.per_token ||
       run.command.resident.count!=rows || run.command.resident.interval!=1)return false;
    std::map<I,I> samples;
    I emits=0;
    for(const auto &c:run.command.columns->columns)if(c.active) {
      if(c.emit && (++emits!=1 || c.output!=F::Bf16 || c.output_pair!=0))return false;
      for(auto *a:{&c.lhs,&c.rhs})if(a->source==ftlpu::VxmColumnSource::Stream) {
        if(a->format!=F::Bf16 || a->delay || !c.issue)return false;
        auto it=samples.emplace(a->index,c.issue-1).first;
        if(it->second!=I(c.issue)-1)return false;
      }
    }
    if(emits!=1 || samples.size()!=2)return false;
    const I base=samples.begin()->first;
    if((base!=0 && base!=8) || samples.rbegin()->first!=base+1)return false;
    const I result=ftlpu::vxm_column_last_result(*run.command.columns,1,1);
    const I finish=at(packet)+integer(packet,"frame_interval");
    const auto following=cuts.upper_bound(stop);
    if(following==cuts.end() || at(packet)+result+rows+sl>finish ||
       finish+physicalStreamFlight()>following->first)return false;
    for(I k=0;k<3;++k) {
      const bool read=k!=2;
      Op low=nullptr;
      for(I byte=0;byte<2;++byte) {
        const I sr=(read?32+2*(base+k):0)+byte;
        auto it=ports.find(sr);
        if(it==ports.end())return false;
        Op p=it->second;
        auto m=llvm::cast<fc::schedule::MemTransferOp>(p);
        const I slice=m.getSlice(), side=m.getHemisphere();
        if(side!=(read?base/8:1) || m.getOpcode()!=(read?"read":"write") ||
           weightSlotSlices.count(slice) || dynamicPageSlices.count(slice))return false;
        if(!byte)low=p;
        else if(integer(low,"slice")+1!=slice || integer(low,"bank")!=integer(p,"bank") ||
                integer(low,"address")!=integer(p,"address"))return false;
        auto hop=read?s.target.transport_latency(E::Mem,E::VxmInput,D::West,slice):
                      s.target.transport_latency(E::VxmResult,E::Mem,D::East,slice);
        if(!hop || at(p)!=at(packet)+(read?samples.at(base+k)-I(*hop):result+I(*hop)))
          return false;
        if(!read)continue;
        // Trace the most recent writer to the entire view. Only a full
        // contiguous MXM result already drained before the moved stop is
        // eligible. No assumption about the old distance between pages.
        const I addr=integer(p,"address");
        Op producer=nullptr;
        for(Op q:transfers) {
          if(at(q)>=at(p) || integer(q,"hemisphere")!=side || integer(q,"slice")!=slice ||
             integer(q,"bank")!=integer(p,"bank"))continue;
          auto prev=llvm::cast<fc::schedule::MemTransferOp>(q);
          if(prev.getOpcode()=="read")continue;
          if(integer(q,"address_stride")!=1 || integer(q,"group_count")!=1 ||
             integer(q,"wave_count")!=1)return false;
          const I start=integer(q,"address");
          if(start<addr+rows && start+I(prev.getRepeatCount())>addr &&
             (!producer || at(producer)<at(q)))producer=q;
        }
        if(!producer || integer(producer,"address")!=addr ||
           integer(producer,"repeat_count")!=rows || integer(producer,"repeat_interval")!=1 ||
           at(producer)+rows+3*(sl-1)+physicalStreamFlight()>cut)return false;
        const I source=integer(producer,"packed_stream")-byte;
        if((source!=40 && source!=44) ||
           llvm::cast<fc::schedule::MemTransferOp>(producer).getOpcode()!="write")return false;
      }
    }
    return true;
#else
    return false;
#endif
  };
  // For a long sweep the last activation is already in flight when the
  // following parameter is needed. HOLD freezes its MEM, SR and MXM clocks
  // together. Move the *whole* next epoch, including its rendezvous, only
  // when the old weight and parameter traffic has drained and the next
  // Load addresses the idle buffer. Do not move a Compute relative to its
  // own Load or let a vector instruction straddle a newly selected stop.
  const auto longAdvance=[&](I stop,auto next)->I {
    if(stop==cuts.begin()->first || rows<=width || rows<=lead+1 ||
       step!=rows || !planner.columnPipeline ||
       !planner.splitMxmResults || !planner.directColumnRows)return 0;
    const auto before=std::prev(next);
    const I prior=before->first, head=next->first, advance=head-prior-rows;
    const I oldStop=std::prev(cuts.find(stop))->first, cut=stop-advance;
    const I flight=physicalStreamFlight(), skew=3*(s.target.throughput().tile_rows-1);
    if(advance<=0 || prior<=oldStop || cut<=prior+flight+skew ||
       before->second.size()!=next->second.size())return 0;
    std::map<I,Op> previous;
    std::set<std::pair<I,I>> expected;
    for(Op p:before->second) {
      const I unit=integer(p,"unit_id");
      if(at(p)<oldStop || p->hasAttr("weight_format") ||
         p->getAttrOfType<mlir::StringAttr>("backend").getValue()!="acc_store" ||
         integer(p,"activation_stream")!=30 || !previous.emplace(unit,p).second)return 0;
      for(I b=0;b<2;++b)expected.emplace(unit/2,30+b);
    }
    for(Op p:next->second) {
      const auto found=previous.find(integer(p,"unit_id"));
      if(found==previous.end() || at(p)<stop || p->hasAttr("weight_format"))return 0;
      const auto mode=p->getAttrOfType<mlir::StringAttr>("backend").getValue();
      Op last=found->second;
      if((mode!="acc_store" && mode!="acc_out") || integer(p,"activation_stream")!=30 ||
         integer(p,"accumulator_row")!=integer(last,"accumulator_row") ||
         p->getAttr("buffer")==last->getAttr("buffer") ||
         integer(p,"compute_offset")<lead || integer(p,"compute_offset")>lead+1 ||
         integer(p,"load_offset")!=WS::loadOffset)return 0;
      previous.erase(found);
    }
    Op column=nullptr;
    std::map<I,Op> columnPorts;
    I ready=head;
    for(Op p:packets)if(at(p)>=oldStop && at(p)<head+flight+skew) {
      if(at(p)<stop) {
        if(at(p)+integer(p,"frame_interval")+flight>cut)return 0;
      } else {
        if(column)return 0;
        column=p;
      }
    }

    // Only the last activation train can cross this edge. Its last byte
    // arrives at prior+M-1 and the next one at prior+M, on every SL.
    // Exclude overlapping scale/IW reads even on another bank of the
    // same slice. The complete MEM macro calendar is checked below.
    auto oldInputs=expected, newInputs=expected;
    std::set<std::pair<I,I>> oldSlices,loadSlices;
    for(Op p:transfers) {
      const I t=at(p);
      if(t<oldStop || t>=head+flight+skew)continue;
      if(integer(p,"group_count")!=1 || integer(p,"wave_count")!=1)return 0;
      auto m=llvm::cast<fc::schedule::MemTransferOp>(p);
      const I count=m.getRepeatCount(), period=m.getRepeatInterval();
      const I side=m.getHemisphere(), slice=m.getSlice(), sr=m.getPackedStream();
      const bool old=t<stop;
      if(old && t+(count-1)*period+1+flight+skew<=cut)continue;
      const auto delay=p->getAttrOfType<mlir::BoolAttr>("delay3");
      if(!old && column && (!delay || !delay.getValue())) {
        if(count!=rows || period!=1 || integer(p,"address_stride")!=1 ||
           p->hasAttr("weight_page") || p->hasAttr("address_binding") ||
           !columnPorts.emplace(sr,p).second)return 0;
        loadSlices.emplace(side,slice);
        continue;
      }
      if(!delay || !delay.getValue() || m.getOpcode()!="read")return 0;
      if(sr==30 || sr==31) {
        if(t+WS::hop(slice)!=(old?prior:head) || count!=rows || period!=1 ||
           integer(p,"address_stride")!=1 || p->hasAttr("address_binding") ||
           !(old?oldInputs:newInputs).erase({side,sr}))return 0;
        if(old)oldSlices.emplace(side,slice);
      } else {
        const bool scale=(sr==28 || sr==29) && p->hasAttr("graph_scale_home") && count==1;
        const bool weight=(sr==24 || sr==26) && p->hasAttr("address_binding") &&
            p->hasAttr("weight_page") && count*period==width;
        if(old || (!scale && !weight))return 0;
        if(weight)ready=std::min(ready,t);
        loadSlices.emplace(side,slice);
      }
    }
    if((column && !newColumn(column,columnPorts,stop,cut,ready)) ||
       !oldInputs.empty() || !newInputs.empty() ||
       llvm::any_of(oldSlices,[&](auto key){return loadSlices.count(key);}))return 0;
    return advance;
  };
  std::map<I,I> delta;
  I total=0;
  for(auto [stop,line]:cuts) {
    auto it=waves.lower_bound(stop);
    if(it==waves.end())return;
    if(it==waves.begin()) {
      if(!delta.empty() || stop<1 || it->first-stop<lead)return;
      total=stop-1;
    } else {
      const I gap=it->first-std::prev(it)->first;
      if(it->first-stop==WS::launch+lead+1 || it->first-stop==WS::launch+lead) {
        // No retained panel. The single-tile path keeps its old boundary.
        total+=longAdvance(stop,it);
        delta[stop]=total;
        continue;
      }
      if(it->first-stop<WS::launch || it->first-stop>WS::launch+lead+1-step ||
         gap<step)return;
      I advance=gap-step;
      for(Op tile:it->second) {
        if(at(tile)>=stop || integer(tile,"compute_offset")<lead)return;
        advance=std::min(advance,integer(tile,"compute_offset")-lead);
      }
      // Bound each cut independently. A second sweep can finish inside
      // the ideal compression interval. Preserve its full flight without
      // discarding legal savings at this or any unrelated page.
      I limit=stop-integer(line,"start")+width;
      for(auto p:packets)if(at(p)<stop)
        limit=std::min(limit,stop-at(p)-integer(p,"frame_interval")-physicalStreamFlight());
      if(limit<0)return;
      if(advance>limit) {
#ifdef FTLPU_EXPERIMENTAL_VXM_COLUMNS
        if(ftlpu::kVxmColumnMaxDelay==0 && planner.columnPipeline && !planner.columnQK)
          advance=limit;
        else
#endif
          return;
      }
      total+=advance;
    }
    delta[stop]=total;
  }
  auto mapTick=[&](I t)->I {
    auto it=delta.upper_bound(t);
    return it==delta.begin()?t:t-std::prev(it)->second;
  };
  // Clock edges in an ingress gap disappear. Validate every real issue
  // before editing any op. MEM macro tails may cross the cut and resume
  // in place. Never move the leading edge past another issue on its bank.
  std::map<std::tuple<I,I,I>,std::vector<std::pair<I,I>>> ports;
  for(auto &op:s.function.front())if(op.hasAttr("cycle")) {
    auto t=at(&op);
    if(t<cuts.begin()->first)return;
    auto next=delta.upper_bound(t);
    if(next!=delta.end() && mapTick(t)>=mapTick(next->first) && !llvm::isa<fc::schedule::MemTransferOp>(op))return;
    if(auto m=llvm::dyn_cast<fc::schedule::MemTransferOp>(op)) {
      if(integer(&op,"group_count")!=1 || integer(&op,"wave_count")!=1)return;
      I end=mapTick(t)+(m.getRepeatCount()-1)*I(m.getRepeatInterval())+1;
      ports[std::make_tuple(integer(&op,"hemisphere"),integer(&op,"slice"),integer(&op,"bank"))].emplace_back(mapTick(t),end);
    }
  }
  for(auto &[port,spans]:ports) {
    llvm::sort(spans);
    I end=0;
    for(auto [a,b]:spans) {
      if(a<end)return rejected(__LINE__);
      end=b;
    }
  }
  for(auto &op:s.function.front()) {
    if(auto line=llvm::dyn_cast<fc::schedule::TimelineOp>(op)) {
      const I end=mapTick(integer(&op,"end"));
      const bool window=line.getName().starts_with("c2c.window.binding:");
      s.set(&op,"start",window?end-1:mapTick(integer(&op,"start")));
      s.set(&op,"end",end);
    } else if(op.hasAttr("cycle")) {
      const I t=at(&op);
      if(op.hasAttr("compute_offset"))
        s.set(&op,"compute_offset",mapTick(t+integer(&op,"compute_offset"))-mapTick(t));
      s.set(&op,"cycle",mapTick(t));
    }
  }
  for(auto records:{&nodeRanges,&physicalPlacements,&s.transportDomains})
    for(auto &r:*records)if(auto obj=r.getAsObject())
      for(auto field:{"start","serial_start","nominal_start","nominal_end","end"})
        if(auto t=obj->getInteger(field))(*obj)[field]=mapTick(*t);
  s.cursor=mapTick(s.cursor);
  if(traceLong)llvm::errs()<<"long page cuts "<<cuts.size()<<" advance "<<total<<"\n";
#endif
}

#include "LongAccumulatorCuts.inc"
#include "HeadPageCuts.inc"
