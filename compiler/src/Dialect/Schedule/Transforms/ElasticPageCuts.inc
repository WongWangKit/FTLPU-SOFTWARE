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
  const I rows=s.target.throughput().mxm_rows;
  const I lead=WS::computeOffset(rows);
  if(rows%2 || ftlpu::rtl::Config::accumulator_banks!=2 || !(ftlpu::rtl::Config::read_to_write%2))return;
  const I reuse=lead+1+rows+1-WS::loadOffset-ftlpu::rtl::Config::dequant_stages;
  const I step=std::max<I>(rows,2*((reuse+3)/4));
  std::map<I,Op> cuts;
  std::map<I,std::vector<Op>> waves;
  std::vector<Op> packets;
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
      if(!op.hasAttr("ftlpu.column_program") || integer(&op,"frames")!=1)return;
      packets.push_back(&op);
    } else if(!llvm::isa<fc::schedule::BindingOp,fc::schedule::MemTransferOp>(op))return;
  }
  if(cuts.size()<2 || waves.empty() || packets.empty())return;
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
        // No retained panel. Preserve this whole epoch boundary.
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
      I limit=stop-integer(line,"start")+rows;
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
      if(a<end)return;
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
#endif
}

#include "HeadPageCuts.inc"
