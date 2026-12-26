// A projection page uses a fixed WS train. Refit only complete, direct
// FIFO domains, never the individual read runs of a split rotary head.
// The entry and exit of the page remain hardware rendezvous.
struct PanelFit {
  I end=0;
  std::map<Op,I> delta;
  std::map<Op,I> lines;
};
std::map<std::string,I> panelIds;
if(rotary && mixed)
  for(I i=0;i<I(planner.nodes.size());++i) {
    const auto &node=planner.nodes[i];
    if(node.gatheredFifo && node.mirroredJoin && node.in.empty() &&
       node.activationWindow>=0 && !node.deviceTaskDrain && !node.drainedFifoTile)
      panelIds[node.name]=i;
  }

auto fitPanelCaptures=[&](const Epoch &page,I cut,const std::vector<Op> &returns,
                          I delay)->std::optional<PanelFit> {
  using Mem=fc::schedule::MemTransferOp;
  using Line=fc::schedule::TimelineOp;
  const I sl=s.target.throughput().tile_rows;
  const I guard=std::max<I>(flight,sl-1+physicalIcuRefill());
  const I duration=ftlpu::sxm_fifo::first_output_cycle(rows,sl)+rows+sl-1;
  const I reverse=s.target.streams().streams_per_direction;
  if(!rotary || !mixed || reverse!=32 || page.fifos.empty() || cut>=firstDrain ||
     page.tiles.empty() || page.stop>=cut)return {};
  struct Panel {
    Op op,line;
    I side,pair,start,end,id;
    std::vector<Op> mem;
  };
  std::vector<Panel> panels;
  std::set<Op> members;
  std::set<I> lanes;
  for(Op op:page.fifos) {
    const I side=integer(op,"hemisphere");
    auto src=op->getAttrOfType<mlir::ArrayAttr>("source_streams");
    if(!src || src.size()!=2 || side<0 || side>1)return {};
    const I pair=llvm::cast<mlir::IntegerAttr>(src[0]).getInt();
    if((pair!=14 && pair!=22) || src!=s.b.getI64ArrayAttr({pair,pair+1}) ||
       op->getAttr("destination_streams")!=s.b.getI64ArrayAttr({reverse+pair,reverse+pair+1}))
      return {};
    lanes.insert(pair);
    lanes.insert(pair+1);
    Panel panel{op,nullptr,side,pair,0,0,-1,{}};
    I beats[3][2]={};
    Op next=op->getNextNode();
    while(next && llvm::isa<Mem>(next)) {
      auto m=llvm::cast<Mem>(next);
      I wire=m.getPackedStream(),byte=wire%reverse-pair;
      const bool tap=m.getOpcode()=="write_tap",read=m.getOpcode()=="read";
      if(byte<0 || byte>1 || (!tap && !read && m.getOpcode()!="write") ||
         I(m.getHemisphere())!=(read || tap?side:1-side) || tap!=(wire>=reverse) ||
         m.getRepeatInterval()!=1 || integer(next,"group_count")!=1 ||
         integer(next,"wave_count")!=1 || next->hasAttr("delay3") ||
         next->hasAttr("address_binding") || next->hasAttr("runtime_prefetch") ||
         dynamicPageSlices.count(m.getSlice()) || !members.insert(next).second)return {};
      beats[read?0:tap?1:2][byte]+=I(m.getRepeatCount());
      panel.mem.push_back(next);
      next=next->getNextNode();
    }
    if(!next || !llvm::isa<Line>(next) || beats[1][0]<=0 || beats[1][0]>rows)return {};
    for(I b=0;b<2;++b)
      if(beats[0][b]!=rows || beats[1][b]!=beats[1][0] || beats[2][b]!=beats[1][0])return {};
    auto ix=panelIds.find(llvm::cast<Line>(next).getName().str());
    if(ix==panelIds.end())return {};
    panel.line=next;panel.id=ix->second;
    panel.start=integer(next,"start");panel.end=integer(next,"end");
    if(panel.start<page.stop || panel.end>cut || at(op)<panel.start ||
       at(op)+duration>panel.end)return {};
    for(Op m:panel.mem)
      if(at(m)<panel.start || at(m)+integer(m,"repeat_count")>panel.end)return {};
    panels.push_back(std::move(panel));
  }

  // The new launch is a rigid translation on the original SR pair.
  // Refuse any fixed traffic on either direction of that pair.
  for(Op op:page.tiles) {
    if(op->hasAttr("weight_format") || backend(op)=="direct_out")return {};
    for(auto key:{"activation_stream","weight_stream"})
      for(I b=0;b<2;++b)if(lanes.count((integer(op,key)+b)%reverse))return {};
    if(auto params=op->getAttrOfType<mlir::DenseI32ArrayAttr>("parameter_streams"))
      for(I id:params.asArrayRef())if(lanes.count(id%reverse))return {};
  }
  struct Touch {
    I side,slice,bank,start,end,lo,hi,shift;
    bool read,carried;
  };
  auto access=[&](Op op,I shift,bool carried) {
    auto m=llvm::cast<Mem>(op);
    const I count=m.getRepeatCount(),waves=integer(op,"wave_count"),groups=integer(op,"group_count");
    const I end=at(op)+(count-1)*I(m.getRepeatInterval())+1+
      (waves-1)*integer(op,"wave_interval")+(groups-1)*integer(op,"group_interval");
    // Compare in the FIFO's local time domain. At superlane j an
    // ordinary macro is shifted by j, a delay3 macro by 3*j. The
    // latter can finish 2*(sl-1) later, never earlier than SL0.
    const I skew=op->hasAttr("delay3")?2*(sl-1):0;
    I lo=0,hi=s.target.memory().sram_depth_rows-1;
    if(groups==1 && waves==1 && !op->hasAttr("address_binding") && !op->hasAttr("outer_group_size")) {
      lo=integer(op,"address");
      hi=lo+(count-1)*integer(op,"address_stride");
      if(hi<lo)std::swap(lo,hi);
    }
    return Touch{I(m.getHemisphere()),I(m.getSlice()),integer(op,"bank"),
                 at(op)+shift,end+shift+skew,lo,hi,shift,m.getOpcode()=="read",carried};
  };
  std::vector<Touch> fixed;
  for(Op op:page.mem)if(!members.count(op)) {
    if(lanes.count(llvm::cast<Mem>(op).getPackedStream()%reverse))return {};
    fixed.push_back(access(op,0,false));
  }
  for(Op op:returns) {
    if(lanes.count(llvm::cast<Mem>(op).getPackedStream()%reverse))return {};
    fixed.push_back(access(op,delay,true));
  }
  llvm::sort(panels,[&](const Panel &a,const Panel &b){return at(a.op)<at(b.op);});
  PanelFit fit;
  for(auto &panel:panels) {
    I delta=returns.empty()?std::min<I>(0,page.stop+guard-panel.start):0;
    for(auto &older:panels) {
      if(&older==&panel)break;
      const I d=fit.delta.at(older.op);
      if(older.side==panel.side) {
        // Different input matrices can overlap on one FIFO only after
        // the older input has finished. Keep both return legs distinct.
        const I extra=older.pair==panel.pair?2*guard:guard;
        delta=std::max(delta,at(older.op)+d+rows+extra-at(panel.op));
      } else if(older.pair==panel.pair)
        delta=std::max(delta,older.end+d+guard-panel.start);
    }
    const bool keepFirst=returns.empty() && fit.lines.empty();
    for(;;) {
      const I prior=delta;
      for(Op op:panel.mem) {
        auto m=access(op,0,false);
        for(const auto &x:fixed) {
          // Independent banks have separate command relays. SR
          // exclusion was checked above in both directions.
          if(m.side!=x.side || m.slice!=x.slice || m.bank!=x.bank)continue;
          const bool alias=m.lo<=x.hi && x.lo<=m.hi && (!m.read || !x.read);
          const I refill=physicalIcuRefill();
          if(alias) {
            if(x.carried || x.end-x.shift<=m.start)delta=std::max(delta,x.end+guard-m.start);
            else if(m.end>x.start-x.shift || m.end+delta+guard>x.start)return {};
          } else if(m.start+delta<x.end+refill && x.start<m.end+delta+refill)
            delta=std::max(delta,x.end+refill-m.start);
        }
      }
      // An unchanged leading train has exactly its original physical
      // neighbours. A later member may still fit in the return leg.
      if(delta>0 && keepFirst){delta=0;break;}
      if(delta>0 && returns.empty())return {};
      if(panel.end+delta+guard>cut)return {};
      if(delta==prior)break;
    }
    fit.end=std::max(fit.end,panel.end+delta+guard);
    fit.lines.emplace(panel.line,panel.id);
    fit.delta[panel.op]=fit.delta[panel.line]=delta;
    for(Op op:panel.mem) {
      fit.delta[op]=delta;
      fixed.push_back(access(op,delta,false));
    }
  }
  return fit;
};

// Refit late members before trying a carry so a late transpose cannot
// pin an otherwise completed WS train to the old rendezvous.
std::set<I> repacked;
for(size_t i=1;i<pages.size() && mixed && rotary;++i) {
  auto &page=pages[i-1];
  const I cut=pages[i].begin;
  if(cut>=firstDrain || page.fifos.empty() || page.tiles.empty())continue;
  I tail=0;
  for(Op op:page.tiles)tail=std::max(tail,compute(op));
  if(page.fifoEnd<=tail+fc::matmul::backend_offset())continue;
  auto fit=fitPanelCaptures(page,cut,{},0);
  if(!fit || fit->end>=page.fifoEnd)continue;
  for(auto [op,delta]:fit->delta)if(delta) {
    auto line=fit->lines.find(op);
    if(line==fit->lines.end())s.set(op,"cycle",at(op)+delta);
    else {
      delayedNodes[line->second]+=delta;
      s.set(op,"start",integer(op,"start")+delta);
      s.set(op,"end",integer(op,"end")+delta);
    }
  }
  page.fifoEnd=fit->end;
  repacked.insert(cut);
}
