// Fold three narrow WS runs into the unused sibling slots. The middle
// accumulator survives across ordinary four-way projections, so no FP32
// partial sum is exported or reordered. This is a physical transformation:
// the order, activation, parameter and every byte of each logical panel
// come from the selected stream, including independent per-side scales.
void interleaveIndependentPanels() {
#if defined(FTLPU_EXPERIMENTAL_PAGE_HOLD) && defined(FTLPU_EXPERIMENTAL_VXM_FP32_IO)
  auto rejected=[](int where){if(std::getenv("FTLPU_GRAPH_PROGRESS"))llvm::errs()<<"mixed panel fallback "<<where<<"\n";};
  using WS=fc::target::NativeProjectionTiming;
  using Pack=::ftlpu::compiler::CompactWeightStripe;
  using Op=mlir::Operation *;
  using Mem=fc::schedule::MemTransferOp;
  using Tile=fc::schedule::NativeW8TileOp;
  using Line=fc::schedule::TimelineOp;
  using Port=std::tuple<I,I,I>;
  if(!planner.pipelinedColumns || !planner.independentHalfScales ||
     !weightPingPong || !graphScheduleEnabled || !graphScheduleBoundary.empty() ||
     terminalSumPackets.empty() || !WS::fits(s.target) ||
     s.target.throughput().mxms_per_hemisphere!=2 ||
     s.target.streams().streams_per_direction!=32 ||
     s.target.throughput().mxm_weight_buffers!=2)return rejected(__LINE__);
  const I word=s.target.throughput().mxm_rows,lead=WS::computeOffset(word);
  const I tokens=planner.directColumnRows ? planner.columnRows() : word;
  const I guard=physicalStreamFlight(),skew=s.target.throughput().tile_rows-1;
  auto at=[](Op p){return integer(p,"cycle");};
  auto sr=[](Op p){return integer(p,"packed_stream");};
  auto side=[](Op p){return integer(p,"hemisphere");};
  auto slice=[](Op p){return integer(p,"slice");};
  auto addr=[](Op p){return integer(p,"address");};
  auto count=[](Op p){return integer(p,"repeat_count");};
  auto read=[](Op p){return p->getAttrOfType<mlir::StringAttr>("opcode").getValue()=="read";};
  auto backend=[](Op p){return p->getAttrOfType<mlir::StringAttr>("backend").getValue();};
  auto bit=[](Op p,llvm::StringRef n){return p->getAttrOfType<mlir::BoolAttr>(n).getValue();};
  struct Page {
    Op line=nullptr,bind=nullptr;
    mlir::DictionaryAttr home;
    I id=-1,stop=0,bank=-1,base=-1;
    std::vector<Op> reads;
  };
  struct Wave {
    I tick=0;
    std::map<I,Op> tiles;
    Page *page=nullptr;
    I panel=-1;
    std::vector<Op> weights,scales,x,writes;
  };
  std::map<I,Page> pages;
  std::map<I,Wave> waves;
  std::vector<Op> mem,frames;
  std::map<I,Page*> cuts;
  for(auto &op:s.function.front()) {
    if(auto b=llvm::dyn_cast<fc::schedule::BindingOp>(op)) {
      if(b.getAccess()=="input" && field(b.getPlacement(),"page_rows")) {
        Page &p=pages[b.getIndex()];
        p.id=b.getIndex();p.bind=&op;p.home=b.getPlacement();
        p.bank=field(p.home,"bank");p.base=field(p.home,"base_row");
      }
    } else if(auto line=llvm::dyn_cast<Line>(op)) {
      auto name=line.getName();
      if(name.contains("drain."))return rejected(__LINE__);
      if(!name.consume_front("c2c.window.binding:"))continue;
      I id;
      if(!name.consume_back(".page:0") || name.getAsInteger(10,id))return rejected(__LINE__);
      auto &p=pages[id];p.line=&op;p.stop=integer(&op,"end");
      if(p.stop-integer(&op,"start")!=1 || !cuts.emplace(p.stop,&p).second)return rejected(__LINE__);
    } else if(llvm::isa<Tile>(op)) {
      I tick=at(&op)+integer(&op,"compute_offset");
      auto &w=waves[tick];w.tick=tick;
      if(integer(&op,"tokens")!=tokens || op.hasAttr("second_scale_at") ||
         integer(&op,"accumulator_row")<tokens ||
         !w.tiles.emplace(integer(&op,"unit_id"),&op).second)return rejected(__LINE__);
    } else if(llvm::isa<Mem>(op)) {
      if(integer(&op,"group_count")!=1 || integer(&op,"wave_count")!=1)return rejected(__LINE__);
      mem.push_back(&op);
      if(op.hasAttr("address_binding"))pages[integer(&op,"address_binding")].reads.push_back(&op);
    } else if(llvm::isa<fc::schedule::NativeVxmFramesOp>(op)) {
      if(!op.hasAttr("ftlpu.column_program"))return rejected(__LINE__);
      frames.push_back(&op);
    } else return rejected(__LINE__);
  }
  if(waves.empty() || pages.size()!=cuts.size())return rejected(__LINE__);
  for(auto &[id,p]:pages)if(!p.bind || !p.line || p.id<0 || p.id>=I(inputs.size()) ||
      p.reads.empty() || field(p.home,"page_count")!=1)return rejected(__LINE__);
  // Each run is a pair of private chains on unit zero of each hemisphere.
  // Only the final run can have a single-sided suffix.
  std::vector<std::vector<Wave*>> groups;
  bool full=true;
  for(auto &[t,w]:waves) {
    if(w.tiles.size()==4) {full=true;continue;}
    if(full)groups.emplace_back();
    full=false;
    if(!w.tiles.count(0) || w.tiles.size()!=(w.tiles.count(2)?2:1))return rejected(__LINE__);
    auto cut=cuts.upper_bound(at(w.tiles.at(0)));
    if(cut==cuts.begin())return rejected(__LINE__);
    Page &p=*std::prev(cut)->second;
    if(field(p.home,"page_granularity")!=1 || text(p.home,"kind")!="w8a16_mxm_weight_striped" ||
       p.home.get("paired_w8_stripes") || p.bind->getNumOperands()!=1 ||
       p.bind->getNumResults()!=1 || !llvm::isa<mlir::BlockArgument>(p.bind->getOperand(0)))return rejected(__LINE__);
    const auto &input=inputs[p.id];
    if(input.shape.size()!=2 || input.shape[1]!=2*word || input.dtype!="i8" ||
       input.shape[0]%word || I(input.data.size())!=input.size() ||
       input.shape[0]!=8*field(p.home,"page_rows"))return rejected(__LINE__);
    w.page=&p;
    auto &v=groups.back();
    w.panel=(!v.empty() && v.back()->page==&p)?v.back()->panel+1:0;
    if((w.panel+1)*word>input.shape[0])return rejected(__LINE__);
    v.push_back(&w);
    for(auto [u,q]:w.tiles)if(integer(q,"compute_offset")!=lead ||
        integer(q,"activation_stream")!=30 || integer(q,"weight_stream")!=24 ||
        integer(q,"result_stream")!=44 || integer(q,"load_offset")!=1)return rejected(__LINE__);
  }
  if(groups.size()!=3 || full)return rejected(__LINE__);
  auto &a=groups[0],&b=groups[1],&c=groups[2];
  const I n=I(a.size()),m=I(b.size())-n;
  if(n<4 || n%4 || m<1 || m>=n/2 || I(c.size())!=n ||
     !c[m]->tiles.count(2) || c.back()->tiles.count(2))return rejected(__LINE__);
  const I step=a[1]->tick-a[0]->tick;
  if(step<tokens || step>std::max(tokens,lead) || word%8)return rejected(__LINE__);
  const I shift1=n*step,shift2=m*step;
  // The trailing page is retained in full. Its HOLD may carry an idle
  // gap even when both pages themselves have constant Compute strides.
  // Keep that gap in the suffix and move the HOLD by the removed prefix
  // only. The prefix moved to the W1 sibling must be wholly in page 0.
  const bool rectangular=tokens>word;
  const I tailGap=c[n/2]->tick-c.front()->tick-step*(n/2);
  if(tailGap<0 || (tailGap && !rectangular))return rejected(__LINE__);
  std::vector<Page*> dest{a.front()->page,a[n/2]->page,b[n/2]->page,b.front()->page,
                          b[n]->page,c.front()->page,c[n/2]->page};
  if(std::set<Page*>(dest.begin(),dest.end()).size()!=dest.size())return rejected(__LINE__);
  // Only combine separate projections. A compressed physical binding
  // must consist entirely of whole two-column source panels, without
  // retaining an unclaimed portion or discarding materialized weights.
  const I down=inputs[dest.front()->id].constant;
  const I paired=inputs[dest[4]->id].constant;
  if(down<0 || paired<0 || down==paired)return rejected(__LINE__);
  for(I j=0;j<I(dest.size());++j) {
    const auto &x=inputs[dest[j]->id];
    if(x.constant!=((j>=2 && j<=4)?paired:down) ||
       x.shape[0]!=word*(j==4?m:n/2) ||
       slices(dest[j]->home)!=slices(dest.front()->home))return rejected(__LINE__);
  }
  for(auto &v:groups) {
    for(I j=0;j<I(v.size());++j) {
      Wave &w=*v[j];
      if(w.tick!=v.front()->tick+j*step+((&v==&c && j>=n/2)?tailGap:0) ||
         w.page!=v[(j/(n/2))*(n/2)]->page || w.panel!=j%(n/2) ||
         (&v!=&c && w.tiles.size()!=2))return rejected(__LINE__);
      for(auto [u,q]:w.tiles) {
        const bool last=(j+1==I(v.size()) || !v[j+1]->tiles.count(u));
        if(backend(q)!=(j==0?"store":last?"acc_out":"acc_store") ||
           (j && !v[j-1]->tiles.count(u)) ||
           (last && bit(q,"bf16_output")!=(&v==&b)))return rejected(__LINE__);
      }
      // Match each operand by the consuming edge rather than block order.
      for(Op p:mem) {
        const I t=at(p),h=WS::hop(slice(p));
        if(t<w.tick-lead-WS::launch || t>w.tick+WS::resultOffset()+WS::launch)continue;
        if(!w.tiles.count(side(p)*2))continue;
        if(p->hasAttr("address_binding")) {
          if(integer(p,"address_binding")==w.page->id &&
             addr(p)==w.page->base+w.panel*word/8)w.weights.push_back(p);
        } else if(p->hasAttr("graph_scale_home") && t+h==w.tick-lead)w.scales.push_back(p);
        else if(read(p) && sr(p)>=30 && sr(p)<32 && t+h==w.tick)w.x.push_back(p);
        else if(!read(p) && sr(p)>=44 && sr(p)<48 &&
                backend(w.tiles.at(side(p)*2))=="acc_out" &&
                t==w.tick+WS::resultOffset()+WS::writeOffset(slice(p)))w.writes.push_back(p);
      }
      const size_t units=w.tiles.size();
      if(w.weights.size()!=8*units || w.scales.size()!=2*units || w.x.size()!=2*units)return rejected(__LINE__);
      std::set<std::pair<I,I>> scalePorts,activationPorts,weightPorts;
      for(Op p:w.scales)if(sr(p)<28 || sr(p)>29 || count(p)!=1 || !read(p) ||
          !p->hasAttr("delay3") || !scalePorts.emplace(side(p),sr(p)).second)return rejected(__LINE__);
      for(Op p:w.x)if(!p->hasAttr("delay3") || count(p)!=tokens || integer(p,"repeat_interval")!=1 ||
          integer(p,"address_stride")!=1 || !activationPorts.emplace(side(p),sr(p)).second)return rejected(__LINE__);
      for(Op p:w.weights)if(!read(p) || !p->hasAttr("delay3") || sr(p)!=24 ||
          count(p)!=word/8 || integer(p,"repeat_interval")!=8 || integer(p,"address_stride")!=1 ||
          !weightPorts.emplace(side(p),slice(p)).second)return rejected(__LINE__);
    }
  }
  if(b.back()->writes.size()!=4 || a.back()->writes.size()!=8 ||
     c.back()->writes.size()!=4)return rejected(__LINE__);
  // Reuse the two intervening, soon-to-be-empty physical pages as
  // half-length four-way epochs, preserving bank alternation.
  for(I j=0;j<4;++j)if(dest[j]->bank!=dest[j%2]->bank ||
      dest[j]->bank==dest[(j+1)%4]->bank || I(dest[j]->reads.size())!=8*n)return rejected(__LINE__);
  if(dest[4]->bank!=dest[3]->bank || dest[4]->stop-shift1!=b.front()->page->stop ||
     dest[5]->bank==dest[6]->bank)return rejected(__LINE__);
  const I first=b.front()->page->stop, resume=b[n]->page->stop;
  const I late=c.front()->page->stop,cut=c[n/2]->page->stop;
  if(resume-first!=shift1 || cut-late!=step*n/2+tailGap)return rejected(__LINE__);
  // The two consumers of the preceding two-column projection can now
  // start only after that projection's physical drain. Keep both complete
  // vector domains, including their peer writes, clear of the next hold.
  I previousEnd=0;
  I prior=first;
  if(rectangular) {
    const auto head=waves.find(b.front()->tick);
    if(head==waves.begin() || head==waves.end())return rejected(__LINE__);
    // The longer sweeps can retire the preceding W1 results before the
    // first hold. Still account for the full producer and flight time.
    prior=std::min(first,std::prev(head)->first);
  }
  for(Op p:mem)if(!read(p) && (sr(p)==40 || sr(p)==44) &&
      at(p)>=prior && at(p)<resume)previousEnd=std::max(previousEnd,at(p)+count(p)+skew+guard);
  I vectorStart=resume+lead;
  for(Op p:frames)if(at(p)>=first && at(p)<resume+lead)
    vectorStart=std::min(vectorStart,at(p));
  if(!previousEnd || vectorStart<resume || vectorStart>=resume+lead)return rejected(__LINE__);
  const I delay=std::max<I>(0,previousEnd+shift1-vectorStart);
  I vectorEnd=0;
  for(Op p:frames)if(at(p)>=vectorStart && at(p)<b.back()->tick)
    vectorEnd=std::max(vectorEnd,at(p)+integer(p,"frame_interval"));
  if(vectorEnd<=vectorStart || vectorEnd+delay+guard>=b.back()->tick-WS::launch)return rejected(__LINE__);
  auto mapTick=[&](I t)->I {
    if(t<first)return t;
    if(t<resume)return t;
    if(t<cut)return t-shift1;
    return t-shift1-shift2;
  };
  std::map<Op,I> tick;
  std::set<Op> movable;
  for(auto &op:s.function.front())if(op.hasAttr("cycle")) {
    I t=at(&op);
    if(t>=first && t<resume) {
      // Final read and write of the preceding W1 tile remain in place.
      if(t>=b.front()->tick && !(llvm::isa<Mem>(op) && op.hasAttr("delay3")) &&
         !llvm::isa<Tile>(op))return rejected(__LINE__);
      tick[&op]=t;
    } else {
      tick[&op]=mapTick(t);
      if(t>=vectorStart && t<vectorEnd+tokens+guard &&
         (llvm::isa<fc::schedule::NativeVxmFramesOp>(op) ||
          (llvm::isa<Mem>(op) && !op.hasAttr("delay3")))) {
        tick[&op]+=delay;
        if(rectangular)movable.insert(&op);
      }
    }
  }
  std::map<Op,I> route,offset,unit,context,binding,weightRow;
  std::map<Op,bool> buffer;
  std::map<Page*,I> stops;
  std::map<Page*,std::vector<uint8_t>> payload;
  std::map<Page*,std::vector<std::tuple<I,I,I>>> sources;
  for(I j=0;j<4;++j) {
    stops[dest[j]]=dest.front()->stop+j*step*(n/4);
    payload[dest[j]].resize(inputs[dest[j]->id].data.size());
  }
  stops[dest[4]]=first;
  stops[dest[5]]=late-shift1;
  stops[dest[6]]=cut-shift1-shift2;
  payload[dest[4]].resize(4*m*word*word);
  payload[dest[5]].resize(2*(n/2-m)*word*word);
  payload[dest[6]]=inputs[dest[6]->id].data;
  if(I(payload[dest[4]].size())>4*(n/2)*word*word)return rejected(__LINE__);
  auto pair=[&](Wave &left,Wave &right,Page *page,I row,I compute) {
    if(left.tiles.size()!=2 || right.tiles.size()!=2 || page->reads.size()<8)return false;
    const bool phase=bit((page==dest[4]?right:left).tiles.at(0),"buffer");
    auto planes=slices(page->home);
    if(planes.size()!=8)return false;
    for(I u=0;u<2;++u) {
      Wave &w=u?right:left;
      const auto &data=inputs[w.page->id].data;
      const I param=compute-lead-1+u;
      if(param-WS::launch+1<stops.at(page))return false;
      for(I h=0;h<2;++h) {
        Op q=w.tiles.at(h*2);
        tick[q]=param;unit[q]=2*h+u;buffer[q]=phase;
        offset[q]=compute-param;
        if(u || page==dest[4])context[q]=0;
        if(!Pack::put(payload[page],h,u,row,data,2*word,w.panel*word,h*word,word))return false;
      }
      sources[page].emplace_back(w.page->id,w.panel,u);
      for(Op p:w.scales)tick[p]=param-WS::hop(slice(p));
      for(Op p:w.x) {
        tick[p]=compute-WS::hop(slice(p));
        route[p]=sr(p)-(u?8:0);
      }
      for(Op p:w.writes) {
        tick[p]=compute+at(p)-w.tick;
        route[p]=sr(p)-4*u;
      }
      for(Op p:w.weights) {
        I part=slice(p)-planes.front();
        if(part<0 || part>=8 || slice(p)!=planes[part])return false;
        I sub=part%4;
        // Each original eight-slice train contributes four macros per
        // side, with the second four slots supplied by the other train.
        if(part/4!=u)continue;
        tick[p]=param+WS::loadOffset+Pack::sweep(word,sub).first_beat-WS::hop(slice(p));
        binding[p]=page->id;route[p]=24+2*u;
        weightRow[p]=page->base+row*(word/4);
      }
    }
    return true;
  };
  for(I j=0;j<n;++j)
    if(!pair(*a[j],*b[j],dest[j/(n/4)],j%(n/4),a[j]->tick))return rejected(__LINE__);
  for(I j=0;j<m;++j)
    if(!pair(*c[j],*b[n+j],dest[4],j,b[n+j]->tick-shift1))return rejected(__LINE__);
  std::set<Op> remove;
  for(auto &group:groups)for(auto *w:group)if(&group!=&c || (w->panel<m && w->page==dest[5]))
    for(Op p:w->weights)if(!binding.count(p))remove.insert(p);
  // Resume the two down-projection partial sums on the same units. The
  // independent four-way chains in between use their original ACC rows.
  for(I j=m;j<n;++j) {
    Wave &w=*c[j];I t=w.tick-shift1-shift2;
    for(auto [id,q]:w.tiles) {
      tick[q]=t-lead;context[q]=0;
      buffer[q]=bit(w.tiles.at(id),"buffer")!=bool(m%2);
    }
    for(Op p:w.scales)tick[p]=at(p)-shift1-shift2;
    for(Op p:w.x)tick[p]=at(p)-shift1-shift2;
    for(Op p:w.writes)tick[p]=at(p)-shift1-shift2;
    for(Op p:w.weights) {
      tick[p]=at(p)-shift1-shift2;
      if(j<n/2)weightRow[p]=addr(p)-m*(word/8);
    }
    if(j<n/2) {
      auto &src=inputs[w.page->id].data;
      const I size=word*word*2;
      std::copy_n(src.begin()+j*size,size,payload[dest[5]].begin()+(j-m)*size);
      sources[dest[5]].emplace_back(w.page->id,j,0);
    }
  }
  const auto port=[&](Op p)->Port {
    I bank=binding.count(p)?pages.at(binding.at(p)).bank:integer(p,"bank");
    return {side(p),slice(p),bank};
  };
  const auto length=[&](Op p)->I {
    return binding.count(p)?word-3:(count(p)-1)*integer(p,"repeat_interval")+1;
  };
  if(rectangular) {
    // The other projection now reads its activation here. Slide the
    // complete gate pair, including peer copies, within its proven idle
    // window. A skewed reader can retain its queue for two extra SL
    // steps before a normal reader starts. Do not split either train.
    std::map<Port,std::vector<Op>> fixed;
    for(Op p:mem)if(!remove.count(p) && !movable.count(p))
      fixed[port(p)].push_back(p);
    std::vector<std::pair<I,I>> conflicts;
    const I refill=physicalIcuRefill();
    for(Op p:movable)if(llvm::isa<Mem>(p)) {
      if(route.count(p) || remove.count(p) || p->hasAttr("address_binding") ||
         integer(p,"repeat_interval")!=1 || integer(p,"address_stride")!=1 ||
         count(p)!=tokens)return rejected(__LINE__);
      for(Op q:fixed[port(p)]) {
        const I diff=tick.at(q)-tick.at(p);
        const I lo=diff-length(p)-refill+1;
        const I hi=diff+length(q)+refill+(q->hasAttr("delay3")?2*skew:0);
        if(hi>0)conflicts.emplace_back(lo,hi);
      }
    }
    llvm::sort(conflicts);
    I extra=0;
    for(auto [lo,hi]:conflicts) {
      if(lo>extra)break;
      extra=std::max(extra,hi);
    }
    if(vectorEnd+delay+extra+guard>=b.back()->tick-WS::launch)return rejected(__LINE__);
    for(Op p:movable)tick.at(p)+=extra;
    // Preserve every read-after-write and write-after-read dependency,
    // even when two disjoint issue trains exchange their order. The
    // entire packet, including the trailing peer copy, must drain before
    // the next HOLD. A free queue at dispatch is insufficient.
    const auto next=cuts.upper_bound(resume);
    if(next==cuts.end())return rejected(__LINE__);
    const I limit=mapTick(next->first);
    for(Op p:movable) {
      const bool transfer=llvm::isa<Mem>(p);
      const I duration=transfer?length(p)+skew:integer(p,"frame_interval");
      if(tick.at(p)<first || tick.at(p)+duration+guard>limit)return rejected(__LINE__);
      if(!transfer)continue;
      for(Op q:fixed[port(p)]) {
        if((read(p) && read(q)) || (at(q)<at(p))==(tick.at(q)<tick.at(p)))continue;
        const I begin=weightRow.count(q)?weightRow.at(q):addr(q);
        const I stride=integer(q,"address_stride");
        const I repeat=binding.count(q)?word/4:count(q);
        const I last=begin+stride*(repeat-1);
        if(std::min(begin,last)<addr(p)+tokens && std::max(begin,last)>=addr(p))
          return rejected(__LINE__);
      }
    }
    if(std::getenv("FTLPU_GRAPH_PROGRESS"))
      llvm::errs()<<"mixed panel gap "<<tailGap<<" gate delay "<<delay+extra<<"\n";
  }
  std::map<Port,std::vector<std::pair<I,I>>> queues;
  std::map<Port,std::vector<Op>> byPort;
  for(Op p:mem)if(!remove.count(p)) {
    const I time=tick.at(p);
    const I len=length(p);
    auto key=port(p);
    queues[key].emplace_back(time,time+len);
    byPort[key].push_back(p);
    if(binding.count(p) && time<stops.at(&pages.at(binding.at(p))))return rejected(__LINE__);
  }
  for(auto &[key,q]:queues) {
    llvm::sort(q);
    I end=0;
    for(auto [lo,hi]:q) {
      if(lo<end) {
        if(std::getenv("FTLPU_GRAPH_PROGRESS"))
          llvm::errs()<<"mixed panel overlap side "<<std::get<0>(key)<<" slice "
                      <<std::get<1>(key)<<" bank "<<std::get<2>(key)<<" at "<<lo
                      <<" prior end "<<end<<"\n";
        return rejected(__LINE__);
      }
      end=hi;
    }
  }
  // No write may cross an activation's read edge. This checks both
  // hemispheres with the actual stride and all intermediate writes.
  for(auto &group:groups)for(Wave *w:group)for(Op p:w->x) {
    const I a=addr(p),lo=std::min(at(p),tick.at(p)),hi=std::max(at(p),tick.at(p))+tokens;
    for(Op other:byPort[{side(p),slice(p),integer(p,"bank")}])if(!read(other)) {
      I baddr=addr(other),last=baddr+(count(other)-1)*integer(other,"address_stride");
      if(last<a || baddr>=a+tokens)continue;
      I start=std::min(at(other),tick.at(other)),end=std::max(at(other),tick.at(other))+
            (count(other)-1)*integer(other,"repeat_interval")+1;
      if(start<hi && end>lo && (at(other)<at(p))!=(tick.at(other)<tick.at(p)))return rejected(__LINE__);
    }
  }
  for(Op p:mem)if(!remove.count(p) && !route.count(p) && (sr(p)==22 || sr(p)==23)) {
    for(Wave *w:b)for(Op x:w->x)if(side(p)==side(x) &&
        tick[p]<tick[x]+tokens+guard && tick[x]<tick[p]+count(p)+guard)return rejected(__LINE__);
  }
  std::map<I,std::vector<Op>> byUnit;
  for(auto &[t,w]:waves)for(auto [idx,q]:w.tiles)
    byUnit[unit.count(q)?unit.at(q):idx].push_back(q);
  for(auto &[idx,list]:byUnit) {
    llvm::sort(list,[&](Op x,Op y){return tick.at(x)<tick.at(y);});
    I last=-tokens;
    std::map<bool,I> free;
    std::set<I> pending;
    for(Op q:list) {
      const I t=tick.at(q),compute=t+(offset.count(q)?offset.at(q):integer(q,"compute_offset"));
      bool phase=buffer.count(q)?buffer.at(q):bit(q,"buffer");
      if(t+WS::loadOffset+I(ftlpu::rtl::Config::dequant_stages)<free[phase] ||
         compute<last+tokens || compute-t<lead)return rejected(__LINE__);
      free[phase]=compute+tokens;
      last=compute;
      I row=context.count(q)?context.at(q):integer(q,"accumulator_row");
      if(backend(q)=="store") {
        if(!pending.insert(row).second)return rejected(__LINE__);
      } else {
        if(!pending.count(row))return rejected(__LINE__);
        if(backend(q)=="acc_out")pending.erase(row);
      }
    }
    if(!pending.empty())return rejected(__LINE__);
  }
  // Nothing above mutated the IR. Commit the complete schedule, including
  // physical input sizes and the ordered provenance of mixed payloads.
  for(auto &[p,t]:tick)if(!remove.count(p))s.set(p,"cycle",t);
  for(auto &[q,x]:buffer)q->setAttr("buffer",s.b.getBoolAttr(x));
  for(auto &[q,x]:context)s.set(q,"accumulator_row",x);
  for(auto &[q,x]:unit) {
    s.set(q,"unit_id",x);
    s.set(q,"weight_stream",24+2*(x%2));
    s.set(q,"result_stream",44-4*(x%2));
    s.set(q,"activation_stream",x%2?22:30);
    s.set(q,"compute_offset",offset.at(q));
  }
  for(auto &[p,x]:route)s.set(p,"packed_stream",x);
  for(auto &[p,x]:weightRow)s.set(p,"address",x);
  for(auto &[p,x]:binding) {
    s.set(p,"address_binding",x);s.set(p,"bank",pages.at(x).bank);
    s.set(p,"repeat_count",word/4);s.set(p,"repeat_interval",4);
  }
  for(Op p:remove)p->erase();
  auto span=[&](I lo,I hi)->std::pair<I,I> {
    // The first part of the split chain now executes at the earlier
    // projection. Do not truncate the previous tile's delayed writeback.
    if(lo>=first && lo<resume)
      return {dest[0]->stop+lo-first,dest[0]->stop+hi-first};
    return {mapTick(lo),mapTick(hi)};
  };
  for(auto &op:s.function.front())if(auto line=llvm::dyn_cast<Line>(op)) {
    I lo=integer(&op,"start"),hi=integer(&op,"end");
    bool hold=line.getName().starts_with("c2c.window.binding:");
    auto [start,end]=span(lo,hi);
    if(hold && stops.count(cuts.at(hi)))end=stops.at(cuts.at(hi));
    s.set(&op,"start",hold?end-1:start);s.set(&op,"end",end);
  }
  for(auto &[p,data]:payload) {
    auto &x=inputs[p->id];
    const I rows=data.size()/(2*word);
    if(sources.count(p)) {
      llvm::json::Array parts;
      for(auto [from,panel,u]:sources.at(p))parts.push_back(J{
        {"source_binding",from},{"source_k",panel*word},{"sibling",u},
        {"logical_argument",inputs[from].constant}});
      mixedWeightSources[p->id]=std::move(parts);
      x.sourceContiguous=false;
    }
    x.data=std::move(data);
    if(rows==x.shape[0])continue;
    x.shape[0]=rows;
    auto type=mlir::RankedTensorType::get(x.shape,s.b.getIntegerType(8));
    auto arg=llvm::cast<mlir::BlockArgument>(p->bind->getOperand(0));
    arg.setType(type);
    p->bind->getResult(0).setType(type);
    s.set(p->bind,"bytes",x.size());
    mlir::NamedAttrList home(p->home);
    for(auto name:{"page_rows","instruction_count"})home.set(name,s.b.getI64IntegerAttr(rows/8));
    auto layout=home.getDictionary(s.b.getContext());
    p->bind->setAttr("placement",layout);
    for(auto &[name,item]:statics)if(item.index==p->id)item.p=layout;
  }
  s.function.setType(s.b.getFunctionType(s.function.front().getArgumentTypes(),
                                        s.function.getResultTypes()));
  for(auto records:{&nodeRanges,&physicalPlacements,&s.transportDomains})
    for(auto &r:*records)if(auto obj=r.getAsObject()) {
      I origin=obj->getInteger("nominal_start").value_or(obj->getInteger("start").value_or(0));
      for(auto field:{"start","serial_start","nominal_start","nominal_end","end"})
        if(auto t=obj->getInteger(field))(*obj)[field]=span(origin,*t).second;
    }
  s.cursor-=shift1+shift2;
#endif
}
std::map<I,llvm::json::Array> mixedWeightSources;
