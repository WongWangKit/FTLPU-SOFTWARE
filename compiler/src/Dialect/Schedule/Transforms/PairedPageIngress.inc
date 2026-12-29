// A paired rendezvous occupies both physical banks. Keep both transfers
// and their actual reads. The second lease starts at the same all-of as
// the first, so both bindings must be ready before either can be read.
bool pairPageIngress(bool prefix,bool packed=false) {
#if defined(FTLPU_EXPERIMENTAL_PAGE_HOLD) && defined(FTLPU_EXPERIMENTAL_VXM_COLUMNS)
  using WS=fc::target::NativeProjectionTiming;
  using Op=mlir::Operation*;
  using Tile=fc::schedule::NativeW8TileOp;
  using Mem=fc::schedule::MemTransferOp;
  using Line=fc::schedule::TimelineOp;
  // Replay the allowed search scope from the bound Stream. An older
  // Stream carries no such policy and keeps the exact shared schedule.
  const auto paging=planner.policies.getAs<mlir::StringAttr>("ftlpu.projection_paging");
  if(planner.policies.get("ftlpu.projection_paging") && (!paging ||
      (paging.getValue()!="bandwidth-local" && paging.getValue()!="bandwidth")))
    throw std::runtime_error("invalid Stream projection paging policy");
  const I lanes=s.target.streams().streams_per_direction;
  const I perSide=s.target.throughput().mxms_per_hemisphere;
  if(!planner.columnQK || !planner.splitMxmResults || wideWaveCapacity()!=4 ||
     lanes!=32 || perSide!=2 ||
     !llvm::any_of(planner.nodes,[](const auto &n){return n.planarBf16Product;}) ||
     !weightPingPong || !graphScheduleEnabled || !graphScheduleBoundary.empty() ||
     !WS::fits(s.target) || s.target.throughput().mxm_weight_buffers!=2)return false;
  const I word=s.target.throughput().mxm_rows,sl=s.target.throughput().tile_rows;
  const I guard=std::max<I>(physicalStreamFlight(),physicalIcuRefill()+sl-1);
  struct Page {
    Op line=nullptr;
    I begin=0,stop=0,binding=-1,ready=0,release=0,quiet=0;
    mlir::DictionaryAttr home;
    std::vector<Op> reads,mem,tiles,fifos,frames;
    bool eligible=true;
  };
  std::map<I,mlir::DictionaryAttr> homes;
  std::map<I,I> bindingBytes;
  std::vector<Page> pages;
  I firstDrain=s.cursor;
  for(auto &op:s.function.front()) {
    if(op.hasAttr("ready_cycle") || (!packed && op.hasAttr("weight_ready_cycle")))return false;
    if(auto bind=llvm::dyn_cast<fc::schedule::BindingOp>(op)) {
      if(bind.getAccess()=="input" && bind.getPlacement().get("page_rows")) {
        homes.emplace(bind.getIndex(),bind.getPlacement());
        if(paging)bindingBytes.emplace(bind.getIndex(),integer(&op,"bytes"));
      }
    } else if(auto line=llvm::dyn_cast<Line>(op)) {
      auto name=line.getName();
      if(name.contains("drain.")) {
        if(!prefix)return false;
        firstDrain=std::min(firstDrain,integer(&op,"start"));
      }
      if(!name.consume_front("c2c.window.binding:"))continue;
      Page p;
      p.line=&op;
      p.begin=integer(&op,"start");p.stop=integer(&op,"end");
      if(!name.consume_back(".page:0") || name.getAsInteger(10,p.binding) ||
         p.stop<=p.begin || (!pages.empty() && p.begin<=pages.back().stop && !(packed && p.begin==pages.back().begin && p.stop==pages.back().stop)))return false;
      pages.push_back(std::move(p));
    }
  }
  if(pages.size()<3)return false;
  const auto physicalPages=pages.size();
  for(auto &p:pages) {
    if(!homes.count(p.binding))return false;
    p.home=homes.at(p.binding);
    if(text(p.home,"kind")!="w8a16_mxm_weight_striped" ||
       field(p.home,"page_count")!=1 || !p.home.get("page_consumer_node") ||
       !p.home.get("page_release_before_node"))return false;
  }
  // If the input projections have already been joined, inspect only
  // the output projection. Each remaining lease is still checked against
  // the actual preceding uses. Nothing is allowed to cross the core.
  I boundary=0;
  if(packed) {
    I last=-1;
    for(I i=0;i<I(planner.nodes.size());++i)
      if(planner.nodes[i].planarBf16Product)last=i;
    auto it=std::find_if(pages.begin(),pages.end(),[&](auto &p){
      return field(p.home,"page_consumer_node")>last;
    });
    if(last<0 || it==pages.end())return false;
    boundary=it->stop;
    for(auto &op:s.function.front())if(op.hasAttr("cycle")) {
      I t=integer(&op,"cycle");
      if(t>=boundary && op.hasAttr("weight_ready_cycle"))return false;
      if(t<boundary && op.hasAttr("weight_page") && t+integer(&op,"repeat_count")*
         integer(&op,"repeat_interval")+guard+2*(sl-1)>boundary)return false;
    }
    pages.erase(pages.begin(),it);
  }
  const auto at=[](Op op){return integer(op,"cycle");};
  const auto compute=[&](Op op){return at(op)+integer(op,"compute_offset");};
  const auto backend=[](Op op){return op->getAttrOfType<mlir::StringAttr>("backend").getValue();};
  const auto finish=[&](Op op) {
    return at(op)+1+(integer(op,"repeat_count")-1)*integer(op,"repeat_interval")+
           (integer(op,"wave_count")-1)*integer(op,"wave_interval")+
           (integer(op,"group_count")-1)*integer(op,"group_interval");
  };
  for(auto &op:s.function.front())if(op.hasAttr("cycle")) {
    auto it=std::upper_bound(pages.begin(),pages.end(),at(&op),
                             [](I t,const Page &p){return t<p.stop;});
    if(it==pages.begin()) { if(packed && at(&op)<boundary)continue; return false; }
    auto &p=*std::prev(it);
    if(auto m=llvm::dyn_cast<Mem>(op)) {
      p.mem.push_back(&op);
      I end=finish(&op);
      if(op.hasAttr("weight_page")) {
        if(integer(&op,"weight_page")!=0 || integer(&op,"address_binding",-1)!=p.binding ||
           integer(&op,"bank")!=field(p.home,"bank") || m.getOpcode()!="read" ||
           !op.hasAttr("runtime_prefetch"))return false;
        p.reads.push_back(&op);
        if(!p.ready || p.ready>at(&op))p.ready=at(&op);
        p.release=std::max(p.release,end);
      }
    } else if(llvm::isa<Tile>(op)) {
      auto format=op.getAttrOfType<mlir::StringAttr>("weight_format");
      const I tokens=integer(&op,"tokens");
      // A resident score or context on a spare unit may compute fewer
      // rows. Its independent BF16 train moves intact with the next page.
      const bool direct=format && format.getValue()=="raw_bf16" &&
                        backend(&op)=="direct_out" && tokens>0 && tokens<=word;
      if(op.hasAttr("second_scale_at") || (format ? !direct : tokens!=word))
        p.eligible=false;
      p.tiles.push_back(&op);
    } else if(llvm::isa<fc::schedule::SxmOp>(op)) {
      p.fifos.push_back(&op);
      p.quiet=std::max<I>(p.quiet,at(&op)+ftlpu::sxm_fifo::first_output_cycle(word,sl)+word+sl-1+guard);
    } else if(llvm::isa<fc::schedule::NativeVxmFramesOp>(op)) {
      if(!op.hasAttr("ftlpu.column_program") || integer(&op,"frames")!=1)return false;
      if(at(&op)<=p.stop)p.eligible=false;
      p.frames.push_back(&op);
      p.quiet=std::max(p.quiet,at(&op)+integer(&op,"frame_interval")+guard);
    } else return false;
  }

  // Preserve the unit's loaded buffer, its original ACC row and the
  // complete first activation after the old stop. Only its wait shrinks.
  std::map<I,I> delta;
  std::map<Op,Op> joins;
  std::map<Op,I> readiness;
  #include "OutputPageIngress.inc"
  #include "OpeningPageIngress.inc"
  #include "ProjectionTripleIngress.inc"
  if(prefix && (closingWave==pages.size() || closingWave<=size_t(outputDepth)))return false;
  if(prefix && firstDrain<pages[closingWave-outputDepth-1].stop)return false;
  // Independent BF16 heads on spare units keep their original trains.
  for(size_t i=1;i<pages.size();++i) {
    if(prefix && i>=closingWave-outputDepth)break;
    auto &p=pages[i-1],&q=pages[i];
    if(!p.eligible || !q.eligible || p.tiles.empty() || q.tiles.empty() ||
       !p.ready || !q.ready || p.release>q.begin || field(p.home,"bank")==field(q.home,"bank") ||
       field(q.home,"page_release_before_node")>field(p.home,"page_consumer_node"))continue;
    bool valid=true;
    for(size_t j=0;j+1<i;++j)
      if(pages[j].release+guard+2*(sl-1)>p.stop)valid=false;
    // Reject any possible intervening access to the second lease. In
    // particular a queue on a dynamic slice may also hold low scratch.
    const auto ids=slices(q.home);
    for(Op op:p.mem)if(integer(op,"bank")==field(q.home,"bank") &&
        llvm::is_contained(ids,integer(op,"slice"))) {
      const I lo=integer(op,"address"),step=integer(op,"address_stride");
      if(integer(op,"group_count")!=1 || integer(op,"wave_count")!=1 ||
         op->hasAttr("address_binding") || op->hasAttr("outer_group_size") ||
         step<0 || lo+(integer(op,"repeat_count")-1)*step>=field(q.home,"base_row"))valid=false;
    }
    for(Op frame:p.frames)if(at(frame)<=p.ready)valid=false;
    I advance=q.stop-std::max(p.quiet,p.release+1);
    const Page *owner=&p;
    std::vector<Op> rephase;
    bool closingPair=false,openingPair=false;
    if(joins.count(p.line)) {
      if(!finishProjectionChain(i,advance,rephase))continue;
      owner=&pages[i-2];
    } else if(!(openingPair=pairOpeningIngress(i,advance)) && !(closingPair=pairOutputIngress(i,advance))) {
    if(i+1==pages.size())continue;
    std::map<I,Op> held;
    std::set<I> started,continued;
    for(Op tile:p.tiles) {
      const I u=integer(tile,"unit_id");
      if(backend(tile)=="direct_out") {
        // A completed direct head does not keep an accumulator or a
        // retained load across this boundary. Reject any unit sharing.
        if(!tile->hasAttr("weight_format") || compute(tile)+integer(tile,"tokens")>q.begin ||
           llvm::any_of(p.tiles,[&](Op other){
             return integer(other,"unit_id")==u && backend(other)!="direct_out";
           }) || llvm::any_of(q.tiles,[&](Op other){
             return integer(other,"unit_id")==u && backend(other)!="direct_out";
           }))valid=false;
        continue;
      }
      if(backend(tile)!="store" && backend(tile)!="acc_store")valid=false;
      if(backend(tile)=="store")started.insert(u);
      if(compute(tile)<q.stop)continue;
      if(backend(tile)!="acc_store" || !held.emplace(u,tile).second)valid=false;
      advance=std::min<I>(advance,integer(tile,"compute_offset")-WS::computeOffset(word)-1);
    }
    for(Op tile:q.tiles) {
      const I u=integer(tile,"unit_id");
      if(backend(tile)=="direct_out") {
        if(held.count(u) || !tile->hasAttr("weight_format"))valid=false;
        continue;
      }
      if(!held.count(u) || backend(tile)!="acc_store" ||
         integer(tile,"accumulator_row")!=integer(held.at(u),"accumulator_row"))valid=false;
      continued.insert(u);
    }
    if(!valid || started.empty() || started!=continued || held.size()!=continued.size() ||
       advance<=0)continue;
    }
    if(!valid || advance<=0)continue;

    // Prove a private, outward WS route from the actual MEM train to
    // the receiving Load/Compute. An activation after the old stop can
    // belong to a tile that was issued before it (held buffer).
    const auto wsRead=[&](Op op) {
      auto m=llvm::cast<Mem>(op);
      auto d=op->getAttrOfType<mlir::BoolAttr>("delay3");
      const I sr=m.getPackedStream(),width=m.getRepeatInterval();
      if(!d || !d.getValue() || m.getOpcode()!="read" || sr<lanes/2 || sr>=lanes ||
         integer(op,"group_count")!=1 || integer(op,"wave_count")!=1 ||
         integer(op,"address_stride")!=1 || width<=0 || m.getRepeatCount()*width!=word)
        return false;
      const I arrival=at(op)+WS::hop(m.getSlice());
      const auto matches=[&](Op tile) {
        if(tile->hasAttr("weight_format") || integer(tile,"unit_id")/perSide!=m.getHemisphere())
          return false;
        if(op->hasAttr("weight_page")) {
          const I load=at(tile)+integer(tile,"load_offset");
          return sr==integer(tile,"weight_stream") && load<=arrival && arrival<load+width;
        }
        const I base=integer(tile,"activation_stream");
        return width==1 && base<=sr && sr<base+2 && arrival==compute(tile);
      };
      return llvm::any_of(p.tiles,matches) || llvm::any_of(q.tiles,matches);
    };
    // The two delay3 readers see the same +3*SL skew on every lane.
    // Check the MEM ICU at issue time and the shared SR at the MXM
    // boundary, where the difference in route lengths is observable.
    // Only compare equal skews for proven WS inputs. Other operations
    // retain the full flight plus the differential superlane skew.
    for(Op op:p.mem) {
      const I end=finish(op);
      const I drain=end+guard+(op->hasAttr("delay3")?2*(sl-1):0);
      if(drain+advance<=q.stop)continue;
      if(!wsRead(op)) {
        advance=std::min(advance,q.stop-drain);
        continue;
      }
      auto m=llvm::cast<Mem>(op);
      const I sr=m.getPackedStream();
      // NVX2 inputs travel in the opposite direction. Its outputs
      // use only the low half of the outward SRs. An SXM or a
      // parameter may also use a high lane.
      for(Op sx:q.fifos)if(at(sx)<drain+advance) {
        for(auto key:{"source_streams","destination_streams"}) {
          auto ids=sx->getAttrOfType<mlir::ArrayAttr>(key);
          if(!ids || llvm::any_of(ids,[&](mlir::Attribute x) {
            return llvm::cast<mlir::IntegerAttr>(x).getInt()%lanes==sr;
          }))advance=std::min(advance,at(sx)-drain);
        }
      }
      for(Op t:q.tiles)if(at(t)<drain+advance && integer(t,"unit_id")/perSide==m.getHemisphere()) {
        auto params=t->getAttrOfType<mlir::DenseI32ArrayAttr>("parameter_streams");
        if(!params || llvm::is_contained(params.asArrayRef(),sr))
          advance=std::min(advance,at(t)-drain);
      }
      for(Op next:q.mem) {
        if(at(next)>=drain+advance)continue;
        auto n=llvm::cast<Mem>(next);
        const bool local=n.getHemisphere()==m.getHemisphere();
        const bool queue=local && n.getSlice()==m.getSlice() && integer(next,"bank")==integer(op,"bank");
        const bool stream=n.getPackedStream()==sr+(local?0:lanes);
        if(!queue && !stream)continue;
        if(!wsRead(next)) {
          advance=std::min(advance,at(next)-drain);
          continue;
        }
        const I gap=at(next)-end-physicalIcuRefill();
        if(queue)advance=std::min(advance,gap);
        if(stream)advance=std::min<I>(advance,gap+WS::hop(n.getSlice())-WS::hop(m.getSlice()));
      }
    }
    if(advance<=0)continue;
    if(packed && openingPair && paging && paging.getValue()=="bandwidth" &&
       splitOpeningPair(p,q,advance)) {
      ++i;
      continue;
    }
    // A closing pair may retain its original individual stops when
    // receiving the second page during the first train wins. At the
    // front of the wave this also keeps the FIFO captures before it.
    if(packed && closingPair && i>=closingWave+1 && paging &&
       paging.getValue()=="bandwidth" && splitClosingPair(i,advance)) {
      ++i;
      continue;
    }
    // All safety proofs above passed. Retain the original third stop
    // before rewriting any buffer phase, MEM readiness or issue time.
    if(prefix && paging && owner!=&p) {
      const auto choice=projectionIngressChoice(i,advance);
      if(choice==IngressChoice::Individual) {
        // A+B was staged, not committed. A and B own distinct reads
        // and no buffer change. Restore their checked single-page path.
        delta.erase(p.stop);
        joins.erase(p.line);
        for(Op op:owner->reads)readiness.erase(op);
        for(Op op:p.reads)readiness.erase(op);
      }
      if(choice!=IngressChoice::Shared) {
        ++i;
        continue;
      }
    }
    for(Op tile:rephase)
      tile->setAttr("buffer",mlir::BoolAttr::get(tile->getContext(),
          !tile->getAttrOfType<mlir::BoolAttr>("buffer").getValue()));
    delta.emplace(q.stop,advance);
    joins[q.line]=owner->line;
    for(Op read:p.reads)readiness[read]=owner->ready;
    for(Op read:q.reads)readiness[read]=owner->ready;
    if(owner!=&p || i>=closingWave ||
       (closingWave<pages.size() && i==closingWave-outputDepth+1))++i;
  }
  if(delta.empty())return false;
  I total=0;
  for(auto &[cut,d]:delta) {
    total+=d;
    d=total;
  }
  auto mapTick=[&](I t) {
    auto it=delta.upper_bound(t);
    return it==delta.begin()?t:t-std::prev(it)->second;
  };
  // Record both windows before rewriting either endpoint. The raw-macro
  // linker will keep their individual page indices and completion events.
  for(auto [line,head]:joins)
    for(auto k:{"start","end"})s.set(line,k,integer(head,k));
  for(auto &op:s.function.front()) {
    if(llvm::isa<Line>(op)) {
      for(auto k:{"start","end"})s.set(&op,k,mapTick(integer(&op,k)));
    } else if(op.hasAttr("cycle")) {
      const I next=mapTick(at(&op));
      if(llvm::isa<Tile>(op))s.set(&op,"compute_offset",mapTick(compute(&op))-next);
      if(readiness.count(&op))s.set(&op,"weight_ready_cycle",mapTick(readiness.at(&op)));
      s.set(&op,"cycle",next);
    }
  }
  for(auto records:{&nodeRanges,&physicalPlacements,&s.transportDomains})
    for(auto &r:*records)if(auto obj=r.getAsObject())
      for(auto k:{"start","end","nominal_start","nominal_end","serial_start"})
        if(auto t=obj->getInteger(k))(*obj)[k]=mapTick(*t);
  s.cursor=mapTick(s.cursor);
  if(prefix)return true;
  #include "FinalOpeningPanel.inc"
  #include "ClosingCaptureIngress.inc"
#endif
  return false;
}
