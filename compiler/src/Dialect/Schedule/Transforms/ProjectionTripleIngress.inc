// A complete, three-part W8 reduction can share one all-of event when
// the first and last pages own disjoint rows. There are still three
// launches. The transport path serializes their writes, including those
// on the same MEM queue. The usual inter-page issue proof runs afterwards.
auto finishProjectionChain=[&](size_t i,I &advance,std::vector<Op> &rephase) {
  if(i<2 || i>=closingWave || closingWave==pages.size())return false;
  auto &a=pages[i-2],&b=pages[i-1],&c=pages[i];
  if(!joins.count(b.line) || joins.at(b.line)!=a.line || joins.count(a.line) ||
     field(a.home,"bank")!=field(c.home,"bank") || slices(a.home)!=slices(c.home) ||
     field(a.home,"base_row")+field(a.home,"instruction_count")!=field(c.home,"base_row") ||
     field(c.home,"base_row")+field(c.home,"instruction_count")>s.target.memory().sram_depth_rows ||
     field(c.home,"page_release_before_node")>field(a.home,"page_consumer_node") ||
     a.reads.empty() || b.reads.empty() || c.reads.empty() ||
     !a.home.get("paired_w8_stripes") || !b.home.get("paired_w8_stripes") ||
     !c.home.get("paired_w8_stripes"))return false;
  // Scope the overlap proof to the real bank, slices and physical row
  // intervals. Do not infer a spare region from the number of K blocks.
  auto planes=slices(c.home);
  for(auto *part:{&a,&b,&c}) {
    const I lo=field(part->home,"base_row"),hi=lo+field(part->home,"instruction_count");
    for(auto op:part->mem) {
      if(integer(op,"bank")!=field(c.home,"bank") ||
         !llvm::is_contained(planes,integer(op,"slice")))continue;
      auto m=llvm::cast<Mem>(op);
      const I base=integer(op,"address"),stride=integer(op,"address_stride");
      if(integer(op,"group_count")!=1 || integer(op,"wave_count")!=1 ||
         op->hasAttr("outer_group_size") || stride<0)return false;
      const I last=base+(m.getRepeatCount()-1)*stride;
      if(op->hasAttr("address_binding")) {
        if(integer(op,"address_binding")!=part->binding || !op->hasAttr("weight_page") ||
           base<lo || last>=hi)return false;
      } else if(last>=field(a.home,"base_row"))return false;
    }
  }
  const I units=perSide*s.target.memory().hemispheres;
  I used=0,tail=-1;
  for(I u=0;u<units;++u) {
    std::vector<Op> train;
    bool direct=false;
    I row=-1;
    for(auto *part:{&a,&b,&c}) {
      std::vector<Op> blocks;
      I firstDirect=-1;
      for(auto tile:part->tiles)if(integer(tile,"unit_id")==u) {
        if(backend(tile)=="direct_out") {
          if(part!=&c)direct=true;
          if(firstDirect<0 || firstDirect>at(tile))firstDirect=at(tile);
          if(!tile->hasAttr("weight_format") ||
             (part==&b && compute(tile)+integer(tile,"tokens")>c.begin))return false;
        } else blocks.push_back(tile);
      }
      if(blocks.empty()) {
        if(!train.empty())return false;
        continue;
      }
      if(direct || (part!=&a && train.empty()))return false;
      llvm::sort(blocks,[&](Op left,Op right){return compute(left)<compute(right);});
      // Beyond the last W8 stripe the same unit may already host whole
      // heads. Keep the entire suffix in place relative to that stripe.
      if(firstDirect>=0 && (part!=&c ||
         firstDirect<compute(blocks.back())+word+fc::matmul::backend_offset()+guard))return false;
      // The terminal stripe owns a fresh load of every panel. After a
      // complete drain, relabel both physical buffers on that unit as
      // a pair. Keep all subsequent direct-product buffer choices intact.
      bool invert=false;
      for(auto tile:blocks) {
        const bool last=tile==blocks.back();
        auto buf=tile->getAttrOfType<mlir::BoolAttr>("buffer");
        if(train.empty())row=integer(tile,"accumulator_row");
        const auto mode=train.empty()?"store":(part==&c && last?"acc_out":"acc_store");
        if(!buf || backend(tile)!=mode || integer(tile,"accumulator_row")!=row ||
           tile->hasAttr("weight_format") || integer(tile,"tokens")!=word ||
           integer(tile,"load_offset")!=WS::loadOffset)return false;
        if(!train.empty()) {
          auto prev=train.back();
          if(part==&c && tile==blocks.front() && prev->getAttr("buffer")==buf) {
            const I drain=compute(prev)+word+fc::matmul::backend_offset();
            if(tail!=compute(prev) || drain>c.begin || at(tile)<c.stop || tail>=c.stop)return false;
            // Only the new Compute needs the retired accumulator.
            // The Load uses the opposite buffer, subject to both
            // previous-use checks below.
            advance=std::min<I>(advance,compute(tile)-drain);
            invert=true;
            rephase.insert(rephase.end(),blocks.begin(),blocks.end());
          }
          if(compute(prev)+word>compute(tile) ||
             ((prev->getAttr("buffer")==buf) != (invert && tile==blocks.front())) ||
             integer(prev,"activation_stream")!=integer(tile,"activation_stream"))return false;
        }
        if(part==&b && last) {
          if((tail>=0 && tail!=compute(tile)) || train.empty() || at(tile)>=c.begin ||
             compute(train.back())+word>c.begin)return false;
          tail=compute(tile);
          if(tail>=c.stop)
            advance=std::min<I>({advance,integer(tile,"compute_offset")-WS::computeOffset(word)-1,
                                 tail-compute(train.back())-word-2});
          else if(tail+word+fc::matmul::backend_offset()>c.begin)return false;
        }
        if(part==&c && tile==blocks.front() && tail<c.stop) {
          // A drained second stripe needs no retained panel. Its last
          // two computations stay fixed. Bound each subsequent reuse of
          // their alternating buffers by the first incoming Load edge.
          if(train.size()<2 || blocks.size()<2 || at(tile)<c.stop)return false;
          const I reload=std::min(at(tile)-compute(train[train.size()-2]),
                                  at(blocks[1])-compute(train.back()));
          advance=std::min<I>({advance,reload+WS::loadOffset-word,
                               compute(tile)-tail-word-2});
        }
        train.push_back(tile);
      }
    }
    if(!train.empty())++used;
  }
  return used>0 && advance>0;
};

// Estimates rank already proven placements. They cannot move a DMA/RX
// edge or grant a lease. Use the bound byte count, not a logical K width.
const auto service=[&](const Page &part) -> I {
  const auto &ddr=s.target.external_memory();
  const auto &mem=s.target.memory();
  const I stripes=mem.w8a16_weight_slice_count;
  if(I(physicalPages)>I(s.target.icu_memory().common_barrier_capacity) ||
     ddr.ddr_read_latency_jitter_cycles || stripes<=0 ||
     I(slices(part.home).size())!=stripes || ddr.dma_fifo_depth_vectors<=0 ||
     fc::plan::projection_transfer::lanesPerSide(s.target)!=stripes)return 0;
  const I rows=field(part.home,"page_rows"), base=field(part.home,"base_row",-1);
  const auto paired=part.home.getAs<mlir::BoolAttr>("paired_w8_stripes");
  const bool dual=paired && paired.getValue();
  if((!dual && (prefix || part.home.get("paired_w8_stripes"))) ||
     field(part.home,"page_granularity")!=(dual?2:1) ||
     field(part.home,"page_items_per_slice_group")!=(dual?2:1) ||
     field(part.home,"page_bank_count")!=2 || rows<=0 || rows>weightPolicy.rows ||
     base<weightPolicy.base_row || base>mem.sram_depth_rows-rows ||
     rows!=field(part.home,"instruction_count") ||
     !part.home.getAs<mlir::StringAttr>("hemisphere") ||
     text(part.home,"hemisphere")!="both")return 0;
  const I bytes=rows*stripes*mem.hemispheres*mem.bytes_per_word;
  if(!bindingBytes.count(part.binding) || bindingBytes.at(part.binding)!=bytes)return 0;
  return paging && paging.getValue()=="bandwidth" ? stripedPageCycles(rows)
      : fc::plan::projectionTransferLowerBound(s.target,bytes);
};
const auto overlap=[&](const Page &left,const Page &right) {
  I earliest=left.ready;
  const auto ids=slices(right.home);
  for(auto op:left.mem)if(integer(op,"bank")==field(right.home,"bank") &&
      llvm::is_contained(ids,integer(op,"slice")))
    earliest=std::max<I>(earliest,finish(op));
  return std::max<I>(0,left.release-earliest-2*guard-2*(sl-1));
};
// The time since the last K page is not all usable. The first page
// competes with intervening heads; the other bank still serves low-row
// scratch during the first page. Rank the two arrangements before either
// lease is collapsed. The linker must still certify every final route.
const auto splitOpeningPair=[&](const Page &p,const Page &q,I advance) {
  if(!service(p) || !service(q))return false;
  const auto epochs=pageReceipts(q.stop);
  const auto first=epochs.find(p.stop),second=epochs.find(q.stop);
  if(first==epochs.end() || second==epochs.end())return false;
  const auto &a=first->second,&b=second->second;
  if(a.binding!=p.binding || b.binding!=q.binding || b.origin!=a.stop+1 ||
     a.bank==b.bank || a.queues!=b.queues)return false;
  auto combined=a.resources();
  // Credit a shared stop with the faster order, even if either bank
  // might be unavailable. Keep all shared reverse-stream restrictions.
  combined.queues=0;
  auto separate=b.fixed;
  for(const auto &u:b.uses) {
    // The column allocator may rename sampled inputs and their plain
    // reads later. Their physical MEM releases remain in b.fixed. Keep
    // all FIFO returns, writes and non-movable stream leases here.
    if(llvm::isa<fc::schedule::NativeVxmFramesOp>(u.op))continue;
    if(auto m=llvm::dyn_cast<Mem>(u.op);m && m.getOpcode()=="read" &&
       !u.op->hasAttr("delay3") && !u.op->hasAttr("runtime_prefetch") &&
       !u.op->hasAttr("address_binding") && !u.op->hasAttr("map_stream") &&
       !u.op->hasAttr("weight_page") && !u.op->hasAttr("outer_group_size") &&
       integer(u.op,"wave_count")==1 && integer(u.op,"group_count")==1 &&
       m.getRepeatInterval()==1)continue;
    separate.use(u.mask,u.edge);
  }
  I retire=p.release;
  for(Op tile:p.tiles)
    retire=std::max<I>(retire,compute(tile)+integer(tile,"tokens"));
  const fc::schedule::HoldPagePair pair{a.traffic,b.traffic};
  const auto gain=pair.openingGain(combined,separate,retire-b.origin,guard,advance);
  if(!gain)return false;
  physicalPlacements.push_back(J{{"role","page_opening_choice"},
      {"first_binding",p.binding},{"second_binding",q.binding},
      {"compaction",advance},{"estimated_gain",*gain},{"split",*gain>0}});
  return *gain>0;
};
const auto splitClosingPair=[&](size_t i,I advance) {
  const auto &left=pages[i-1],&right=pages[i],&prev=pages[i-2];
  if(slices(left.home)!=slices(right.home) || slices(prev.home)!=slices(right.home) ||
     field(prev.home,"bank")!=field(right.home,"bank") ||
     !left.frames.empty() || !left.fifos.empty() || !service(left))return false;
  const I cost=service(right);
  if(!cost)return false;
  // The old right-hand receiver is blocked until the prior user of
  // that bank releases its stripe. Charge one full FIFO of DMA lead
  // and read latency to the shared alternative even if it cannot use it.
  const auto &ddr=s.target.external_memory();
  const auto &mem=s.target.memory();
  const I credits=std::min<I>(ddr.ddr_request_queue_depth,
      mem.hemispheres*mem.w8a16_weight_slice_count*fc::plan::projection_transfer::dataRxDepth(ddr));
  const I lead=ddr.ddr_read_latency_cycles+fc::schedule::HoldPageTraffic::prefill(
      credits,mem.bytes_per_word,ddr.lpu_clock_mhz,ddr.ddr_peak_bandwidth_mbytes_per_second);
  // Use the original stop before moving any FIFO capture. The suffix
  // after the last weight read is included in the shared alternative.
  const I slack=std::max<I>(0,left.stop-prev.release)+lead;
  const I window=overlap(left,right);
  const I gain=fc::schedule::HoldPageTraffic::splitGain(cost,window,slack,advance);
  if(std::getenv("FTLPU_GRAPH_PROGRESS"))
    llvm::errs()<<"projection closing binding="<<right.binding<<" service="<<cost
                <<" window="<<window<<" old_slack="<<slack
                <<" advance="<<advance<<" estimated_gain="<<gain<<"\n";
  return gain>0;
};

// C occupies A's bank. Estimate overlap only over B's reads of the
// other bank. If the tail wins, evaluate a second cut for B over A.
enum class IngressChoice {Shared, Tail, Individual};
auto projectionIngressChoice=[&](size_t i,I advance) {
  const auto &a=pages[i-2],&b=pages[i-1],&c=pages[i];
  if(slices(b.home)!=slices(c.home))return IngressChoice::Shared;
  const I x=service(a),y=service(b),z=service(c);
  if(!x || !y || !z)return IngressChoice::Shared;

  // Charge the split for any residual prefetch time that A+B would
  // leave for C in the old all-of, and for the entire avoided compaction.
  I previous=0;
  if(i>2) {
    auto line=pages[i-3].line;
    if(joins.count(line))line=joins.at(line);
    previous=integer(line,"end");
  }
  const I slack=std::max<I>(0,a.stop-previous-x-y);
  const I window=overlap(b,c);
  const I gain=fc::schedule::HoldPageTraffic::splitGain(z,window,slack,advance);
  if(std::getenv("FTLPU_GRAPH_PROGRESS"))
    llvm::errs()<<"projection tail binding="<<c.binding<<" service="<<z
                <<" window="<<window<<" old_slack="<<slack
                <<" advance="<<advance<<" estimated_gain="<<gain<<"\n";
  if(gain<=0)return IngressChoice::Shared;
  // Head cut compaction requires a shared opening. Preserve the first
  // pair even when the cost of an individual B is lower.
  if(paging.getValue()=="bandwidth" && i>2 && joins.count(pages[1].line) &&
     joins.at(pages[1].line)==pages.front().line && delta.count(b.stop)) {
    const I pairWindow=overlap(a,b);
    const I pairSlack=std::max<I>(0,a.stop-previous-x);
    const I pairAdvance=delta.at(b.stop);
    const I pairGain=fc::schedule::HoldPageTraffic::splitGain(y,pairWindow,pairSlack,pairAdvance);
    if(std::getenv("FTLPU_GRAPH_PROGRESS"))
      llvm::errs()<<"projection middle binding="<<b.binding<<" service="<<y
                  <<" window="<<pairWindow<<" old_slack="<<pairSlack
                  <<" advance="<<pairAdvance<<" estimated_gain="<<pairGain<<"\n";
    if(pairGain>0)return IngressChoice::Individual;
  }
  return IngressChoice::Tail;
};
