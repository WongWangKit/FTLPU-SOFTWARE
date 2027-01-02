// At a drained page rendezvous a loaded WS buffer is persistent state.
// Keep the last panel resident and issue its activation at the next
// parameter edge. The next load uses the opposite buffer. Only the
// associated activation, compute, backend and proven returns cross.
void pipelineLoadedPanels() {
  using WS=fc::target::NativeProjectionTiming;
  using Op=mlir::Operation*;
  const I word=s.target.throughput().mxm_rows;
  const I rows=planner.directColumnRows ? planner.columnRows() : word;
  const bool rotary=planner.splitMxmResults &&
      planner.columnQK && rows==s.target.memory().bytes_per_word;
  if((!rotary && (!planner.pipelinedColumns || !planner.independentHalfScales)) ||
     !weightPingPong || !WS::fits(s.target) ||
     s.target.throughput().mxm_weight_buffers!=2 || !graphScheduleEnabled ||
     !graphScheduleBoundary.empty())return;
  struct Epoch {
    I begin=0,stop=0,fifoEnd=0;
    std::vector<Op> tiles,mem;
    std::vector<Op> vectors,fifos;
  };
  // Direct BF16 attention follows the W8 prefix in a mixed program.
  // Never carry a load across a drain, or remap a unit's global ports
  // when a later BF16 or output projection also uses them.
  const bool mixed=rotary && llvm::any_of(planner.nodes,[](const auto &n){
    return n.planarBf16Product;
  });
  I firstDrain=s.cursor,lastDrain=0;
  std::vector<Epoch> pages;
  for(auto &op:s.function.front()) {
    if(auto line=llvm::dyn_cast<fc::schedule::TimelineOp>(op)) {
      if(line.getName().starts_with("c2c.window.binding:"))
        pages.push_back({integer(&op,"start"),integer(&op,"end")});
      if(line.getName().contains("drain.")) {
        if(!mixed)return;
        firstDrain=std::min(firstDrain,integer(&op,"start"));
        lastDrain=std::max(lastDrain,integer(&op,"end"));
      }
    } else if(auto sxm=llvm::dyn_cast<fc::schedule::SxmOp>(op)) {
      auto layout=op.getAttrOfType<mlir::StringAttr>("weight_layout");
      if(!rotary || sxm.getOpcode()!="transpose" || !layout ||
         layout.getValue()!="vector_columns")return;
    } else if(!llvm::isa<fc::schedule::BindingOp,fc::schedule::NativeW8TileOp,
             fc::schedule::MemTransferOp,fc::schedule::NativeVxmFramesOp>(op))return;
    if(op.hasAttr("ready_cycle") || op.hasAttr("weight_ready_cycle"))return;
  }
  if(pages.size()<2 || s.target.throughput().mxms_per_hemisphere<=0)return;
  for(size_t i=1;i<pages.size();++i)
    if(pages[i-1].stop>=pages[i].begin || pages[i].begin>=pages[i].stop)return;
  for(auto &op:s.function.front())if(op.hasAttr("cycle")) {
    auto it=std::upper_bound(pages.begin(),pages.end(),integer(&op,"cycle"),
                             [](I t,const Epoch &p){return t<p.stop;});
    if(it==pages.begin())return;
    auto &p=*std::prev(it);
    if(llvm::isa<fc::schedule::NativeW8TileOp>(op))p.tiles.push_back(&op);
    else if(llvm::isa<fc::schedule::MemTransferOp>(op))p.mem.push_back(&op);
    else if(llvm::isa<fc::schedule::SxmOp>(op)) {
      p.fifos.push_back(&op);
      const I sl=s.target.throughput().tile_rows;
      p.fifoEnd=std::max<I>(p.fifoEnd,integer(&op,"cycle")+
          ftlpu::sxm_fifo::first_output_cycle(word,sl)+word+sl-1);
    } else p.vectors.push_back(&op);
  }
  const auto at=[](Op o){return integer(o,"cycle");};
  const auto compute=[&](Op o){return at(o)+integer(o,"compute_offset");};
  const I lead=WS::computeOffset(word);
  std::map<I,I> shifts;
  std::map<Op,I> delayed;
  const I perSide=s.target.throughput().mxms_per_hemisphere;
  const I flight=physicalStreamFlight();
  const auto backend=[](Op o){return o->getAttrOfType<mlir::StringAttr>("backend").getValue();};
  const auto flag=[](Op o,llvm::StringRef key){return o->getAttrOfType<mlir::BoolAttr>(key).getValue();};
  using Port=std::pair<I,I>;
  std::map<I,I> extensions;
  struct Suffix { I start,end,delay; };
  std::vector<Suffix> suffixes;
  // Result routing is fixed per physical MXM for the entire invocation.
  // Index the original consumers before attempting any cut. A new lane
  // must be usable even at the cuts that stay in their original epoch.
  std::map<I,I> resultRoutes;
  std::map<Op,I> resultConsumers;
  std::set<I> forbiddenReturns;
  bool canRoute=rotary && !mixed && llvm::any_of(planner.nodes,[](const auto &n){
    return n.gatheredFifo && n.activationWindow>=0;
  });
  if(canRoute)for(const auto &page:pages) {
    for(auto tile:page.tiles)if(backend(tile)=="acc_out") {
      if(!flag(tile,"bf16_output") || integer(tile,"tokens")!=rows)canRoute=false;
      const I base=integer(tile,"result_stream");
      const I side=integer(tile,"unit_id")/perSide;
      const I stamp=compute(tile)+WS::resultOffset();
      std::set<I> matched;
      for(auto op:page.mem) {
        auto m=llvm::cast<fc::schedule::MemTransferOp>(op);
        I id=m.getPackedStream();
        if(m.getHemisphere()==side && id>=base && id<base+2 &&
           m.getOpcode()=="write" && at(op)==stamp+WS::writeOffset(m.getSlice())) {
          if(m.getRepeatCount()!=rows || m.getRepeatInterval()!=1 ||
             integer(op,"wave_count")!=1 || integer(op,"group_count")!=1 ||
             !matched.insert(id).second || !resultConsumers.emplace(op,base).second)
            canRoute=false;
        }
        I end=at(op)+(m.getRepeatCount()-1)*I(m.getRepeatInterval())+1+
              (integer(op,"wave_count")-1)*integer(op,"wave_interval")+
              (integer(op,"group_count")-1)*integer(op,"group_interval");
        if(m.getOpcode()!="read" || op->hasAttr("delay3") ||
           (at(op)<stamp+rows+flight && end+flight>compute(tile)))
          forbiddenReturns.insert(id);
      }
      if(matched.size()!=2)canRoute=false;
    }
    for(auto op:page.mem) {
      auto m=llvm::cast<fc::schedule::MemTransferOp>(op);
      if(m.getOpcode()!="read")forbiddenReturns.insert(m.getPackedStream());
    }
  }
  std::map<Op,I> delayedCaptures;
  std::map<I,I> delayedNodes;
  #include "ProjectionEpochCaptures.inc"
  auto tryCarry=[&](const Epoch &p,Epoch &q,I nextBegin,bool terminalReturn,
                    bool grouped) {
    if(p.tiles.empty() || q.tiles.empty() || perSide<=0)return;
    I tail=0,head=q.stop+lead;
    for(auto op:p.tiles)tail=std::max(tail,compute(op));
    for(auto op:q.tiles)head=std::min(head,at(op));
    if(head<=q.stop || head>q.stop+WS::launch)return;
    std::map<I,Op> pending,first;
    I prior=0;
    for(auto op:p.tiles) {
      if(integer(op,"tokens")!=rows || integer(op,"compute_offset")<lead ||
         integer(op,"compute_offset")>lead+1 || op->hasAttr("second_scale_at"))return;
      if(compute(op)!=tail){prior=std::max(prior,compute(op));continue;}
      if(!pending.emplace(integer(op,"unit_id"),op).second)return;
    }
    if(!prior || tail-prior<rows || tail-prior>std::max(rows,lead+1))return;
    for(auto op:q.tiles) {
      if(op->hasAttr("second_scale_at"))return;
      if(at(op)<=head+1 && !first.emplace(integer(op,"unit_id"),op).second)return;
    }
    const auto last=pending.begin()->second;
    const I sr=integer(last,"activation_stream");
    const bool output=backend(last)=="acc_out";
    // Cross an ACC chain boundary only if the following page has
    // independent work. Its consumers and return buses are checked below.
    // A pure FP32 output stripe can retire on its original return
    // ports while the next independent Store fills the other buffer.
    // Unlike a BF16 handoff to NVX3, there are no vector readers or
    // passive routes in this pair of epochs.
    const bool splitDrain=rotary && output && !terminalReturn;
    // A full attention invocation also uses these physical result
    // routes for DirectOut. Keep their identities, and move the
    // successor's closed FIFO consumers behind the retained drain.
    const bool retainRoutes=splitDrain && mixed && planner.columnQK &&
        p.stop<firstDrain && nextBegin<firstDrain && !q.fifos.empty();
    if(splitDrain && !canRoute && !retainRoutes)return;
    if(!output && backend(last)!="acc_store")return;
    std::set<Port> inputs;
    std::map<Port,I> outputs;
    std::set<bool> flips;
    for(auto [u,op]:pending) {
      if(integer(op,"activation_stream")!=sr || backend(op)!=backend(last) ||
          (splitDrain && !flag(op,"bf16_output")))return;
      for(I b=0;b<2;++b)inputs.emplace(u/perSide,sr+b);
      if(output)
        for(I b=0;b<(flag(op,"bf16_output")?2:4);++b)
          if(!outputs.emplace(Port{u/perSide,integer(op,"result_stream")+b},0).second)return;
      if(!first.count(u)) {
        if(!output || llvm::any_of(q.tiles,[&](Op t){return integer(t,"unit_id")==u;}))return;
        continue;
      }
      auto next=first.at(u);
      if(integer(next,"tokens")!=rows || compute(next)<head+lead || compute(next)>head+lead+1 ||
         integer(next,"activation_stream")!=sr)return;
      if(grouped) {
        // A different, already validated context starts (or resumes)
        // while the previous panel retires. No ACC row changes owner.
        const I a=integer(op,"accumulator_row"),b=integer(next,"accumulator_row");
        if((a+rows>b && b+rows>a) ||
           (backend(next)!="acc_store" && backend(next)!="store"))return;
      } else if(output) {
        if(backend(next)!="store")return;
      } else if(op->getAttr("accumulator_row")!=next->getAttr("accumulator_row") ||
                (backend(next)!="acc_store" && backend(next)!="acc_out"))return;
      flips.insert(flag(op,"buffer")==flag(next,"buffer"));
    }
    // A narrow successor may use only the other unit. No buffer
    // selection needs to change if the two unit sets are disjoint.
    if(flips.size()>1)return;
    // The last projection may feed a single local column and its
    // mirrors. Carry that closed suffix intact into a read-only epoch.
    Op column=nullptr;
    for(auto op:p.vectors)if(at(op)>=tail) {
      // Independent NVX3 work may finish after the final activation.
      // Leave it before the cut and charge the full frame to drained.
      if(rotary && (!output || retainRoutes))continue;
      if(splitDrain || !output || column || !op->hasAttr("ftlpu.column_program") ||
         integer(op,"frames")!=1 || !q.vectors.empty())return;
      column=op;
    }
    const I originalHead=head;
#ifdef FTLPU_EXPERIMENTAL_PAGE_HOLD
    // Issue the first fresh parameter while the retained panel is
    // completing its dequantization. The alternate buffer is free.
    if (!output && !column && ftlpu::rtl::Config::accumulator_banks==2 &&
        ftlpu::rtl::Config::read_to_write%2 && !(rows%2)) {
      const I reuse=lead+1+rows+1-WS::loadOffset-ftlpu::rtl::Config::dequant_stages;
      const I step=std::max<I>(rows,2*((reuse+3)/4));
      I firstCompute=head+lead+1;
      for(auto [u,t]:first)firstCompute=std::min(firstCompute,compute(t));
      if(firstCompute>head+step)head=firstCompute-step;
    }
#endif
    // The next panel may not start on the same MXM until every row
    // of the retained panel has issued. A long sweep can exceed lead.
    for(auto [u,t]:first)
      if(pending.count(u) && compute(t)<head+rows)return;
    // The page window already drains the full fabric. Pack up to its
    // leading edge using the exact last retained issue, including the
    // backend, rather than adding a second refill/flight before the guard.
    I drained=std::max<I>(p.fifoEnd,prior+rows+fc::matmul::backend_offset());
    for(auto op:p.vectors)if(op!=column)
      drained=std::max(drained,at(op)+integer(op,"frame_interval"));
    // A completed two-run half swap stays entirely in the old epoch.
    // Account for the second run, including its repeat interval.
    auto completedSwap=[&](Op op) {
      auto m=llvm::cast<fc::schedule::MemTransferOp>(op);
      return (splitDrain || (rotary && mixed && !output && p.stop<firstDrain)) &&
             integer(op,"group_count")==1 && integer(op,"wave_count")==2 &&
             m.getOpcode()=="read" && !op->hasAttr("delay3") &&
             m.getPackedStream()!=sr && m.getPackedStream()!=sr+1 &&
             integer(op,"wave_interval")>0 &&
             at(op)+integer(op,"wave_interval")+
                 (m.getRepeatCount()-1)*I(m.getRepeatInterval())+1<=tail;
    };
    for(auto op:p.mem) {
      if(completedSwap(op))continue;
      auto m=llvm::cast<fc::schedule::MemTransferOp>(op);
      if(integer(op,"group_count")!=1 || integer(op,"wave_count")!=1)return;
      const I id=m.getPackedStream();
      if(m.getOpcode()=="read" && (id==sr || id==sr+1) &&
         at(op)+WS::hop(m.getSlice())==tail)continue;
      if(at(op)>=tail && m.getOpcode()=="write" && outputs.count({m.getHemisphere(),id}))continue;
      if(column && at(op)>=tail+rows+WS::resultOffset())continue;
      drained=std::max<I>(drained,at(op)+(m.getRepeatCount()-1)*I(m.getRepeatInterval())+1);
    }
    const I advance=q.begin-drained;
    if(advance<=0)return;
    if(prior+rows+fc::matmul::backend_offset()>drained || tail>drained)return;
    const I delay=head-tail-advance;
    if(delay<=0)return;
    std::vector<Op> moved;
    std::map<Port,std::map<I,I>> spans;
    I finish=head+rows,returnEnd=finish;
    I suffixStart=q.begin;
    std::set<I> suffixStreams;
    for(auto op:p.vectors) {
      if(column==op)finish=std::max(finish,at(op)+integer(op,"frame_interval")+head-tail);
      else if(at(op)+integer(op,"frame_interval")>drained)return;
    }
    // Reconstruct each result byte at its source edge, not at a common
    // MEM time. Four independent 80-row destinations are legal too.
    for(auto op:p.mem) {
      if(completedSwap(op))continue;
      auto m=llvm::cast<fc::schedule::MemTransferOp>(op);
      if(integer(op,"group_count")!=1 || integer(op,"wave_count")!=1)return;
      const I id=m.getPackedStream(),count=m.getRepeatCount();
      const Port port{m.getHemisphere(),id};
      bool activation=m.getOpcode()=="read" && (id==sr || id==sr+1) &&
                      at(op)+WS::hop(m.getSlice())==tail;
      if(activation) {
        if(count!=rows || at(op)+head-tail<=q.stop || !inputs.erase(port))return;
      } else if(at(op)>=tail && m.getOpcode()=="write" && outputs.count(port)) {
        I row=at(op)-tail-WS::resultOffset()-WS::writeOffset(m.getSlice());
        if(row<0 || row+count>rows)return;
        if(!spans[port].emplace(row,count).second)return;
        returnEnd=std::max(returnEnd,at(op)+head-tail+count);
      } else if(column && at(op)>=tail+rows+WS::resultOffset()) {
        if(count!=rows || op->hasAttr("delay3"))return;
        suffixStart=std::min(suffixStart,at(op));
        suffixStreams.insert(id);
      } else {
        if(at(op)+(count-1)*I(m.getRepeatInterval())>=drained)return;
        continue;
      }
      if(m.getRepeatInterval()!=1 || op->hasAttr("address_binding") ||
         dynamicPageSlices.count(m.getSlice()))return;
      finish=std::max(finish,at(op)+head-tail+count);
      moved.push_back(op);
    }
    if(!inputs.empty())return;
    // Late rows may remain on the old page only when they neither
    // consume a delayed result nor replace a pending activation row.
    if(retainRoutes)for(auto op:p.mem) {
      if(llvm::is_contained(moved,op))continue;
      auto m=llvm::cast<fc::schedule::MemTransferOp>(op);
      for(auto r:moved) {
        auto a=llvm::cast<fc::schedule::MemTransferOp>(r);
        if(at(op)<at(r) || a.getHemisphere()!=m.getHemisphere() ||
           a.getSlice()!=m.getSlice() || a.getBank()!=m.getBank())continue;
        if(a.getOpcode()!="read" || m.getOpcode()!="read")return;
      }
    }
    // Consume every normalized output edge once, including split drains.
    for(auto &[port,end]:outputs) {
      for(auto [row,count]:spans[port]) {
        if(row!=end)return;
        end+=count;
      }
      if(end!=rows)return;
    }
    if(finish+flight>nextBegin-lead-1)return;
    #include "AdvanceCarryPrefix.inc"
    std::set<Op> captures;
    std::map<Op,I> lines;
    I captureDelay=0,captureEnd=0;
    std::optional<PanelFit> adjusted;
    if(retainRoutes) {
      if(earlierOps.empty())adjusted=fitPanelCaptures(q,nextBegin,moved,head-tail);
      else {
        auto proof=q;
        std::erase_if(proof.mem,[&](Op op){return earlierOps.count(op)!=0;});
        std::erase_if(proof.vectors,[&](Op op){return earlierOps.count(op)!=0;});
        adjusted=fitPanelCaptures(proof,nextBegin,moved,head-tail);
        if(!adjusted)return;
      }
      if(adjusted) {
        captureEnd=adjusted->end;
        lines=adjusted->lines;
        for(auto [op,offset]:adjusted->delta)if(!lines.count(op))captures.insert(op);
      } else {
        #include "RetainedPanelCapture.inc"
      }
    }
    if(!splitDrain)
      for(auto op:q.vectors)if(at(op)<finish+flight && output)return;
    for(auto op:q.mem) {
      if(captures.count(op) || earlierOps.count(op))continue;
      if(at(op)>=finish+flight)continue;
      auto m=llvm::cast<fc::schedule::MemTransferOp>(op);
      const I id=m.getPackedStream();
      // A multi-run half-swap is independent of the carried activation
      // if it has disjoint physical queues and no common stream.
      if(integer(op,"group_count")!=1 || integer(op,"wave_count")!=1) {
        if(!rotary || id==sr || id==sr+1 || m.getOpcode()!="read")return;
        for(auto r:moved) {
          auto a=llvm::cast<fc::schedule::MemTransferOp>(r);
          if(a.getHemisphere()==m.getHemisphere() && a.getSlice()==m.getSlice() &&
             a.getBank()==m.getBank())return;
        }
        continue;
      }
      if(id==sr || id==sr+1) {
        if(m.getOpcode()!="read" || at(op)+WS::hop(m.getSlice())<originalHead+lead)return;
      }
      if(outputs.count({m.getHemisphere(),id}) || suffixStreams.count(id) ||
         (column && m.getOpcode()!="read"))return;
      for(auto r:moved) {
        auto a=llvm::cast<fc::schedule::MemTransferOp>(r);
        if(a.getHemisphere()!=m.getHemisphere() || a.getSlice()!=m.getSlice() ||
           a.getBank()!=m.getBank())continue;
        if(m.getOpcode()!="read" || at(op)<at(r)+head-tail+I(a.getRepeatCount())+
           (a.getOpcode()=="write"?flight:0))return;
      }
    }
    if(splitDrain && !retainRoutes) {
      // The VXM will read the scaled operands later in this epoch. Reuse
      // only reverse pairs with a proven idle prefix for the MXM return.
      // Keep the complete C2C lease and never share a bus between units.
      const I reverse=s.target.streams().streams_per_direction;
      if(reverse!=32 || s.target.throughput().mxm_result_streams!=4)return;
      std::set<I> late,used,busy=forbiddenReturns;
      for(auto op:q.mem) {
        auto m=llvm::cast<fc::schedule::MemTransferOp>(op);
        I id=m.getPackedStream();
        if(id<reverse)continue;
        used.insert(id);
        if(at(op)<finish+flight || m.getOpcode()!="read")busy.insert(id);
        else late.insert(id);
      }
      if(I(used.size())+s.target.streams().c2c_streams_per_direction>reverse)return;
      std::map<I,I> routes;
      for(auto [u,op]:pending) {
        const I id=integer(op,"result_stream");
        if(routes.count(id))continue;
        // Distinct aligned output bases on the native MXM result bus.
        for(I r=reverse;r+1<2*reverse;r+=s.target.throughput().mxm_result_streams) {
          if(resultRoutes.count(id) && resultRoutes.at(id)!=r)continue;
          if(!late.count(r) || !late.count(r+1) || busy.count(r) || busy.count(r+1))continue;
          routes[id]=r;
          busy.insert(r);busy.insert(r+1);
          break;
        }
        if(!routes.count(id))return;
      }
      for(auto op:moved) {
        auto m=llvm::cast<fc::schedule::MemTransferOp>(op);
        if(m.getOpcode()!="write")continue;
        const I id=m.getPackedStream();
        if(!routes.count(id-id%2))return;
      }
      if(resultRoutes.empty()) {
        for(auto &page:pages)for(auto tile:page.tiles)
          if(!routes.count(integer(tile,"result_stream")))return;
        resultRoutes=routes;
      }
    }
    if(column) {
      if(suffixStart>=at(column) || suffixStart+head-tail<returnEnd+flight ||
         returnEnd-head+tail>at(column))return;
      suffixes.push_back({returnEnd-head+tail,q.begin,delay});
      delayed[column]=delay;
    }
    shifts[q.begin]=advance;
    // Commit only after the unchanged return, capture and page proofs
    // have all succeeded. Retiming before remap gives each operation
    // and its published interval the same physical page owner.
    if(!earlierOps.empty()) {
      for(auto [op,d]:packetDelta)s.set(op,"cycle",at(op)+d);
      for(auto [line,d]:earlierLines)for(auto key:{"start","end"})
        s.set(line,key,integer(line,key)+d);
      std::erase_if(q.mem,[&](Op op){return earlierOps.count(op)!=0;});
      std::erase_if(q.vectors,[&](Op op){return earlierOps.count(op)!=0;});
      for(auto entries:{&nodeRanges,&physicalPlacements,&s.transportDomains})
        for(auto &r:*entries)if(auto obj=r.getAsObject()) {
          auto node=obj->getInteger("node"),start=obj->getInteger("start");
          I d=0;
          if(node && earlierFrames.count(*node))d=earlierFrames.at(*node);
          else if(start && earlierCopies.count(*start) &&
                  (entries==&s.transportDomains || obj->getString("role").value_or("")=="transfer"))
            d=earlierCopies.at(*start);
          if(d)for(auto key:{"start","end","nominal_start","nominal_end"})
            if(auto n=obj->getInteger(key))(*obj)[key]=*n+d;
        }
    }
    if(retainRoutes) {
      for(auto op:captures)delayed[op]=adjusted?adjusted->delta.at(op):captureDelay;
      for(auto [line,id]:lines) {
        const I amount=adjusted?adjusted->delta.at(line):captureDelay;
        delayedCaptures[line]=amount;
        delayedNodes[id]+=amount;
      }
      q.fifoEnd=std::max(q.fifoEnd,captureEnd);
    }
    extensions[p.stop]=returnEnd-advance;
    for(auto [u,op]:pending)delayed[op]=delay;
    for(auto r:moved)delayed[r]=delay;
    // Invert the whole next load/compute sequence as one transaction.
    if(flips.count(true))
      for(auto op:q.tiles)
        op->setAttr("buffer",mlir::BoolAttr::get(op->getContext(),!flag(op,"buffer")));
  };
  // Once the direct products have drained, the output projection
  // can carry its own K panels. Leave a fresh Store page between
  // the last mixed epoch and the first eligible pair.
  auto pure=[&](const Epoch &p) {
    return !p.tiles.empty() && p.vectors.empty() && !p.fifoEnd &&
      llvm::all_of(p.tiles,[&](Op op) {
        return !op->hasAttr("weight_format") && backend(op)!="direct_out";
      });
  };
  std::set<size_t> groupedCuts,separateCuts;
  #include "GroupedPanelCarry.inc"
  auto outputChain=[&](size_t i) {
    if(i<2 || pages[i-1].begin<=lastDrain || !pure(pages[i-2]) ||
       !pure(pages[i-1]) || !pure(pages[i]))return false;
    return llvm::all_of(pages[i-1].tiles,[&](Op op){
      return backend(op)=="store" || backend(op)=="acc_store";
    }) && llvm::all_of(pages[i].tiles,[&](Op op){
      return backend(op)=="acc_store" || backend(op)=="acc_out";
    });
  };
  auto terminalReturn=[&](size_t i) {
    if(!mixed || i+1>=pages.size() || pages[i-1].begin<=lastDrain ||
       !pure(pages[i-1]) || !pure(pages[i]) || !pure(pages[i+1]))return false;
    const auto &p=pages[i-1],&q=pages[i];
    if(!llvm::any_of(p.tiles,[&](Op op){return backend(op)=="acc_out";}))return false;
    if(!llvm::all_of(p.tiles,[&](Op op){
         return backend(op)=="acc_store" ||
                (backend(op)=="acc_out" && !flag(op,"bf16_output"));
       }))return false;
    return llvm::all_of(q.tiles,[&](Op op){
      return backend(op)=="store" || backend(op)=="acc_store";
    }) && llvm::all_of(q.mem,[&](Op op){
      return llvm::cast<fc::schedule::MemTransferOp>(op).getOpcode()=="read";
    });
  };
  for(size_t i=1;i<pages.size();++i) {
    const bool grouped=groupedCuts.count(i);
    if(separateCuts.count(i))continue;
    const bool retiring=terminalReturn(i) || grouped;
    if(!mixed || (i+1<pages.size() && pages[i+1].begin<firstDrain) || outputChain(i) || retiring)
      tryCarry(pages[i-1],pages[i],i+1<pages.size()?pages[i+1].begin:s.cursor,retiring,grouped);
    // A capture may have cleared the tail even if a following vector
    // owns one of the drain queues. Leave the matrix train on its page
    // in that case and shorten only the proven empty suffix.
    const auto &p=pages[i-1];
    const I cut=pages[i].begin;
    if(repacked.count(cut) && !shifts.count(cut)) {
      const I sl=s.target.throughput().tile_rows;
      I drained=p.fifoEnd;
      for(Op op:p.tiles)
        drained=std::max<I>(drained,compute(op)+rows+fc::matmul::backend_offset());
      for(Op op:p.vectors)
        drained=std::max<I>(drained,at(op)+integer(op,"frame_interval")+flight);
      for(Op op:p.mem) {
        auto m=llvm::cast<fc::schedule::MemTransferOp>(op);
        I end=at(op)+(m.getRepeatCount()-1)*I(m.getRepeatInterval())+1+
            (integer(op,"wave_count")-1)*integer(op,"wave_interval")+
            (integer(op,"group_count")-1)*integer(op,"group_interval");
        if(auto it=delayed.find(op);it!=delayed.end())end+=it->second;
        drained=std::max<I>(drained,end+(op->hasAttr("delay3")?3:1)*(sl-1)+physicalIcuRefill());
      }
      if(drained<cut)shifts[cut]=cut-drained;
    }
  }
  if(shifts.empty() && repacked.empty())return;
  if(!resultRoutes.empty()) {
    for(auto &page:pages)for(auto tile:page.tiles)
      s.set(tile,"result_stream",resultRoutes.at(integer(tile,"result_stream")));
    for(auto [op,base]:resultConsumers)
      s.set(op,"packed_stream",resultRoutes.at(base)+integer(op,"packed_stream")-base);
  }
  I total=0;
  for(auto &[cut,delta]:shifts)delta=total+=delta;
  auto remap=[&](I t) {
    auto it=shifts.upper_bound(t);
    return it==shifts.begin()?t:t-std::prev(it)->second;
  };
  auto metadataTime=[&](I t) {
    for(auto &suffix:suffixes)
      if(t>=suffix.start && t<suffix.end)return remap(t)+suffix.delay;
    return remap(t);
  };
  auto extendedEnd=[&](I begin,I end) {
    auto it=extensions.upper_bound(begin);
    if(it==extensions.begin())return metadataTime(end);
    auto [stop,last]=*std::prev(it);
    if(begin-stop>WS::launch)return metadataTime(end);
    return std::max(metadataTime(end),remap(stop)+last-stop);
  };
  std::set<std::string> projections;
  for(auto &op:s.function.front()) {
    if(auto line=llvm::dyn_cast<fc::schedule::TimelineOp>(op)) {
      auto name=line.getName();
      I start=integer(&op,"start"),end=integer(&op,"end");
      if(auto it=delayedCaptures.find(&op);it!=delayedCaptures.end()) {
        s.set(&op,"start",remap(start)+it->second);
        s.set(&op,"end",remap(end)+it->second);
        continue;
      }
      if(name.consume_back(".linear_projection")) {
        projections.insert(name.str());
        end=extendedEnd(start,end);
      } else end=metadataTime(end);
      s.set(&op,"end",end);
      s.set(&op,"start",metadataTime(start));
      continue;
    }
    if(op.hasAttr("cycle"))s.set(&op,"cycle",remap(integer(&op,"cycle")));
    if(auto it=delayed.find(&op);it!=delayed.end()) {
      auto key=op.hasAttr("compute_offset")?"compute_offset":"cycle";
      s.set(&op,key,integer(&op,key)+it->second);
    }
  }
  std::set<I> projectionNodes;
  auto update=[&](llvm::json::Array &records) {
    for(auto &record:records)if(auto obj=record.getAsObject()) {
      auto id=obj->getInteger("node");
      if(auto name=obj->getString("name"))
        if(id && projections.count(name->str()))projectionNodes.insert(*id);
      bool projection=id && projectionNodes.count(*id);
      if(id && delayedNodes.count(*id)) {
        for(auto key:{"start","end","nominal_start","nominal_end"})
          if(auto t=obj->getInteger(key))(*obj)[key]=remap(*t)+delayedNodes.at(*id);
        if(auto t=obj->getInteger("serial_start")) {
          const I serial=remap(*t);
          (*obj)["serial_start"]=serial;
          if(auto begin=obj->getInteger("start"))(*obj)["advanced_by"]=serial-*begin;
        }
        continue;
      }
      for(auto key:{"nominal_end","end"})if(auto end=obj->getInteger(key)) {
        auto start=obj->getInteger(llvm::StringRef(key)=="end"?"start":"nominal_start");
        (*obj)[key]=projection && start?extendedEnd(*start,*end):metadataTime(*end);
      }
      for(auto key:{"start","serial_start","nominal_start"})
        if(auto t=obj->getInteger(key))(*obj)[key]=metadataTime(*t);
    }
  };
  update(nodeRanges);update(physicalPlacements);update(s.transportDomains);
  s.cursor=remap(s.cursor);
}
