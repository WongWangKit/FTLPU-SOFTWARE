// Rebalance adjacent full-width reduction trains. A full-width FP32
// column frame leases all reverse streams until its final result. A HOLD
// can launch DMA earlier but only a finite prefix fits without a receiver.
auto balanceReturnLeases=[&]() {
#if __has_include("ftlpu/c2c/ddr_bank_timing.hpp")
  using Traffic=ftlpu::compiler::schedule::HoldPageTraffic;
  using Pair=ftlpu::compiler::schedule::HoldPagePair;
  const auto &ddr=s.target.external_memory();
  const I channels=s.target.memory().hemispheres*s.target.memory().w8a16_weight_slice_count;
  const I word=s.target.memory().bytes_per_word;
  if(!ftlpu::hw::config::kDdrBankTiming || channels<=0 ||
     ddr.dma_fifo_depth_vectors!=I(ftlpu::hw::config::kDmaFifoDepthVectors) ||
     s.target.streams().c2c_streams_per_direction<s.target.memory().w8a16_weight_slice_count ||
     ddr.ddr_read_latency_jitter_cycles || !terminalPageGuard)return;
  std::map<I,I> cuts,rowsById;
  std::map<I,Op> markers;
  std::map<I,mlir::DictionaryAttr> homes;
  for(auto &op:s.function.front()) {
    if(auto line=llvm::dyn_cast<fc::schedule::TimelineOp>(op)) {
      auto name=line.getName();
      if(!name.consume_front("c2c.window.binding:"))continue;
      I id;
      if(!name.consume_back(".page:0") || name.getAsInteger(10,id) ||
         integer(&op,"end")-integer(&op,"start")!=1 ||
         !cuts.emplace(integer(&op,"end"),id).second)return;
      markers[integer(&op,"end")]=&op;
    } else if(auto b=llvm::dyn_cast<fc::schedule::BindingOp>(op)) {
      auto home=b.getPlacement();
      if(b.getAccess()=="input" && field(home,"page_rows") &&
         field(home,"page_count")==1 && field(home,"page_bank_count")==2 &&
         field(home,"page_granularity")==field(home,"page_items_per_slice_group") &&
         (field(home,"page_granularity")==1 || field(home,"page_granularity")==2) &&
         field(home,"page_rows")*channels*word==integer(&op,"bytes") &&
         text(home,"kind")=="w8a16_mxm_weight_striped" &&
         I(slices(home).size())==s.target.memory().w8a16_weight_slice_count) {
        homes[b.getIndex()]=home;
        rowsById[b.getIndex()]=field(home,"page_rows");
      }
    }
  }
  auto transfer=[&](I rows) -> I {
    if(rows<=0)return 0;
    const I bytes=rows*channels*word;
    return std::max(s.target.external_read_transfer_cycles(bytes),
                    ftlpu::compiler::plan::projectionTransferLowerBound(s.target,bytes));
  };
  auto clock=[&](I width,I rows) {
    return Traffic{width,transfer(rows),
                   transfer(rows-fc::plan::projection_transfer::dataRxDepth(ddr)),flight};
  };
  // Preserve physical order, which can differ from the original SSA order.
  std::vector<size_t> order(size);
  std::iota(order.begin(),order.end(),0);
  llvm::sort(order,[&](size_t a,size_t b){return starts[a]<starts[b];});
  if(cuts.size()<3 || order.empty())return;
#include "PrefillHoldSuccessor.inc"
  auto endOf=[&](size_t i){return starts[i]+integer(terminalSumPackets[i].command,"frame_interval");};
  // The emitted envelope includes the last superlane and a trailing
  // edge. The RX guard starts at the final SL0 result.
  auto rx=[&](size_t i,I lo){return endOf(i)-sl-1+terminalPageGuard-lo;};
  auto full=[&](size_t i) {
    const auto &p=terminalSumPackets[i];
    if(!terminalBands.count(p.owner+3))return false;
    std::set<I> streams;
    for(Op m:p.transfers)if(read(m))streams.insert(integer(m,"packed_stream"));
    return I(streams.size())==s.target.streams().streams_per_direction;
  };
  // Limit the search to a suffix of one train and the immediately
  // following train. Later pages and the serial epilogue must not move.
  for(auto it=cuts.begin();it!=cuts.end();++it) {
    auto next=std::next(it);
    if(it==cuts.begin() || next==cuts.end() || next->first>=lastCompute ||
       !rowsById.count(it->second) || !rowsById.count(next->second))continue;
    const I lo=std::prev(it)->first,mid=it->first,hi=next->first;
    auto index=[&](I t) {
      return size_t(std::lower_bound(order.begin(),order.end(),t,
        [&](size_t i,I boundary){return starts[i]<boundary;})-order.begin());
    };
    const size_t a=index(lo),b=index(mid),c=index(hi);
    if(b<=a+1 || b==c || !std::all_of(order.begin()+a,order.begin()+c,full))continue;
    const Pair pair{clock(mid-lo,rowsById.at(it->second)),clock(hi-mid,rowsById.at(next->second))};
    const I before=rx(order[b-1],lo),after=rx(order[c-1],mid);
    if(pair.first.lateness(before)<=0 || pair.second.lateness(after)>=0)continue;
    const V original=starts;
    V best=original;
    auto score=pair.score(before,after);
    for(size_t move=b-1;move>a;--move) {
      // A packet crossing a cut must be independent of all dynamic page
      // queues. Non-migrating accesses still follow their ordinary guards.
      if(llvm::any_of(terminalSumPackets[order[move]].transfers,[&](Op m){
           return dynamicPageSlices.count(integer(m,"slice"));
         }))break;
      starts.assign(size,-1);
      nextIssue.clear();
      cursor=floor;
      bool ok=true;
      for(size_t j=0;j<size;++j) {
        const size_t i=order[j];
        I t=original[i];
        if(j>=move && j<c) {
          cursor=std::max(cursor,original[order[b]]);
          t=earliest(i);
          if(t+available[i].span+terminalPageGuard>hi){ok=false;break;}
        } else if(earliest(i)>t){ok=false;break;}
        place(i,t);
      }
      if(!ok)continue;
      const I left=rx(order[move-1],lo),right=rx(order[c-1],mid);
      if(pair.improves(before,after,left,right) && pair.score(left,right)<score) {
        score=pair.score(left,right);
        if(std::getenv("FTLPU_GRAPH_PROGRESS"))
          llvm::errs()<<"return train "<<mid<<" "<<b-move<<" "<<left<<" "<<right<<"\n";
        best=starts;
      }
    }
    starts=std::move(best);
  }
#endif
};
balanceReturnLeases();
