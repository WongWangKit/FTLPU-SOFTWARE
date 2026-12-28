// Shift a page rendezvous by at most one FIFO payload at peak rate.
// This advances only the next DMA event. The runtime still derives the RX
// event from every physical SR and MEM lease, including old-page reads.
auto prefillSuccessor=[&]() {
  const I credits=std::min<I>(ddr.ddr_request_queue_depth,
      channels*fc::plan::projection_transfer::dataRxDepth(ddr));
  const I lead=Traffic::prefill(credits,word,ddr.lpu_clock_mhz,ddr.ddr_peak_bandwidth_mbytes_per_second);
  if(!lead || mixedWeightSources.empty())return;
  // Only short pages with a full transfer's worth of spare time. After
  // the first terminal reduction the full-width trains own the RX lanes.
  I consumed=0;
  for(auto it=std::next(cuts.begin());it!=cuts.end();++it) {
    auto next=std::next(it);
    if(next==cuts.end() || it->first>=starts[order.front()])break;
    const I previous=std::prev(it)->first,stop=it->first,proposed=stop-lead;
    if(previous==consumed || !rowsById.count(it->second) || !rowsById.count(next->second) ||
       !rowsById.count(std::prev(it)->second) || proposed<=previous+terminalPageGuard)continue;
    const I currentRows=rowsById.at(it->second),following=rowsById.at(next->second);
    if(following*channels<credits ||
       !Traffic::canAdvance(stop-previous,transfer(currentRows),next->first-stop,
                            transfer(following),lead,terminalPageGuard))continue;
    auto home=homes.at(it->second);
    auto bank=field(home,"bank");
    const auto parts=slices(home);
    if(bank==field(homes.at(next->second),"bank") ||
       bank==field(homes.at(std::prev(it)->second),"bank") ||
       parts!=slices(homes.at(next->second)) || parts!=slices(homes.at(std::prev(it)->second)))continue;
    // Estimate banked service independently of the safety proof.
    const I estimate=fc::plan::projectionTransferGuardCycles(s.target,currentRows*channels*word);
    if(estimate+terminalPageGuard>proposed-previous)continue;
    bool safe=true;
    for(auto &op:s.function.front()) {
      if(llvm::isa<fc::schedule::NativeVxmFramesOp>(op)) {
        // Also protect the return path when a preceding column program
        // consumes every SR eligible for RX on this target.
        if(!op.hasAttr("ftlpu.column_program") ||
           (at(&op)<stop && at(&op)+integer(&op,"frame_interval")+terminalPageGuard>proposed))safe=false;
      } else if(llvm::isa<fc::schedule::MemTransferOp>(op) && at(&op)<stop &&
                integer(&op,"bank")==bank && llvm::is_contained(parts,integer(&op,"slice"))) {
        I last=at(&op)+length(&op)+(op.hasAttr("delay3")?3:1)*(sl-1);
        if(last+flight>proposed)safe=false;
      }
      if(!safe)break;
    }
    if(!safe)continue;
    Op marker=markers.at(stop);
    s.set(marker,"start",proposed-1);
    s.set(marker,"end",proposed);
    if(std::getenv("FTLPU_GRAPH_PROGRESS"))
      llvm::errs()<<"prefill HOLD "<<stop<<" -> "<<proposed<<" service "<<estimate<<"\n";
    consumed=stop;
  }
};
prefillSuccessor();
