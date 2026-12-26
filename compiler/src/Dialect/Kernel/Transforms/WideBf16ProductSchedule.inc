I wideCandidateFirst(I ni) const {
  if (fc::target::NativeProjectionTiming::fits(s.target)) return ni-nativeWideSlot(ni);
  auto prev=wideProductLanes.find(ni-1);
  if (prev==wideProductLanes.end() || !prev->second.direct || planner.nodes[ni].inputs.size()!=2)
    return ni;
  const I first=prev->second.first;
  if (ni-first>=wideWaveCapacity()) return ni;
  for (const auto &in:planner.nodes[ni].inputs)
    for (const auto &producer:in.refs.producers()) if (producer.first>=first) return ni;
  return first;
}

// Resolve a logical matrix into consecutive arrival beats at the MXM. A
// change of producer, bank or address stride starts a new physical READ3D.
WideWordReads wideWordReads(const Tensor &input,const std::string &hemisphere) {
  WideWordReads runs;
  const I word=s.target.memory().bytes_per_word;
  if (input.external() || input.shape.size()!=2 || input.shape[1]!=word) return {};
  for (I beat=0;beat<input.shape[0];++beat) {
    const auto r=input.refs[beat*word];
    auto found=cache.find({r.node,r.output});
    if (r.node<0 || found==cache.end()) return {};
    auto home=found->second;
    const auto &source=planner.nodes[r.node].outputs[r.output];
    if (source.shape.size()!=2 || source.shape[1]!=word || r.index%word ||
        text(home,"kind")!="fp16_pair_planar" ||
        (text(home,"hemisphere")!="both" && text(home,"hemisphere")!=hemisphere) ||
        slices(home).size()!=2 || field(home,"address_stride")!=1 || field(home,"bank_tile_rows") ||
        home.get("planar_read") || home.get("storage_shape") || home.get("storage_offset") ||
        r.index/word>=field(home,"instruction_count")) return {};
    for (I lane=1;lane<word;++lane) {
      const auto next=input.refs[beat*word+lane];
      if (next.node!=r.node || next.output!=r.output || next.index!=r.index+lane) return {};
    }
    home=s.change(home,J{{"hemisphere",hemisphere}});
    const I address=field(home,"base_row")+r.index/word;
    if (!runs.empty() && runs.back().home==home) {
      auto &run=runs.back();
      const I delta=address-run.address;
      if (run.count==1 && delta>=0) run.stride=delta;
      if (delta==run.count*run.stride) {++run.count;continue;}
    }
    runs.push_back({home,beat,address,1,1});
  }
  return runs;
}

void planWideBf16Product(I ni) {
  auto &node=planner.nodes[ni];
  auto &operands=wideProductReads[ni];operands.clear();
  std::vector<mlir::DictionaryAttr> busy;
  node.stagedInputs.assign(node.inputs.size(),false);
  I first=wideCandidateFirst(ni);
  const bool native=fc::target::NativeProjectionTiming::fits(s.target);
  const I locals=std::min<I>(2,s.target.throughput().mxms_per_hemisphere);
  const bool west=native ? ni-first>=locals : (ni-first)%2;
  std::string hemisphere=west?"west":"east";
  if (west && (llvm::any_of(node.inputs,[&](const Tensor &t){return wideWordReads(t,hemisphere).empty();}) ||
      graphNativeReadPorts.at({ni,0})!="read_mxm_fifo_words" ||
      graphNativeReadPorts.at({ni,1})!="read_mxm_fifo_words")) {
    first=ni;
    hemisphere="east";
  }
  for (I i=0;i<I(node.inputs.size());++i) {
    const auto &input=node.inputs[i];
    auto role=graphNativeReadPorts.at({ni,i});
    auto reads=role=="read_mxm_fifo_words"?wideWordReads(input,hemisphere):WideWordReads{};
    if (reads.empty() && role=="read_mxm_fifo_words")
      throw GraphSramAllocationFailure("cannot bind planned MXM FIFO word reads at "+node.name);
    if (reads.empty()) {
      const Key scratch{ni,-1-i};last[scratch]=ni;
      auto home=allocate(scratch,input,"east",1);
      node.stagedInputs[i]=true;
      reads.push_back({home,0,field(home,"base_row"),input.shape[0],1});
    }
    node.in.push_back(reads.front().home);
    for (const auto &run:reads) if (!llvm::is_contained(busy,run.home)) busy.push_back(run.home);
    operands.push_back(std::move(reads));
  }
  const bool direct=(native || node.inputs.size()==2) && !llvm::is_contained(node.stagedInputs,true);
  if (!direct) first=ni;
  wideProductLanes.emplace(ni,WideProductLane{first,ni-first,direct});
  // Prefer independent write ports. Under SRAM pressure the timing pass
  // can serialize aliases using the actual slice intervals.
  const auto drain=native?hemisphere:"east";
  auto waveBusy=busy;
  for (I peer=first;peer<ni;++peer) {
    waveBusy.push_back(planner.nodes[peer].out.front());
    for (const auto &operand:wideProductReads.at(peer))
      for (const auto &r:operand) waveBusy.push_back(r.home);
  }
  if (ni>first) {
    try {
      node.out.push_back(allocate({ni,0},node.outputs[0],drain,1,{},waveBusy));
      return;
    } catch (const GraphSramAllocationFailure &) {}
  }
  node.out.push_back(allocate({ni,0},node.outputs[0],drain,1,{},busy));
}
