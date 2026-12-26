I wideCandidateFirst(I ni) const {
  if (fc::target::NativeProjectionTiming::fits(s.target) && !projectedColumnProducts())
    return ni-nativeWideSlot(ni);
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

std::string projectedProductSide(I ni, I first) {
  const auto &node=planner.nodes[ni];
  // A narrow final stripe leaves the last physical engine without a
  // WS load. Place the first score of a complete mirrored wave there.
  // The selected hemisphere is frozen in the physical operand runs.
  auto reverseFirstWave=[&]() {
    if(!planner.columnQK || !planner.splitMxmResults || !weightPingPong ||
       wideWaveCapacity()!=4 || first+4>I(planner.nodes.size()))return false;
    if(ni!=first)return text(wideProductReads.at(first)[0].front().home,"hemisphere")=="west";
    const bool value=planner.nodes[first].outputs.front().dtype=="bf16";
    for(const auto &[id,lane]:wideProductLanes)
      if((planner.nodes[id].outputs.front().dtype=="bf16")==value)return false;
    const I width=s.target.memory().bytes_per_word;
    bool narrow=false;
    for(I j=0;j<first;++j) {
      auto &n=planner.nodes[j];
      if(!n.module || n.outputSlots.size()!=1 || !n.outputSlots[0].op)continue;
      auto task=llvm::dyn_cast<fc::tensor::ProjectionTaskOp>(n.outputSlots[0].op);
      if(!task)continue;
      auto cfg=task.getConfig();
      I live=field(cfg,"graph_live_output_columns",0);
      if(cfg.contains("acc_reduction") && field(cfg,"n",0)==4*width &&
         live>2*width && live<=3*width)narrow=true;
    }
    if(!narrow)return false;
    for(I j=first;j<first+4;++j) {
      auto &n=planner.nodes[j];
      if(!n.planarBf16Product || n.inputs.size()!=2 || n.outputs.size()!=1 ||
         n.outputs[0].dtype!=(value?"bf16":"f32") || n.outputs[0].shape.size()!=2 ||
         n.outputs[0].shape[1]!=width || n.outputs[0].shape[0]<=0 ||
         n.outputs[0].shape[0]>width || (!value && n.outputs[0].shape[0]!=width))return false;
      for(I a=0;a<2;++a) {
        auto role=graphNativeReadPorts.find({j,a});
        if(role==graphNativeReadPorts.end() || role->second!="read_mxm_fifo_words")return false;
        for(auto key:n.inputs[a].refs.producers())
          if(key.first<0 || key.first>=first || !cache.count(key) ||
             text(cache.at(key),"hemisphere")!="both")return false;
        if(wideWordReads(n.inputs[a],(j-first)%2?"east":"west").empty())return false;
      }
    }
    return true;
  };
  const bool reverse=reverseFirstWave();
  std::string hemisphere=((ni-first)%2!=I(reverse))?"west":"east";
  // A complete score wave can issue in sequence on the last west
  // engine while the other three engines are occupied by the narrow
  // projection. Exchange a slot with each following balanced wave.
  if(planner.columnFlash && planner.columnQK && planner.splitMxmResults &&
     weightPingPong && wideWaveCapacity()==4 && node.inputs.size()==2 &&
     node.outputs.size()==1 && !wideProductLanes.empty() &&
     text(wideProductReads.at(wideProductLanes.begin()->first)[0].front().home,"hemisphere")=="west") {
    const I width=wideWaveCapacity();
    const bool score=node.outputs.front().dtype=="f32" ||
        (planner.groupedHeadPipeline && node.outputs.front().dtype=="bf16");
    I prior=0;
    for(const auto &[id,l]:wideProductLanes)
      if(id<first && planner.nodes[id].outputs.front().dtype==node.outputs.front().dtype)++prior;
    const I wave=prior/width;
    const bool leading=!prior && reverse && (score || ni-first<width/2);
    const bool repay=!reverse && prior && !(prior%width) &&
        wave<(score?width:width/2) && ni-first==width-1;
    if(planner.groupedOutputPipeline && planner.scoreLookahead && score && (prior || reverse)) {
      // Put complete score waves on the otherwise idle secondary unit
      // of the thin panels. Use the primary units for following waves.
      const I slot=ni-first;
      const I total=llvm::count_if(planner.nodes,[](const auto &n) {
        return n.planarBf16Product && n.outputs.front().dtype=="f32";
      });
      if(total>=2*width*width && total%width==0) {
        // A missing WS column creates slack on the second West unit,
        // not the East units. Spread the remaining work independently
        // across the full machine after feeding that slack.
        const bool leadingScore=node.outputs.front().dtype=="f32";
        const I waves=leadingScore?width:1;
        const bool west=wave<waves || (slot%2==1);
        const auto target=west?"west":"east";
        if(llvm::all_of(node.inputs,[&](const auto &t){return !wideWordReads(t,target).empty();}))
          hemisphere=target;
      } else if(leading || repay) {
        const auto target=leading || (width-1-wave)%2?"west":"east";
        if(llvm::all_of(node.inputs,[&](const auto &t){return !wideWordReads(t,target).empty();}))hemisphere=target;
      }
    } else if(leading || repay) {
      const auto target=leading || (width-1-wave)%2?"west":"east";
      if(llvm::all_of(node.inputs,[&](const auto &t){return !wideWordReads(t,target).empty();}))
        hemisphere=target;
    }
  }
  return hemisphere;
}

void planWideBf16Product(I ni) {
  auto &node=planner.nodes[ni];
  auto &operands=wideProductReads[ni];operands.clear();
  std::vector<mlir::DictionaryAttr> busy;
  node.stagedInputs.assign(node.inputs.size(),false);
  I first=wideCandidateFirst(ni);
  const bool native=fc::target::NativeProjectionTiming::fits(s.target);
  const bool projected=projectedColumnProducts();
  const I locals=std::min<I>(2,s.target.throughput().mxms_per_hemisphere);
  const bool west=native ? ni-first>=locals : (ni-first)%2;
  std::string hemisphere=projected?projectedProductSide(ni,first):(west?"west":"east");
  if (hemisphere=="west" && (llvm::any_of(node.inputs,[&](const Tensor &t){return wideWordReads(t,hemisphere).empty();}) ||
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
  const bool direct=((native && !projected) || node.inputs.size()==2) && !llvm::is_contained(node.stagedInputs,true);
  if (!direct) first=ni;
  wideProductLanes.emplace(ni,WideProductLane{first,ni-first,direct});
  // Prefer independent write ports. Under SRAM pressure the timing pass
  // can serialize aliases using the actual slice intervals.
  const auto drain=native && !projected ? hemisphere : "east";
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
