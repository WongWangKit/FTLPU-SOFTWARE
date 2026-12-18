struct WideWordRun { mlir::DictionaryAttr home; I beat,address,count,stride; };
using WideWordReads=std::vector<WideWordRun>;
std::map<I,std::vector<WideWordReads>> wideProductReads;
struct WideProductLane { I first, slot; bool direct; };
std::map<I,WideProductLane> wideProductLanes;
I wideWaveStart=0;
using WidePort=std::pair<I,I>; // physical hemisphere and MEM slice
using WideAccess=std::tuple<WidePort,I,I>;
std::vector<WideAccess> wideWaveAccess;

I wideWaveCapacity() const {
  // Direct BF16 uses a fixed raw weight port pair. Concurrent panels
  // cannot reuse the same physical ports.
  if (fc::target::NativeProjectionTiming::fits(s.target)) return 1;
  const auto &ports=s.target.streams();
  const I sides=s.target.memory().hemispheres, units=s.target.throughput().mxms_per_hemisphere;
  if (!planner.mxmBufferOverlap || sides!=2 ||
      !s.target.supports_route(fc::target::StreamEndpoint::VxmBridgeResult,fc::target::StreamEndpoint::Mem,
                               fc::target::StreamDirection::East)) return 1;
  I count=sides*units;
  // Four input bytes per local MXM. Remote results cross the bridge, so
  // give every participating MXM four globally disjoint result streams.
  while (count>1 && 4*((count+sides-1)/sides+count)>ports.streams_per_direction-ports.c2c_streams_per_direction)
    --count;
  return count;
}

I wideCandidateFirst(I ni) const {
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
  std::string hemisphere=(ni-first)%2?"west":"east";
  if (hemisphere=="west" && llvm::any_of(node.inputs,[&](const Tensor &t){return wideWordReads(t,hemisphere).empty();})) {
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
  const bool direct=node.inputs.size()==2 && !llvm::is_contained(node.stagedInputs,true);
  if (!direct) first=ni;
  wideProductLanes.emplace(ni,WideProductLane{first,ni-first,direct});
  // Prefer independent write ports. Under SRAM pressure the timing pass
  // can serialize aliases using the actual slice intervals.
  auto waveBusy=busy;
  for (I peer=first;peer<ni;++peer) {
    waveBusy.push_back(planner.nodes[peer].out.front());
    for (const auto &operand:wideProductReads.at(peer))
      for (const auto &r:operand) waveBusy.push_back(r.home);
  }
  if (ni>first) {
    try {
      node.out.push_back(allocate({ni,0},node.outputs[0],"east",1,{},waveBusy));
      return;
    } catch (const GraphSramAllocationFailure &) {}
  }
  node.out.push_back(allocate({ni,0},node.outputs[0],"east",1,{},busy));
}

// NMX2 shifts in a full panel in descending column order. Unobserved
// high columns reuse the final live column. The K lanes are unchanged.
WideWordReads nativePanelReads(const WideWordReads &columns,I n) const {
  const I width=fc::matmul::tile;
  if (n<1 || n>width) throw std::invalid_argument("BF16 panel width out of range");
  WideWordReads reads;
  I pending=n;
  for (auto it=columns.rbegin();it!=columns.rend();++it) {
    if (it->count<1 || it->beat+it->count!=pending)
      throw std::invalid_argument("noncontiguous BF16 panel");
    const I address=it->address+it->stride*(it->count-1);
    if (reads.empty() && width>n) reads.push_back({it->home,0,address,width-n,0});
    reads.push_back({it->home,width-pending,address,it->count,-it->stride});
    pending-=it->count;
  }
  if (pending) throw std::invalid_argument("incomplete BF16 panel");
  return reads;
}

void emitWideBf16Product(I ni) {
  using Timing=fc::target::NativeProjectionTiming;
  using RawConfig=ftlpu::rtl::Config;
  constexpr auto format=ftlpu::rtl::WeightFormat::Bf16Direct;
  const bool native=Timing::fits(s.target);
  auto &node=planner.nodes[ni];
  using E=fc::target::StreamEndpoint;
  using D=fc::target::StreamDirection;
  for (I i=0;i<I(node.inputs.size());++i)
    if (node.stagedInputs[i]) materialize(node.inputs[i],node.in[i]);
  const auto &operands=wideProductReads.at(ni);
  const I rows=node.outputs.front().shape[0], cols=node.outputs.front().shape[1];
  const I blocks=node.in.size()/2, sl=s.target.throughput().tile_rows;
  const auto lane=wideProductLanes.at(ni);
  const auto next=wideProductLanes.find(ni+1);
  const bool hasNext=next!=wideProductLanes.end() && next->second.first==lane.first;
  const bool wave=lane.slot || hasNext;
  if (!lane.slot) {wideWaveStart=s.cursor;wideWaveAccess.clear();}
  I begin=wave?wideWaveStart:s.cursor;
  const I side=lane.slot%2, local=lane.slot/2, unit=side*s.target.throughput().mxms_per_hemisphere+local;
  const I activation=native?8:wave?4*local:4, weight=wave?4*local+2:16;
  const I result=native?16:wave?4*((wideWaveCapacity()+1)/2+lane.slot):24;
  auto dest=node.out.front();
  auto latency=[&](E from,E to,D dir,I slice){return s.target.transport_latency(from,to,dir,slice).value();};
  auto writeDelay=[&](I id) -> I {
    if (native) return Timing::resultOffset()+Timing::writeOffset(id);
    if (side) return s.target.throughput().accumulator_to_vxm_latency+latency(E::VxmBridgeResult,E::Mem,D::East,id);
    return s.target.mxm_first_result_latency()+latency(E::MxmResult,E::Mem,D::West,id);
  };
  auto readDelay=[&](E port,I id) -> I {
    return native?Timing::hop(id):latency(E::Mem,port,D::East,id);
  };
  auto lead=[&](const WideWordReads &runs,E port) {
    I result=1;
    for (const auto &r:runs) for (I id:slices(r.home))
      result=std::max(result,1+readDelay(port,id)-r.beat);
    return result;
  };
  auto shared=[](const WideWordReads &a,const WideWordReads &b) {
    for (const auto &x:a) for (const auto &y:b) if (overlap(x.home,y.home)) return true;
    return false;
  };
  auto read=[&](const WideWordReads &runs,E port,I at,I stream) {
    for (const auto &r:runs) for (I byte=0;byte<2;++byte) {
      const I wire=native && port==E::MxmWeight ?
          (byte?RawConfig::raw_weight_hi:RawConfig::raw_weight_lo) : stream+byte;
      auto *transfer=s.mem(at+r.beat-readDelay(port,slices(r.home)[byte]),r.home,byte,"read",
                           r.address,wire,{r.count,1,1},{r.stride,0,0});
      if (native) transfer->setAttr("delay3",s.b.getBoolAttr(true));
    }
  };
  I nextLoad=begin, previousCompute=begin;
  for (I k=0; k<blocks; ++k) {
    const auto &a=operands[2*k];
    const auto panel=native?nativePanelReads(operands[2*k+1],cols):WideWordReads{};
    const auto &b=native?panel:operands[2*k+1];
    const I weightLead=lead(b,E::MxmWeight),activationLead=lead(a,E::MxmActivation);
    // A shared SRAM queue must finish the preceding activation READ3D first.
    I load=nextLoad+weightLead;
    if (k && (!planner.mxmBufferOverlap || shared(operands[2*k-2],b)))
      load=std::max(load,previousCompute+rows+weightLead);
    const I fill=native?I(fc::matmul::panel_lead(format)):cols;
    I compute=std::max(load+fill,begin+activationLead);
    if (native && k) compute=std::max(compute,previousCompute+rows+I(RawConfig::read_to_write));
    if (shared(a,b)) compute=std::max(compute,load+fill+activationLead);
    if (k) compute=std::max(compute,previousCompute+std::max<I>(rows,s.target.throughput().mxm0_accumulator_latency));
    if (wave) {
      // Plan complete READ3D/WRITE3D bursts before issuing any domain.
      // Even different banks of one slice conservatively share its port.
      std::vector<WideAccess> access;
      const auto reserveReads=[&](const WideWordReads &runs,E port,I at) {
        for (const auto &r:runs) for (I id:slices(r.home)) {
          const I rd=at+r.beat-latency(E::Mem,port,D::East,id);
          access.emplace_back(WidePort{side,id},rd,rd+r.count);
        }
      };
      reserveReads(a,E::MxmActivation,compute);
      reserveReads(b,E::MxmWeight,load);
      for (I id:slices(dest)) {
        const I wr=compute+writeDelay(id);
        access.emplace_back(WidePort{0,id},wr,wr+rows);
      }
      I delay=0, previous;
      do {
        previous=delay;
        for (const auto &[port,lo,hi]:access)
          for (const auto &[used,start,end]:wideWaveAccess)
            if (port==used && lo+delay<end && start<hi+delay) delay=end-lo;
      } while (previous!=delay);
      load+=delay; compute+=delay; begin+=delay;
      for (const auto &[port,lo,hi]:access) wideWaveAccess.emplace_back(port,lo+delay,hi+delay);
    }
    read(b,E::MxmWeight,load,weight);
    read(a,E::MxmActivation,compute,activation);
    auto issue=[&](bool iw) {
      const bool last=k+1==blocks;
      J op{{"cycle",iw?load:compute},{"unit_id",unit},{"opcode",iw?"iw":"compute"},
           {"weight_buffer",planner.mxmBufferOverlap?k%2:0},{"weight_column",0},{"activation_stream_base",activation},{"output_stream_base",result},
           {"repeat_count",iw?cols:rows},{"repeat_interval",1},{"accumulator_address",0},{"accumulator_row_stride",1},
           {"accumulator_destination",iw || last?"stream":"sram"},{"accumulator_clear",iw || last},
           {"data_format","bf16"},{"weight_load_mode",iw?"vector":"block"},{"weight_inner_column",0},
           {"weight_input_mode","direct16"},{"weight_stream_base",iw?weight:0},{"repeat_weight_column_stride",iw?1:0}};
      if (!iw && last) op["accumulator_output_format"]=node.outputs[0].dtype=="f32"?"fp32":"bf16";
      s.emit("mxm_issue",std::move(op));
    };
    if (native) {
      const fc::schedule::MatmulPorts ports{unit,0,activation,
          I(ftlpu::StreamId::West(result).packed()),{1,2,3,4,5}};
      fc::schedule::emitMatmulTile(s.b,s.loc,ports,load,load,compute,rows,
          planner.mxmBufferOverlap && (k%2),format,fc::matmul::Reduction{true,true}.part(k,blocks),
          0,node.outputs[0].dtype=="bf16");
    } else {
      issue(true); issue(false);
    }
    previousCompute=compute;
    nextLoad=compute;
  }
  I end=begin;
  for (I byte=0; byte<I(slices(dest).size()); ++byte) {
    const I at=previousCompute+writeDelay(slices(dest)[byte]);
    s.mem(at,dest,byte,"write",field(dest,"base_row"),(side?0:s.target.streams().streams_per_direction)+result+byte,
          {rows,1,1},{1,0,0});
    end=std::max(end,at+rows+sl);
  }
  s.cursor=std::max(s.cursor,end);
  s.emit("timeline",J{{"name",node.name},{"start",begin},{"end",end}});
  if (!hasNext) s.emit("timeline",J{{"name","imem.drain."+node.name},{"start",s.cursor-1},{"end",s.cursor}});
  I runs=0;
  for (const auto &operand:operands) runs+=operand.size();
  nodeRanges.push_back(J{{"node",ni},{"name",node.name},{"start",begin},{"end",end},{"mxm_unit",unit},
                         {"bf16_reduction_words",blocks},{"operand_read_runs",runs},
                         {"staged_operands",I(std::count(node.stagedInputs.begin(),node.stagedInputs.end(),true))}});
}
