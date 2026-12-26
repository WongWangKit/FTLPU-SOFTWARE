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
  const I rows=node.outputs.front().shape[0], cols=node.inputs.at(1).shape[0]; // Live RHS rows, excluding inactive result lanes.
  const I blocks=node.in.size()/2, sl=s.target.throughput().tile_rows;
  const auto lane=wideProductLanes.at(ni);
  const auto next=wideProductLanes.find(ni+1);
  const bool hasNext=next!=wideProductLanes.end() && next->second.first==lane.first;
  const bool wave=lane.slot || hasNext;
  if (!lane.slot) {wideWaveStart=s.cursor;wideWaveAccess.clear();}
  I begin=wave?wideWaveStart:s.cursor;
  const I locals=std::min<I>(2,s.target.throughput().mxms_per_hemisphere);
  const I side=native?lane.slot/locals:lane.slot%2;
  const I local=native?lane.slot%locals:lane.slot/2;
  const I unit=side*s.target.throughput().mxms_per_hemisphere+local;
  if (native) {
    const auto expected=side?"west":"east";
    if (lane.slot<0 || lane.slot>=wideWaveCapacity() || text(node.out.front(),"hemisphere")!=expected)
      throw std::runtime_error("invalid native MXM lane or drain side at "+node.name);
    for (const auto &operand:operands) for (const auto &run:operand)
      if (text(run.home,"hemisphere")!=expected)
        throw std::runtime_error("native MXM operand side mismatch at "+node.name);
  }
  I activation=native?8+2*local:wave?4*local:4;
  const I weight=wave?4*local+2:16;
  const I result=native?16+4*local:wave?4*((wideWaveCapacity()+1)/2+lane.slot):24;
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
    // Native siblings share raw ingress but can sample the same
    // activation pair. Load both panels first, then issue that READ once.
    // Do not merge equal-shaped operands with different physical runs.
    bool multicast=false;
    const I sibling=ni+(local?-1:1);
    if (native && locals==2 && wave && wideProductLanes.count(sibling) &&
        wideProductLanes.at(sibling).first==lane.first) {
      const auto &other=wideProductReads.at(sibling);
      const auto &peer=planner.nodes.at(sibling);
      const auto peerPanel=nativePanelReads(other[2*k+1],peer.inputs[2*k+1].shape[0]);
      // Every page must agree before sharing a reduction. Both units
      // then keep their FP32 accumulators and advance to each K panel
      // together, even if the previous panel used a different MEM bank.
      multicast=peer.outputs.front().shape[0]==rows && !overlap(dest,peer.out.front());
      for (I i=0;i<2*blocks && multicast;i+=2) {
        const auto &x=operands[i];
        multicast=x.size()==other[i].size() && !shared(x,operands[i+1]) && !shared(x,other[i+1]) &&
          std::equal(x.begin(),x.end(),other[i].begin(),[](const auto &x,const auto &y) {
            return x.home==y.home && x.address==y.address && x.beat==y.beat &&
                   x.count==y.count && x.stride==y.stride;
          });
      }
      if (multicast) {
        const I start=(k?previousCompute+rows:wideWaveStart)+std::max(weightLead,lead(peerPanel,E::MxmWeight));
        load=start+local*fc::matmul::tile;
        compute=std::max(start+I(fc::matmul::tile)+fill,wideWaveStart+activationLead);
        activation=8;
      }
    }
    if (wave) {
      // Plan complete READ3D/WRITE3D bursts before issuing any domain.
      // Even different banks of one slice conservatively share its port.
      std::vector<WideAccess> access;
      const auto reserveReads=[&](const WideWordReads &runs,E port,I at) {
        for (const auto &r:runs) for (I id:slices(r.home)) {
          const I rd=at+r.beat-readDelay(port,id);
          access.emplace_back(WidePort{side,id},rd,rd+r.count);
        }
      };
      if (!multicast || !local) reserveReads(a,E::MxmActivation,compute);
      reserveReads(b,E::MxmWeight,load);
      // Reserve both raw ingress wires together, independently of the
      // backing SRAM slices. They can only feed one distinct weight panel.
      if (native) access.emplace_back(WidePort{side,-1},load,load+fc::matmul::tile);
      if (k+1==blocks) for (I id:slices(dest)) {
        const I wr=compute+writeDelay(id);
        access.emplace_back(WidePort{native?side:0,id},wr,wr+rows);
      }
      I delay=0, previous;
      do {
        previous=delay;
        for (const auto &[port,lo,hi]:access)
          for (const auto &[used,start,end]:wideWaveAccess)
            if (port==used && lo+delay<end && start<hi+delay) delay=end-lo;
      } while (previous!=delay);
      if (multicast && delay)
        throw std::runtime_error("overlapping native multicast ports at "+node.name);
      load+=delay; compute+=delay; begin+=delay;
      for (const auto &[port,lo,hi]:access) wideWaveAccess.emplace_back(port,lo+delay,hi+delay);
    }
    read(b,E::MxmWeight,load,weight);
    if (!multicast || !local) read(a,E::MxmActivation,compute,activation);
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
    s.mem(at,dest,byte,"write",field(dest,"base_row"),(side && !native?0:s.target.streams().streams_per_direction)+result+byte,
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
