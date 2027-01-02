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

// Only a single-K projected product may exchange a slot with the
// unused unit of a narrow W8 panel. Recover the assignment from the
// bound operand runs so older, balanced Streams retain their routes.
std::pair<I,I> projectedProductUnit(I ni) const {
  const auto &node=planner.nodes[ni];
  const auto &operands=wideProductReads.at(ni);
  const auto lane=wideProductLanes.at(ni);
  const bool reverse=lane.direct &&
      text(wideProductReads.at(lane.first)[0].front().home,"hemisphere")=="west";
  I engine=reverse?wideWaveCapacity()-1-lane.slot:lane.slot;
  if (lane.direct && wideWaveCapacity()==4) {
    I prior=0,leadingWest=0,initial=-1;
    for(const auto &[id,l]:wideProductLanes) {
      if(planner.nodes[id].outputs.front().dtype!=node.outputs.front().dtype)continue;
      if(initial<0)initial=l.first;
      if(l.first!=initial && id>=lane.first)break;
      if(id<lane.first)++prior;
      if(l.first==initial &&
         text(wideProductReads.at(id)[0].front().home,"hemisphere")=="west")++leadingWest;
    }
    I nWest=0,lead=0;
    bool early=true;
    for(const auto &[id,l]:wideProductLanes) {
      if(planner.nodes[id].outputs.front().dtype!=node.outputs.front().dtype)continue;
      const bool west=text(wideProductReads.at(id)[0].front().home,"hemisphere")=="west";
      if(l.first==lane.first && west)++nWest;
      if(!west)early=false;
      if(early)++lead;
    }
    // When the first context wave mostly runs on West, keep the
    // following West contexts on the idle sibling for the complete
    // direct West score prefix. East contexts still use their own
    // units. Short and balanced prefixes keep the original mapping.
    I contextFront=wideWaveCapacity();
    if(node.outputs.front().dtype=="bf16" && leadingWest>wideWaveCapacity()/2 &&
       planner.policies.get("ftlpu.head_slot_priority") &&
       planner.policies.get("ftlpu.stagger_page_receivers")) {
      I scores=0;
      for(const auto &[id,l]:wideProductLanes) {
        if(planner.nodes[id].outputs.front().dtype!="f32")continue;
        if(!l.direct || text(wideProductReads.at(id)[0].front().home,"hemisphere")!="west")break;
        ++scores;
      }
      contextFront+=scores-scores%wideWaveCapacity();
    }
    if(node.outputs.front().dtype=="bf16" &&
       leadingWest>=wideWaveCapacity()/2 && prior+lane.slot<contextFront &&
       text(operands[0].front().home,"hemisphere")=="west") {
      // Feed both pairs to the idle sibling of a narrow WS group.
      engine=wideWaveCapacity()-1;
    } else if(lead>=2*wideWaveCapacity() && node.outputs.front().dtype=="f32") {
      if(nWest==wideWaveCapacity() && reverse)engine=wideWaveCapacity()-1;
      else if(nWest==wideWaveCapacity()/2)engine=lane.slot;
    }
    else if(!prior && reverse && leadingWest==wideWaveCapacity() &&
       text(operands[0].front().home,"hemisphere")=="west")engine=wideWaveCapacity()-1;
    else if(nWest==wideWaveCapacity()/2 && !reverse)engine=lane.slot;
    else if(leadingWest==wideWaveCapacity() && lane.slot==wideWaveCapacity()-1 &&
            prior>0 && prior%wideWaveCapacity()==0 && prior/wideWaveCapacity()<wideWaveCapacity())
      engine=wideWaveCapacity()-1-prior/wideWaveCapacity();
  }
  const I side=lane.direct?
      I(text(operands[0].front().home,"hemisphere")=="west"):engine%2;
  // A narrow K0 output opening uses only the primary East engine.
  // A later independent context with East operands can instead use
  // its sibling, whose return and activation have separate SRs.
  if(lane.direct && !side &&
      node.outputs.front().dtype=="bf16" && wideWaveCapacity()==4) {
    I pending=0;
    for(auto &[i,entry]:wideProductLanes)if(i>=ni) {
      if(planner.nodes[i].outputs.front().dtype=="f32") { pending=0;break; }
      ++pending;
    }
    if(pending && pending<=6*wideWaveCapacity())engine=2;
  }
  return {side,engine/2};
}

// A WS image binds the result port per physical MXM, including during
// intervening direct-BF16 work. An unsplit projection can already own
// the primary return on both siblings. Inspect all bound Stream tasks
// before placing the first wave (the projection may also follow it).
std::optional<std::set<I>> sharedProductReturns;
bool sharedProductReturn(I side) {
  if(!sharedProductReturns) {
    auto &shared=sharedProductReturns.emplace();
    const I units=s.target.throughput().mxms_per_hemisphere;
    const I reverse=s.target.streams().streams_per_direction;
    if(units==2 && reverse==32)
      for(auto &task:planner.nodes)if(task.function)
        for(auto op:task.function.getOps<fc::schedule::NativeW8TileOp>()) {
          const I unit=op.getUnitId();
          if(unit%units==1 && I(op.getResultStream())==reverse+16 &&
             op.getWeightStream()==0)
            shared.insert(unit/units);
        }
  }
  return sharedProductReturns->count(side);
}

// A full-K context chain cannot change its accumulator owner. Entire
// chains, on the other hand, are independent. Their operands and results
// use the same hemisphere; both local engines can consume those routes.
// Count real raw-BF16 load/dequant/compute/backend runs per engine, and
// keep the historic owner whenever that image fits.
I panelContextOwner(I ni) const {
  if(!planner.panelQueryPipeline || wideWaveCapacity()!=4 ||
     s.target.throughput().mxms_per_hemisphere!=2 ||
     s.target.streams().streams_per_direction!=32)return 0;
  I primary=0,prior=0;
  for(const auto &[id,lane]:wideProductLanes) {
    const auto &n=planner.nodes.at(id);
    if(!n.planarBf16Product || n.inputs.size()<2 || n.inputs.size()%2 ||
       n.outputs.size()!=1 || lane.slot<0 || lane.slot>=4)return 0;
    const I blocks=n.inputs.size()/2;
    if(!lane.slot)primary+=4*blocks;
    if(blocks==1)continue;
    if(lane.first!=id || lane.slot || n.outputs.front().dtype!="bf16")return 0;
    if(id<ni)++prior;
  }
  return primary>I(ftlpu::kMxmProgramMaxRuns)?prior%2:0;
}

// Wave reservations belong to the scheduler. Only certified planar
// result writes can use a bank-specific port. A read, unknown mapping or
// fabric resource still conflicts with every owner of the same port.
I wideWaveStart = 0;
using WidePort = std::pair<I, I>;
struct WideAccess {
  WidePort port;
  I start, end;
  I resultBank = -1;
  bool conflicts(const WideAccess &other,I banks) const {
    using Ports=ResourceCalendar::MemoryPorts;
    return port==other.port && !ResourceCalendar::independentQueues(
        Ports::IndependentBanks,banks,resultBank,other.resultBank);
  }
};
std::vector<WideAccess> wideWaveAccess;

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
  const bool mixed=projectedColumnProducts();
  const I locals=std::min<I>(2,s.target.throughput().mxms_per_hemisphere);
  I side=native?lane.slot/locals:lane.slot%2;
  I local=native?lane.slot%locals:lane.slot/2;
  if (native && !mixed && !wave && !side && blocks>1 &&
      node.outputs.front().dtype=="bf16")local=panelContextOwner(ni);
  if (mixed && wave) {
    if (!lane.direct || blocks!=1 || wideWaveCapacity()!=4 ||
        RawConfig::raw_weight_lo>=24 || RawConfig::raw_weight_hi>=24)
      throw std::runtime_error("unsupported projected BF16 wave at "+node.name);
    std::tie(side,local)=projectedProductUnit(ni);
  }
  const I unit=side*s.target.throughput().mxms_per_hemisphere+local;
  const I drainSide=native && !mixed ? side : 0;
  if (native) {
    if (lane.slot<0 || lane.slot>=wideWaveCapacity() ||
        text(node.out.front(),"hemisphere")!=(drainSide?"west":"east"))
      throw std::runtime_error("invalid native MXM lane or drain side at "+node.name);
    for (const auto &operand:operands) for (const auto &run:operand)
      if (text(run.home,"hemisphere")!=(side?"west":"east"))
        throw std::runtime_error("native MXM operand side mismatch at "+node.name);
  }
  // A passive return from West uses East 8..15. Use separate
  // activation streams for the overlapping projected wave.
  const bool panelRoute=native && !mixed && planner.panelQueryPipeline &&
      s.target.streams().streams_per_direction==32 && RawConfig::raw_weight_hi<24;
  I activation=(mixed && wave) || panelRoute?24+2*local:native?8+2*local:wave?4*local:4;
  const I weight=wave?4*local+2:16;
  const bool sharedReturn=native && !mixed && sharedProductReturn(side);
  const I result=mixed?12-4*local:native?(panelRoute?24:16)+(sharedReturn?0:4*local):
                 wave?4*((wideWaveCapacity()+1)/2+lane.slot):24;
  auto dest=node.out.front();
  auto latency=[&](E from,E to,D dir,I slice){return s.target.transport_latency(from,to,dir,slice).value();};
  auto writeDelay=[&](I id) -> I {
    if (native) {
      // Reverse MEM group zero samples column one. A passive return
      // must first reach the VXM input at column zero on the source
      // fabric, then travel on the other fabric. No MEM copy is issued.
      const I back=mixed && side ? latency(E::MxmResult,E::Mem,D::West,0)
                          + latency(E::Mem,E::VxmInput,D::West,0)
                          + latency(E::VxmBridgeResult,E::Mem,D::East,id)
                        : Timing::writeOffset(id);
      return Timing::resultOffset()+back;
    }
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
    if (native && !mixed && !sharedReturn && locals==2 && wave && wideProductLanes.count(sibling) &&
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
    // Two local machines can sample the *same* BF16 weight cells in
    // the same cycle. Only one MEM command drives each raw byte. Require
    // identical bound runs and disjoint activation and result ports.
    bool sharedPanel=false;
    if (native && !mixed && !multicast && !sharedReturn && wave && local==1 &&
        blocks==1 && planner.panelQueryPipeline && graphScheduleEnabled &&
        lane.direct && wideProductLanes.count(sibling) &&
        wideProductLanes.at(sibling).first==lane.first &&
        wideProductLanes.at(sibling).slot+1==lane.slot &&
        wideProductLanes.at(sibling).direct && node.outputs.front().dtype=="f32") {
      const auto &other=wideProductReads.at(sibling);
      const auto &peer=planner.nodes[sibling];
      const auto &rhs=operands[1];
      // First local lane has no previous port on this hemisphere.
      // Check the actual reservation instead of assuming its load time.
      const auto owns=[&](const WideAccess &a) {
        return a.port==WidePort{side,-1} && a.start==load &&
               a.end==load+fc::matmul::tile;
      };
      sharedPanel=other.size()==2 && peer.outputs.front().dtype=="f32" &&
          peer.inputs.at(1).shape==node.inputs.at(1).shape &&
          rhs.size()==other[1].size() && !rhs.empty() &&
          std::equal(rhs.begin(),rhs.end(),other[1].begin(),[](const auto &x,const auto &y){
            return x.home==y.home && x.beat==y.beat && x.address==y.address &&
                   x.stride==y.stride && x.count==y.count;
          }) && llvm::any_of(wideWaveAccess,owns) && !shared(a,other[0]) &&
          !shared(rhs,a) && !shared(rhs,other[0]) && !overlap(dest,peer.out.front());
    }
    if (wave) {
      // Plan complete READ3D/WRITE3D bursts before issuing any domain.
      const I refill=mixed?physicalIcuRefill():0;
      std::vector<WideAccess> access;
      const auto reserveReads=[&](const WideWordReads &runs,E port,I at) {
        for (const auto &r:runs) for (I id:slices(r.home)) {
          const I rd=at+r.beat-readDelay(port,id);
          access.emplace_back(WidePort{side,id},rd,rd+r.count+refill);
        }
      };
      if (!multicast || !local) reserveReads(a,E::MxmActivation,compute);
      if (!sharedPanel) reserveReads(b,E::MxmWeight,load);
      // Reserve both raw ingress wires together, independently of the
      // backing SRAM slices. They can only feed one distinct weight panel.
      if (native) {
        // A projected wave may reuse one engine. Keep its raw pair
        // through the full flight and the unit through the last return.
        const I flight=mixed?physicalStreamFlight():0;
        if (mixed) access.emplace_back(WidePort{side,-2-local},load,
            compute+rows+Timing::resultOffset()+flight);
        if (!sharedPanel) access.emplace_back(WidePort{side,-1},load,load+fc::matmul::tile+flight);
        // Reserve the source bus in addition to the actual write slices.
        // Only the final K panel drains. Keep the complete prior flight
        // clear before allowing the other unit to drive this bus.
        if(sharedReturn && k+1==blocks) {
          const I first=compute+Timing::resultOffset();
          access.emplace_back(WidePort{side,-4},first,first+rows+physicalStreamFlight());
        }
      }
      // The direct score siblings have disjoint FP32 result buses. Permit
      // simultaneous stores only on the two physical bank queues already
      // validated by the Stream contract. The common calendar continues to
      // reserve both write bursts, their SRs and each row's lifetime.
      I resultBank=-1;
      if(panelRoute && planner.panelBankedColumns && graphScheduleEnabled &&
         !sharedReturn && lane.direct && blocks==1 && rows==s.target.memory().bytes_per_word &&
         node.outputs.front().dtype=="f32" && text(dest,"kind")=="fp32_quad_planar" &&
         !field(dest,"bank_tile_rows") && slices(dest).size()==4 &&
         s.target.memory().banks_per_slice==2 && drainSide==side) {
        if(auto bank=dest.getAs<mlir::IntegerAttr>("bank");
           bank && (bank.getInt()==0 || bank.getInt()==1))
          resultBank=bank.getInt();
      }
      if (k+1==blocks) for (I id:slices(dest)) {
        const I wr=compute+writeDelay(id);
        access.emplace_back(WidePort{drainSide,id},wr,wr+rows+refill,resultBank);
      }
      I delay=0, previous;
      do {
        previous=delay;
        for (const auto &a:access)
          for (const auto &b:wideWaveAccess)
            if (a.conflicts(b,s.target.memory().banks_per_slice) &&
                a.start+delay<b.end && b.start<a.end+delay)
              delay=b.end-a.start;
      } while (previous!=delay);
      if (multicast && delay)
        throw std::runtime_error("overlapping native multicast ports at "+node.name);
      // Delay only the independent activation/result if its SRAM port
      // is busy. The shared weight sample remains on the original edge.
      if (!sharedPanel) {load+=delay; begin+=delay;}
      compute+=delay;
      for (const auto &[port,lo,hi,bank]:access)
        wideWaveAccess.emplace_back(port,lo+delay,hi+delay,bank);
    }
    if (!sharedPanel) read(b,E::MxmWeight,load,weight);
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
      using Ports=fc::schedule::MatmulPorts;
      const Ports ports=mixed?Ports{unit,local?26:24,activation,
          I(ftlpu::StreamId::West(result).packed()),{28,29,16,17,18}}:
          Ports{unit,0,activation,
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
    s.mem(at,dest,byte,"write",field(dest,"base_row"),(side!=drainSide?0:s.target.streams().streams_per_direction)+result+byte,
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
