// RX needs an identical reverse lane on both hemispheres. Pack a
// column operand into a lane already excluded by the opposite MXM or
// its own independent, opposite-direction return. Keep all MEM queues,
// addresses, sampling edges and arithmetic intact.
void recolorColumnInputs() {
#if defined(FTLPU_EXPERIMENTAL_PAGE_HOLD) && defined(FTLPU_EXPERIMENTAL_VXM_COLUMNS)
  using Op=mlir::Operation*;
  using namespace fc::schedule;
  using Src=ftlpu::VxmColumnSource;
  using Endpoint=fc::target::StreamEndpoint;
  using Direction=fc::target::StreamDirection;
  const auto paging=planner.policies.getAs<mlir::StringAttr>("ftlpu.projection_paging");
  const I perSide=s.target.throughput().mxms_per_hemisphere;
  if(!paging || paging.getValue()!="bandwidth" || !weightPingPong ||
     !graphScheduleEnabled || !graphScheduleBoundary.empty() ||
     s.target.streams().streams_per_direction!=32 ||
     s.target.memory().hemispheres!=2 || perSide<=0 ||
     ftlpu::hw::kStreamsPerDirection!=32 || ftlpu::hw::kVxmAluCount!=16)return;
  if(ftlpu::rtl::Config::raw_weight_lo>=32 ||
     ftlpu::rtl::Config::raw_weight_hi>=32)return;
  auto improvePageReceipt=pageReceiptScorer();
  auto mask=[](I base,I width){return ((uint32_t(1)<<width)-1)<<base;};
  const I sl=s.target.throughput().tile_rows;
  const I guard=std::max<I>(physicalStreamFlight(),physicalIcuRefill()+sl-1);
  const I flight=physicalStreamFlight()+3*sl;
  struct Use { I begin,end; Op owner; };
  std::array<std::vector<Use>,32> uses,forward;
  uint32_t results[2]={},unavailable=0;
  uint32_t other=mask(ftlpu::rtl::Config::raw_weight_lo,1)|
                 mask(ftlpu::rtl::Config::raw_weight_hi,1);
  struct Frame { Op op; ftlpu::VxmProgram program; I drain; };
  std::map<I,Frame> frames;
  for(auto &op:s.function.front()) {
    if(!op.hasAttr("cycle"))continue;
    const I at=integer(&op,"cycle");
    if(llvm::isa<NativeW8TileOp>(op)) {
      const I unit=integer(&op,"unit_id"),base=integer(&op,"result_stream")-32;
      if(unit<0 || unit>=2*perSide || base>28)return;
      if(base>=0)results[unit/perSide]|=mask(base,4);
      const I activation=integer(&op,"activation_stream"),weight=integer(&op,"weight_stream");
      if(activation<0 || activation>30 || weight<0 || weight>=32)return;
      other|=mask(activation,2)|mask(weight,1);
      auto params=op.getAttrOfType<mlir::DenseI32ArrayAttr>("parameter_streams");
      if(!params)return;
      for(I sr:params.asArrayRef()) {
        if(sr<0 || sr>=32)return;
        other|=mask(sr,1);
      }
    } else if(llvm::isa<NativeVxmFramesOp>(op)) {
      auto raw=op.getAttrOfType<mlir::DenseI32ArrayAttr>("ftlpu.column_program");
      if(integer(&op,"frames")!=1 || !raw)return;
      auto words=raw.asArrayRef();
      auto decoded=ftlpu::decode_vxm_program_image(std::vector<uint32_t>(words.begin(),words.end()));
      auto &runs=decoded.first.runs;
      if(decoded.second!=1 || runs.size()!=1 || runs.front().start ||
         runs.front().per_token || !runs.front().command.columns)return;
      const auto &cmd=runs.front().command;
      const I count=cmd.resident.count;
      if(cmd.resident.interval!=1 || integer(&op,"resident_interval")!=1 ||
         count!=integer(&op,"resident_count") || count<=0)return;
      const I drain=at+ftlpu::vxm_column_last_result(*cmd.columns,count,1)+sl+1;
      if(drain>at+integer(&op,"frame_interval") ||
         !frames.emplace(at,Frame{&op,std::move(decoded.first),drain}).second)return;
    } else if(llvm::isa<SxmOp>(op)) {
      for(auto key:{"source_streams","destination_streams"}) {
        auto ports=op.getAttrOfType<mlir::ArrayAttr>(key);
        if(!ports)return;
        for(auto attr:ports) {
          const I sr=llvm::cast<mlir::IntegerAttr>(attr).getInt();
          if(sr<0 || sr>=64)return;
          if(sr>=32 && (sr-32)/16==integer(&op,"hemisphere"))
            unavailable|=mask(sr-32,1);
          other|=mask(sr%32,1);
        }
      }
    } else if(auto m=llvm::dyn_cast<MemTransferOp>(op)) {
      const I h=m.getHemisphere(),sr=m.getPackedStream();
      if(sr<0 || sr>=64 || h<0 || h>=2 || op.hasAttr("map_stream"))return;
      const I id=sr%32;
      const I n=m.getRepeatCount(),groups=integer(&op,"group_count"),
              waves=integer(&op,"wave_count");
      if(n<1 || groups<1 || waves<1)return;
      const I end=at+(n-1)*m.getRepeatInterval()+1+
          (groups-1)*integer(&op,"group_interval")+(waves-1)*integer(&op,"wave_interval");
      const bool read=m.getOpcode()=="read";
      const bool plain=m.getRepeatInterval()==1 && groups==1 && waves==1 &&
          !op.hasAttr("delay3") && !op.hasAttr("runtime_prefetch") &&
          !op.hasAttr("address_binding") && !op.hasAttr("weight_page") &&
          !op.hasAttr("outer_group_size");
      // Only east-side destinations can share their physical return
      // number with a local NVX2 operand. Protect every possible bridge
      // into that fabric and keep forward reads, taps and drains distinct.
      if((!h && sr<32) || (h && sr>=32)) {
        if(!h && plain && m.getOpcode()=="write") {
          auto hop=s.target.transport_latency(Endpoint::VxmResult,Endpoint::Mem,
              Direction::East,m.getSlice());
          if(!hop)return;
          forward[id].push_back({at-*hop,end-*hop,&op});
        } else forward[id].push_back({at-flight,end+flight,nullptr});
      }
      if(sr<32 && read)continue;
      if(id/16!=(sr<32?1-h:h))continue;
      if(!read || op.hasAttr("delay3") || op.hasAttr("runtime_prefetch") ||
         op.hasAttr("address_binding")) {
        uses[id].push_back({at-flight,end+flight,nullptr});
        continue;
      }
      // Equal-skew reverse reads have the same relative offset at
      // every shared hop as they do at the VXM sampling register.
      auto hop=s.target.transport_latency(Endpoint::Mem,Endpoint::VxmInput,
          Direction::West,m.getSlice());
      if(!hop)return;
      uses[id].push_back({at+*hop,end+*hop,plain?&op:nullptr});
    } else return;
  }
  I next=0;
  for(const auto &[at,f]:frames) {
    if(at<next)return;
    next=f.drain;
  }
  const uint32_t reserved=results[0]|results[1];
  const uint32_t local=(results[0]&0xffffu)|(results[1]&0xffff0000u);
  const uint32_t spare=reserved&~(unavailable|local);
  // Retire the latest blockers first. A route inside an epoch can
  // only help RX if no later frame continues to hold the released lanes.
  for(auto it=frames.rbegin();it!=frames.rend();++it) {
    const I at=it->first;
    const auto &f=it->second;
    Op frame=f.op;
    const auto &cmd=f.program.runs.front().command;
    const I count=cmd.resident.count;
    std::map<I,std::pair<I,I>> inputs;
    uint32_t outputs=0,inputMask=0;
    std::map<I,I> returns;
    for(unsigned j=0;j<16;++j) {
      const auto &c=cmd.columns->columns[j];
      if(!c.active)continue;
      if(c.emit) {
        const I first=2*c.output_pair;
        outputs|=mask(first,2*ftlpu::vxm_column_pairs(c.output));
        if(first>=8 && c.output==ftlpu::rtl::Format::Bf16 && !ftlpu::vxm_column_reduce(c,j))
          returns[first]=at+ftlpu::vxm_column_result(c);
      }
      for(const auto *arg:{&c.lhs,&c.rhs})if(arg->source==Src::Stream) {
        const I base=2*arg->index,width=2*ftlpu::vxm_column_pairs(arg->format);
        const auto sample=std::pair<I,I>{width,at+c.issue-1};
        auto [p,inserted]=inputs.emplace(base,sample);
        if(!inserted && p->second!=sample)return;
        inputMask|=mask(base,width);
      }
    }
    const uint32_t before=inputMask|outputs;
    bool accepted=false;
    for(int pass=0;pass<2 && !accepted;++pass) {
      for(auto [base,operand]:inputs) {
        const auto [width,sample]=operand;
        const uint32_t from=mask(base,width);
        if(from&(unavailable|reserved|outputs))continue;
        if(pass && (base>=16 || width!=4 || count<2 || returns.empty()))continue;
        std::vector<Op> reads;
        auto prove=[&](I first,bool source) {
          for(I b=0;b<width;++b) {
            Op owner=nullptr;
            for(const auto &u:uses[first+b]) {
              if(u.end+guard<=sample || sample+count+guard<=u.begin)continue;
              if(!source || owner || !u.owner || u.begin!=sample ||
                 u.end!=sample+count || integer(u.owner,"cycle")<at)return false;
              owner=u.owner;
            }
            if(source && !owner)return false;
            if(owner)reads.push_back(owner);
          }
          return true;
        };
        if(!prove(base,true))continue;
        // In the second pass a four-byte inward operand can share
        // numbers with an existing two-byte outward BF16 result. The
        // VXM consumes every input, so no extra byte reaches the passive
        // bridge. Require one exact, untapped, local MEM sink per result
        // byte and no other live producer or consumer in the group.
        auto duplex=[&](I dest,uint32_t to) {
          if(!returns.count(dest) || (to&(inputMask|reserved|unavailable|other)) ||
             (to&outputs)!=mask(dest,2))return false;
          const I result=returns.at(dest);
          if(result<=sample || result>=sample+count)return false;
          for(I b=0;b<width;++b) {
            Op sink=nullptr;
            for(const auto &u:forward[dest+b]) {
              if(u.end+guard<=sample || result+count+guard<=u.begin)continue;
              if(b>=2 || sink || !u.owner || u.begin!=result || u.end!=result+count)
                return false;
              for(auto read:reads)
                if(integer(read,"slice")==integer(u.owner,"slice"))return false;
              sink=u.owner;
            }
            if(b<2 && !sink)return false;
          }
          return true;
        };
        // Input groups 0..7 and 8..15 are sourced from different
        // hemispheres. Keep the original side and format alignment.
        for(I dest=(base/16)*16;dest<(base/16+1)*16;dest+=width) {
          const uint32_t to=mask(dest,width);
          if(pass ? !duplex(dest,to) : ((to&spare)!=to || (before&to)))continue;
          if(!prove(dest,false))continue;
          auto trial=f.program;
          for(auto &c:trial.runs.front().command.columns->columns)if(c.active)
            for(auto *arg:{&c.lhs,&c.rhs})
              if(arg->source==Src::Stream && I(2*arg->index)==base)
                arg->index=static_cast<unsigned>(dest/2);
          mlir::DenseI32ArrayAttr image;
          try {
            const auto bits=ftlpu::encode_vxm_program_image(trial);
            if(bits.size()!=frame->getAttrOfType<mlir::DenseI32ArrayAttr>(
                "ftlpu.column_program").asArrayRef().size())continue;
            image=s.b.getDenseI32ArrayAttr(llvm::ArrayRef<int32_t>(
                reinterpret_cast<const int32_t*>(bits.data()),bits.size()));
          } catch(const std::invalid_argument &) {continue;}
          if(!improvePageReceipt(frame,before,(before&~from)|to,reads,dest))continue;
          frame->setAttr("ftlpu.column_program",image);
          for(I b=0;b<width;++b) {
            s.set(reads[b],"packed_stream",32+dest+b);
            uses[dest+b].push_back({sample,sample+count,reads[b]});
          }
          accepted=true;
          break;
        }
        if(accepted)break;
      }
    }
  }
#endif
}
