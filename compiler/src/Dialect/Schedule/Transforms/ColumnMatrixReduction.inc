// Preserve the materialized FP32 matrix for downstream users, but tap the
// column producing it into a simultaneous reduction. The reduced value
// commits after the original matrix and before the next physical region.
void foldColumnReductions() {
#ifdef FTLPU_EXPERIMENTAL_VXM_COLUMNS
  using Op=mlir::Operation*;
  using Frame=fc::schedule::NativeVxmFramesOp;
  using Mem=fc::schedule::MemTransferOp;
  using Source=ftlpu::VxmColumnSource;
  using Format=ftlpu::rtl::Format;
  using Alu=ftlpu::rtl::VxmOperation;
  // A panel image owns its score and exp matrices locally. It can use
  // the same exact FP32 tap without the resident projection pipeline.
  // Older saved Plans and Stream graphs opt out by construction.
  const bool panel=planner.panelSoftmaxColumns && planner.foldPanelReductions &&
                   !weightPingPong && !planner.columnQK && !planner.splitMxmResults;
  if((!panel && (!planner.columnQK || !planner.splitMxmResults)) || !graphScheduleEnabled ||
     !graphScheduleBoundary.empty() || s.target.streams().streams_per_direction!=32 ||
     !llvm::any_of(planner.nodes,[](const auto &n){return n.planarBf16Product;}))return;
  const I word=s.target.memory().bytes_per_word;
  const I skew=s.target.throughput().tile_rows-1;
  std::map<I,Op> frames;
  std::map<I,I> shifts,folded,until;
  std::multimap<I,Op> issued;
  for(auto &op:s.function.front()) {
    if(op.hasAttr("ready_cycle") || op.hasAttr("weight_ready_cycle"))return;
    if(auto tl=llvm::dyn_cast<fc::schedule::TimelineOp>(op))
      issued.emplace(integer(&op,"start"),&op);
    if(!op.hasAttr("cycle"))continue;
    const I at=integer(&op,"cycle");
    issued.emplace(at,&op);
    if(llvm::isa<Frame>(op))frames.emplace(at,&op);
  }
  auto program=[&](Op op,I rows) {
    auto a=op->getAttrOfType<mlir::DenseI32ArrayAttr>("ftlpu.column_program");
    if(!a || integer(op,"frames")!=1 || integer(op,"resident_count")!=rows ||
       integer(op,"resident_interval")!=1)return ftlpu::VxmProgram{};
    auto data=a.asArrayRef();
    return ftlpu::decode_vxm_program_image(std::vector<uint32_t>(data.begin(),data.end())).first;
  };
  std::map<I,I> stage;
  for(auto &r:nodeRanges)if(auto rec=r.getAsObject())
    if(auto t=rec->getInteger("nominal_start"))
      if(auto id=rec->getInteger("node"))stage[*id]=*t;
  #include "ColumnReductionConsumers.inc"
#ifdef FTLPU_EXPERIMENTAL_VXM_ALL_SPECIAL
  std::array<I,16> columnUse{};
#endif
  struct PanelReturn {
    Op frame;
    I rows;
    std::map<I,Mem> matrix;
  };
  std::vector<PanelReturn> panelReturns;
  auto attempt=[&](I id) {
    auto &a=planner.nodes[id-1],&b=planner.nodes[id];
    if(a.outputs.size()!=1 || a.outputs[0].shape.size()!=2)return;
    const I rows=a.outputs[0].shape[0];
    if(panel) {
      if(rows<2 || rows>word || !a.function || !b.function ||
         !a.function->hasAttr("ftlpu.column_rows") || !b.function->hasAttr("ftlpu.column_rows") ||
         a.function->hasAttr("ftlpu.imem_drain_after") ||
         b.function->hasAttr("ftlpu.imem_drain_after"))return;
    } else if(!a.residentComputeRegion || !b.residentComputeRegion || rows!=word)return;
    if(a.deviceTaskDrain ||
       b.deviceTaskDrain || a.activationWindow>=0 || b.activationWindow>=0 ||
       a.parallel>=0 || b.parallel>=0 || !stage.count(id) || !stage.count(id-1) ||
       a.outputs[0].shape[1]!=word ||
       a.outputs[0].dtype!="f32" || b.outputs.size()!=1 ||
       b.outputs[0].shape!=V{1,word} || b.outputs[0].dtype!="f32" ||
       b.inputs.size()!=1 || b.inputs[0].refs.empty())return;
    auto ref=b.inputs[0].refs.front();
    if(ref.node!=id-1 || ref.output || ref.index ||
       !b.inputs[0].refs.isWholeProducer(ref,rows*word))return;
    const I start=stage.at(id-1),cut=stage.at(id);
    if(start>=cut || !frames.count(start) || !frames.count(cut) || folded.count(start))return;
    Op one=frames.at(start),two=frames.at(cut);
    const I stop=cut+integer(two,"frame_interval");
    if(start+integer(one,"frame_interval")>cut)return;
    if(panel) {
      // Only contract a pair of isolated, consecutive kernel regions.
      // A lookahead transfer may start before the producer's first issue
      // but still own a MEM/SR queue in the candidate interval.
      unsigned found=0;
      for(auto &r:physicalPlacements)if(auto rec=r.getAsObject()) {
        auto lo=rec->getInteger("start"),hi=rec->getInteger("end");
        if(!lo || !hi || *lo>=stop || *hi<=start)continue;
        auto role=rec->getString("role");
        auto node=rec->getInteger("node");
        if(!role || *role!="kernel" || !node)return;
        if(*node==id-1 && *lo==start && *hi==start+integer(one,"frame_interval"))found|=1;
        else if(*node==id && *lo==cut && *hi==stop)found|=2;
        else return;
      }
      if(found!=3)return;
    }
    auto p=program(one,rows),q=program(two,rows);
    if(p.runs.size()!=1 || q.runs.size()!=1 || !p.runs[0].command.columns ||
       !q.runs[0].command.columns)return;
    auto &graph=*p.runs[0].command.columns;
    auto &src=graph.columns;
    auto &red=q.runs[0].command.columns->columns;
    unsigned base=0,west=16,east=16;
    for(unsigned j=0;j<16;++j) {
      if(j>=3 && red[j].active)return;
      if(!src[j].active)continue;
      base=j+1;
      if(!src[j].emit)continue;
      if(src[j].output!=Format::Fp32 || ftlpu::vxm_column_reduce(src[j],j))return;
      if(src[j].output_pair==0)west=j;
      else if(src[j].output_pair==4)east=j;
      else return;
    }
    if(graph.first_column || base+3>16 || west>=east || east>=16 || src[east].op!=Alu::Bypass ||
       src[east].lhs.source!=Source::Column || src[east].lhs.index!=west ||
       !red[0].active || red[0].emit || red[0].op!=Alu::Multiply ||
       red[0].lhs.source!=Source::Stream || red[0].lhs.index ||
       red[0].lhs.format!=Format::Fp32 || red[0].lhs.delay ||
       red[0].rhs.source!=Source::Immediate || red[0].output!=Format::Fp32)return;
    for(unsigned j=1;j<=2;++j)
      if(!red[j].active || !ftlpu::vxm_column_reduce(red[j],j) ||
         red[j].lhs.source!=Source::Column || red[j].lhs.index ||
         red[j].output_pair!=(j-1)*4 || red[j].op!=red[1].op)return;
    // Only the two single-frame programs and ordinary contiguous transfers
    // may inhabit this range. Check the actual bytes, not just the SSA edge.
    std::map<I,Mem> matrix,reads,writes;
    I last=start,firstWrite=stop;
    for(auto it=issued.lower_bound(start);it!=issued.lower_bound(stop);++it) {
      auto [at,op]=*it;
      if(op==one || op==two)continue;
      auto m=llvm::dyn_cast<Mem>(op);
      if(!m || m->hasAttr("delay3") || integer(op,"wave_count")!=1 ||
         integer(op,"group_count")!=1 || m.getRepeatInterval()!=1)return;
      const bool out=m.getOpcode()=="write";
      const I cnt=integer(op,"repeat_count");
      if(!out && m.getOpcode()!="read")return;
      if(at<cut) {
        last=std::max(last,at+cnt);
        if(!out)continue;
      }
      const I sr=m.getPackedStream();
      const I lane=sr-(out?(m.getHemisphere()?0:8):32);
      if(lane<0 || lane>=4 || (!out && m.getHemisphere()) ||
         cnt!=(at>=cut && out?1:rows) || (cnt>1 && integer(op,"address_stride")!=1))return;
      auto &map=at<cut?matrix:out?writes:reads;
      if(!map.emplace(4*m.getHemisphere()+lane,m).second)return;
      if(at>=cut && out)firstWrite=std::min(firstWrite,at);
    }
    if(matrix.size()!=8 || reads.size()!=4 || writes.size()!=8 || last>cut)return;
    for(auto [lane,m]:reads) {
      auto w=matrix.at(lane);
      if(m.getSlice()!=w.getSlice() || m.getBank()!=w.getBank() ||
         integer(m,"address")!=integer(w,"address"))return;
    }
    // NVX2 already rounds a multiply to FP32 and canonicalizes NaNs.
    // In this case multiplying the stored value by positive one again
    // cannot change even subnormals or the sign of zero. Feed both
    // feedback columns directly; do not apply this to arbitrary inputs.
    const bool direct=src[west].op==Alu::Multiply && red[0].rhs.bits==0x3f800000u;
    if(panel && !direct)return;
    const unsigned first=direct?1u:0u;
    const I feed=start+ftlpu::vxm_column_result(src[west])+
                 ftlpu::vxm_column_distance(west,base);
    I gain=cut+red[first].issue-feed;
    if(direct) {
      // Retain the complete matrix train, including its last SL. The
      // reduction has separate return SRs; keep the original full tail
      // whenever the reduction shares an issuing MEM queue.
      gain=std::min<I>(gain,stop-std::max(last+skew,start+integer(one,"frame_interval")));
      for(auto &[_,dst]:writes)
        for(auto it=issued.lower_bound(start);it!=issued.lower_bound(cut);++it) {
          auto m=llvm::dyn_cast<Mem>(it->second);
          if(m && m.getHemisphere()==dst.getHemisphere() &&
             m.getSlice()==dst.getSlice() && m.getBank()==dst.getBank())
            gain=std::min<I>(gain,integer(dst,"cycle")-
                (it->first+integer(m,"repeat_count")+skew+physicalIcuRefill()));
        }
    } else gain=std::min<I>(gain,firstWrite-last-skew-physicalIcuRefill());
    if(gain<=0)return;
    const bool single=!panel && direct && eastOnly(id,cut,stop,matrix,writes);
#ifdef FTLPU_EXPERIMENTAL_VXM_ALL_SPECIAL
    if(direct) {
      #include "StrictColumnReduction.inc"
    } else
#endif
    {
    if(cut+red[first].issue-feed-gain>ftlpu::kVxmColumnMaxDelay)return;
    for(unsigned j=first;j<3;++j) {
      const unsigned idx=base+j-first;
      auto &c=src[idx];c=red[j];
      c.issue+=cut-start-gain;
      c.lhs={Source::Column,direct || !j?west:base,Format::Fp32};
      if(j) {
        c.rhs.index=idx;
        c.output_pair+=2;
      }
    }
    // Keep the East bypass and the East feedback column at their
    // original issue offsets. No return changes port or lifetime.
    if(single) {
      src[west].emit=false;
      src[base]=ftlpu::VxmColumn{};
    }
    }
    try {
      auto image=ftlpu::encode_vxm_program_image(p);
      one->setAttr("ftlpu.column_program",s.b.getDenseI32ArrayAttr(
          llvm::ArrayRef<int32_t>(reinterpret_cast<const int32_t*>(image.data()),image.size())));
    } catch(const std::invalid_argument &) {return;}
#ifdef FTLPU_EXPERIMENTAL_VXM_ALL_SPECIAL
    for(unsigned j=0;j<16;++j)if(src[j].active)columnUse[j]+=rows;
#endif
    // The original FIFO-key plan predates single-sided returns. Keep
    // its two output routes, including on independently loaded streams.
    if(panel && planner.paddedPanelKeyWords && direct &&
       eastOnly(id,cut,stop,matrix,writes,rows))
      panelReturns.push_back({one,rows,matrix});
    s.set(one,"frame_interval",stop-start-gain);
    for(auto [_,m]:reads)m.erase();
    if(single)for(auto [lane,m]:matrix)if(lane>=4)m.erase();
    for(auto [lane,m]:writes) {
      if(single && lane>=4){m.erase();continue;}
      s.set(m,"packed_stream",m.getPackedStream()+4);
      s.set(m,"cycle",integer(m,"cycle")-gain);
    }
    two->erase();
    shifts[stop]=gain;
    until[cut]=stop;
    folded[cut]=start;
  };
  for(I i=1;i<I(planner.nodes.size());++i)attempt(i);
  if(shifts.empty())return;
  I total=0;
  for(auto &[end,gain]:shifts)gain=total+=gain;
  auto shift=[&](I t) {
    auto it=shifts.upper_bound(t);
    return it==shifts.begin()?t:t-std::prev(it)->second;
  };
  for(auto &op:s.function.front()) {
    if(op.hasAttr("cycle"))s.set(&op,"cycle",shift(integer(&op,"cycle")));
    if(llvm::isa<fc::schedule::TimelineOp>(op))
      for(auto key:{"start","end"})s.set(&op,key,shift(integer(&op,key)));
  }
  auto adjust=[&](llvm::json::Array &records) {
    for(auto &r:records)if(auto obj=r.getAsObject()) {
      for(auto key:{"nominal_end","end","start","serial_start","nominal_start"})
        if(auto t=obj->getInteger(key)) {
          I pos=*t;
          if(folded.count(pos))pos=folded.at(pos);
          else if(auto i=until.lower_bound(pos);i!=until.begin() && pos<std::prev(i)->second) {
            const I stop=std::prev(i)->second;
            (*obj)[key]=pos-shifts.at(stop);
            continue;
          }
          (*obj)[key]=shift(pos);
        }
    }
  };
  adjust(nodeRanges);adjust(physicalPlacements);adjust(s.transportDomains);
  s.cursor=shift(s.cursor);

  if(panelReturns.empty())return;
  // Check the *contracted* timeline. A return to east now comes from
  // the multiply itself, one hop earlier. Require a drained slice even
  // across banks. Keep the existing matrix and both feedback returns
  // whenever a plane cannot be retimed independently.
  struct Occupied { Op op; I first,end; };
  std::map<I,std::vector<Occupied>> eastSlices;
  for(auto &op:s.function.front())if(auto m=llvm::dyn_cast<Mem>(op)) {
    if(m.getHemisphere())continue;
    const I at=integer(&op,"cycle");
    const I last=at+(integer(&op,"repeat_count",1)-1)*integer(&op,"repeat_interval",1)+
        (integer(&op,"wave_count",1)-1)*integer(&op,"wave_interval",1)+
        (integer(&op,"group_count",1)-1)*integer(&op,"group_interval",1);
    eastSlices[m.getSlice()].push_back({&op,at,last+1});
  }
  auto shorten=[&](PanelReturn &candidate) {
    auto frame=candidate.frame;
    auto p=program(frame,candidate.rows);
    if(p.runs.size()!=1 || !p.runs[0].command.columns)return;
    auto &cols=p.runs[0].command.columns->columns;
    unsigned direct=16,copy=16,feedback=0;
    for(unsigned j=0;j<16;++j)if(cols[j].active && cols[j].emit) {
      const auto &c=cols[j];
      if(c.output!=Format::Fp32)return;
      if(c.output_pair==0 && c.op==Alu::Multiply && direct==16)direct=j;
      else if(c.output_pair==4 && c.op==Alu::Bypass && copy==16)copy=j;
      else if((c.output_pair==2 || c.output_pair==6) && ftlpu::vxm_column_reduce(c,j))
        feedback|=1u<<c.output_pair;
      else return;
    }
    if(direct>=16 || copy>=16 || copy!=direct+1 || feedback!=((1u<<2)|(1u<<6)) ||
       cols[copy].lhs.source!=Source::Column || cols[copy].lhs.index!=direct)return;
    const I product=ftlpu::vxm_column_result(cols[direct]);
    if(ftlpu::vxm_column_result(cols[copy])!=product+1)return;
    const I start=integer(frame,"cycle"),end=start+integer(frame,"frame_interval");
    // Include the idle interval before this frame in the SR flight test.
    // Placement coordinates already include every earlier contraction.
    I previous=0;
    for(auto &entry:physicalPlacements)if(auto r=entry.getAsObject()) {
      auto lo=r->getInteger("start"),hi=r->getInteger("end");
      if(!lo || !hi || *lo>=start)continue;
      if(*hi>start)return;
      previous=std::max<I>(previous,*hi);
    }
    if(start+product<previous+physicalStreamFlight())return;
    const I guard=skew+physicalIcuRefill();
    for(I i=0;i<4;++i) {
      auto m=candidate.matrix.at(i);
      auto hop=s.target.transport_latency(fc::target::StreamEndpoint::VxmResult,
          fc::target::StreamEndpoint::Mem,fc::target::StreamDirection::East,m.getSlice());
      if(!hop || m.getHemisphere() || m.getPackedStream()!=8+i)return;
      const I at=integer(m,"cycle")-1;
      if(at!=start+product+*hop || at<start+guard || at+candidate.rows+skew>end)return;
      for(auto &use:eastSlices.at(m.getSlice()))
        if(use.op!=m.getOperation() && use.first<at+candidate.rows+guard &&
           use.end+guard>at)return;
    }
    cols[direct].output_pair=4;
    cols[copy]=ftlpu::VxmColumn{};
    try {
      auto image=ftlpu::encode_vxm_program_image(p);
      frame->setAttr("ftlpu.column_program",s.b.getDenseI32ArrayAttr(
          llvm::ArrayRef<int32_t>(reinterpret_cast<const int32_t*>(image.data()),image.size())));
    } catch(const std::invalid_argument &) {return;}
    for(auto [lane,m]:candidate.matrix) {
      if(lane>=4)m.erase();
      else s.set(m,"cycle",integer(m,"cycle")-1);
    }
  };
  for(auto &r:panelReturns)shorten(r);
#endif
}

// The BF16 mirror travels outward past the local MEM tap to the FIFO.
// Keep both original result stores (including the BF16 conversion), and
// change only the private local write's consume bit. The FIFO now consumes
// the two SRs at their actual arrival edge, with no MEM round trip.
#include "PanelFifoPairing.inc"

void pipePanelFifo(std::set<I> &pairedCaptures) {
#ifdef FTLPU_EXPERIMENTAL_VXM_COLUMNS
  using fc::schedule::NativeVxmFramesOp;
  using fc::schedule::MemTransferOp;
  using fc::schedule::SxmOp;
  using fc::schedule::BindingOp;
  using fc::schedule::TimelineOp;
  using Op=mlir::Operation*;
  using E=fc::target::StreamEndpoint;
  using D=fc::target::StreamDirection;
  using M=MemTransferOp;
  using F=ftlpu::rtl::Format;
  using A=ftlpu::rtl::VxmOperation;
  if(!ftlpu::hw::config::kSxmUseFifo ||
     !planner.panelDirectFifo || !planner.panelFifoOverlap || !planner.panelSoftmaxColumns ||
     !planner.paddedPanelKeyWords || !planner.foldPanelReductions || planner.columnQK || planner.splitMxmResults ||
     planner.persistentState || weightPingPong || !graphScheduleEnabled ||
     !graphScheduleBoundary.empty() || (!planner.panelQueryPipeline && !s.transportDomains.empty()) ||
     s.target.streams().streams_per_direction!=32)return;
  const I word=s.target.memory().bytes_per_word,skew=s.target.throughput().tile_rows-1;
  const I refill=physicalIcuRefill(),guard=physicalStreamFlight()+skew;
  const auto path=s.target.transport_latency(E::VxmResult,E::SxmInput,D::East,0);
  if(!path || *path<=0 || word<=guard)return;
  for(auto &op:s.function.front()) {
    if(op.hasAttr("ready_cycle") || physicalPageFence(&op))return;
    if(auto t=llvm::dyn_cast<TimelineOp>(op);t && physicalTimelineFence(t.getName()) &&
       !t.getName().starts_with("imem.drain."))return;
    if(auto b=llvm::dyn_cast<BindingOp>(op);b && (physicalBindingFence(b) ||
       op.hasAttr("cycle") || op.hasAttr("start") || op.hasAttr("end") ||
       op.hasAttr("result_cycle")))return;
  }
  // Only the closed frame/FIFO pairs may move relative to one another.
  // A preceding instruction-memory drain must already be complete. Every
  // following drain moves together with its complete suffix.
  using Pair=ColumnFifoPacket;
  auto match=[&](I id,Op frame,Pair &p) {
    const auto &v=planner.nodes[id];
    const auto &f=planner.nodes[id+1];
    for(const auto *n:{&v,&f})
      if(n->deviceTaskDrain || (n->function && n->function->hasAttr("ftlpu.imem_drain_after")))
        return false;
    if(!frame || !llvm::isa<NativeVxmFramesOp>(frame) ||
       !v.function || !v.function->hasAttr("ftlpu.column_rows") ||
       !independentRegion(v) || v.activationWindow>=0 || f.activationWindow>=0 ||
       v.outputs.size()!=1 || v.outputs[0].dtype!="bf16" || v.outputs[0].shape!=V{word,word} ||
       !f.gatheredFifo || !f.mirroredJoin || f.fifoPanelRows || f.drainedFifoTile ||
       f.parallel>=0 || !f.in.empty() || f.inputs.size()!=1 || f.inputs[0].refs.empty() ||
       f.out.size()!=1 || captureBirth.count(id+1))return false;
    const auto ref=f.inputs[0].refs.front();
    if(ref.node!=id || ref.output || ref.index ||
       !f.inputs[0].refs.isWholeProducer(ref,word*word))return false;
    auto data=frame->getAttrOfType<mlir::DenseI32ArrayAttr>("ftlpu.column_program");
    if(!data || !frame->hasAttr("output_each") || frame->hasAttr("result_cycle") ||
       integer(frame,"frames")!=1 || integer(frame,"resident_count")!=word ||
       integer(frame,"resident_interval")!=1)return false;
    const auto words=data.asArrayRef();
    const auto image=ftlpu::decode_vxm_program_image({words.begin(),words.end()}).first;
    if(image.runs.size()!=1 || !image.runs[0].command.columns)return false;
    const auto &c=image.runs[0].command.columns->columns;
    if(!c[0].active || !c[0].emit || c[0].lhs.source!=ftlpu::VxmColumnSource::Stream ||
       c[0].rhs.source!=ftlpu::VxmColumnSource::Stream || c[0].lhs.index || c[0].rhs.index!=2 ||
       c[0].lhs.format!=F::Fp32 || c[0].rhs.format!=F::Fp32 || c[0].op!=A::Multiply || c[0].output!=F::Bf16 ||
       c[0].output_pair || !c[1].active || !c[1].emit || c[1].op!=A::Bypass ||
       c[1].output!=F::Bf16 || c[1].output_pair!=4 ||
       c[1].lhs.source!=ftlpu::VxmColumnSource::Column || c[1].lhs.index)return false;
    for(unsigned j=2;j<16;++j)if(c[j].active)return false;
    p.id=id;p.frame=frame;p.start=integer(frame,"cycle");p.commands.push_back(frame);
    Op it=frame->getNextNode();
    auto plain=[&](M m) {
      return m && !m->hasAttr("delay3") && !m->hasAttr("address_binding") &&
             !m->hasAttr("result_cycle") && !m->hasAttr("runtime_prefetch") &&
             integer(m,"repeat_interval")==1 && integer(m,"repeat_count")==word &&
             integer(m,"group_count")==1 && integer(m,"wave_count")==1;
    };
    std::map<I,M> io;
    for(;it && llvm::isa<M>(it);it=it->getNextNode()) {
      auto m=llvm::cast<M>(it);
      const I sr=m.getPackedStream();
      if(sr<0 || !plain(m) || !io.emplace(sr,m).second)return false;
      if(m.getOpcode()=="read") {
        if(m.getHemisphere() || sr<32 || sr>39)return false;
      } else if(m.getOpcode()!="write" || (m.getHemisphere()?sr>1:(sr<8 || sr>9)))return false;
      p.commands.push_back(it);
    }
    if(io.size()!=12 || !io.count(0) || !io.count(1) || !io.count(8) || !io.count(9))
      return false;
    while(it && llvm::isa<BindingOp>(it))it=it->getNextNode();
    if(!it || !llvm::isa<SxmOp>(it))return false;
    auto sx=llvm::cast<SxmOp>(it);
    if(sx.getOpcode()!="transpose" || sx.getHemisphere() || sx.getInputRow() ||
       it->getAttrOfType<mlir::StringAttr>("weight_layout")!=s.b.getStringAttr("vector_columns") ||
       it->hasAttr("result_cycle") || integer(it,"repeat_count",1)!=1 ||
       integer(it,"group_count",1)!=1 || integer(it,"wave_count",1)!=1 ||
       sx.getOutputRow() || sx.getOutputTile() ||
       sx.getSourceStreams()!=s.b.getI64ArrayAttr({16,17}) ||
       sx.getDestinationStreams()!=s.b.getI64ArrayAttr({52,53}))return false;
    p.sxm=it;p.commands.push_back(it);
    for(auto [sr,op]:io)p.io.emplace(sr,op.getOperation());
    const I original=integer(it,"cycle");
    const I returned=p.start+ftlpu::vxm_column_result(c[1]);
    p.advance=original-returned-*path;
    if(p.advance<=0)return false;
    std::set<I> seen;
    bool safe=true;
    for(it=it->getNextNode();it && llvm::isa<M>(it);it=it->getNextNode()) {
      auto m=llvm::cast<M>(it);
      const I sr=m.getPackedStream(),at=integer(it,"cycle");
      if(!plain(m) || integer(m,"address_stride")!=1 || !seen.insert(sr).second)return false;
      if(m.getOpcode()=="read") {
        if(sr<16 || sr>17 || m.getHemisphere())return false;
        auto w=io.at(sr-8);
        const auto a=s.target.transport_latency(E::VxmResult,E::Mem,D::East,m.getSlice());
        const auto b=s.target.transport_latency(E::Mem,E::SxmInput,D::East,m.getSlice());
        if(!a || !b || *a+*b!=*path || *b<=0 ||
           w.getSlice()!=m.getSlice() || w.getBank()!=m.getBank() || w.getAddress()!=m.getAddress() ||
           integer(w,"address_stride")!=1 || integer(w,"cycle")!=returned+*a ||
           at+*b!=original)return false;
        p.tap.insert(w.getOperation());p.skip.insert(it);
      } else {
        if(m.getHemisphere() ? (sr<20 || sr>21 || m.getOpcode()!="write") :
                               (sr<52 || sr>53 || m.getOpcode()!="write_tap"))return false;
        p.out.emplace(sr,it);
        // Both commands have identical unit SL skew. Even on distinct
        // banks, finish all previous SLs AND respect the ICU refill bound.
        for(auto [key,u]:io)
          if(u.getHemisphere()==m.getHemisphere() && u.getSlice()==m.getSlice() &&
             integer(u,"cycle")+word+std::max(skew+1,refill)>at-p.advance)safe=false;
      }
      p.commands.push_back(it);
    }
    if(seen!=std::set<I>{16,17,20,21,52,53} || !it || !llvm::isa<TimelineOp>(it) ||
       llvm::cast<TimelineOp>(it).getName()!=f.name)return false;
    p.line=it;
    if(!safe){p.advance=0;p.tap.clear();p.skip.clear();}
    return true;
  };
  // Relink a closed train with the same graph resource calendar. Nothing
  // in the actual Schedule is edited until the complete train fits. Both
  // boundaries retain a full flight; leave partial words on the old path.
  auto bundle=[&](I first,Op start) -> I {
    std::vector<Pair> pairs;
    Op cursor=start;
    I id=first;
    while(id+1<I(planner.nodes.size())) {
      Pair p{};
      if(!match(id,cursor,p))break;
      cursor=p.line->getNextNode();
      while(cursor && llvm::isa<BindingOp>(cursor))cursor=cursor->getNextNode();
      pairs.push_back(std::move(p));id+=2;
    }
    if(pairs.empty())return first+1;
    const I begin=pairs.front().start;
    I limit=s.cursor;
    for(Op o=start->getPrevNode();o;o=o->getPrevNode()) {
      if(o->hasAttr("cycle") && integer(o,"cycle")>=begin)return id;
      if(auto t=llvm::dyn_cast<TimelineOp>(o);t && physicalTimelineFence(t.getName()) &&
         integer(o,"end")>begin)return id;
    }
    for(Op o=cursor;o;o=o->getNextNode()) {
      if(o->hasAttr("cycle"))limit=std::min(limit,integer(o,"cycle"));
      if(auto t=llvm::dyn_cast<TimelineOp>(o);t && physicalTimelineFence(t.getName()))
        limit=std::min(limit,integer(o,"start"));
    }
    for(auto &entry:physicalPlacements)if(auto r=entry.getAsObject()) {
      const auto node=r->getInteger("node"),hi=r->getInteger("end");
      if(node && *node<first && hi && *hi>begin)return id;
    }
    // Every accepted transfer above is a plain, affine, whole-word
    // train on a concrete bank ICU. No page, compressed addressing,
    // extra wave or dynamic binding can enter this calendar. Retain
    // all stated port end times, SR flights and the intra-pair check.
    ResourceCalendar calendar(planner.panelFifoQueues ?
        ResourceCalendar::MemoryPorts::IndependentBanks :
        ResourceCalendar::MemoryPorts::SharedSlice);
    I end=begin+guard;
    const I origin=s.cursor+guard;
    std::map<I,I> shifts;
    for(size_t j=0;j<pairs.size();) {
      const size_t width=j+1<pairs.size() && prepareFifoPair(pairs[j],pairs[j+1])?2:1;
      std::vector<Op> trial;
      for(size_t h=0;h<width;++h) {
        auto &p=pairs[j+h];
        bool fifo=false;
        for(auto op:p.commands) {
          if(op==p.sxm)fifo=true;
          if(p.skip.count(op))continue;
          Op copy=op->clone();
          s.set(copy,"cycle",integer(op,"cycle")-p.start+origin-(fifo?p.advance:0));
          routeFifoPacket(op,copy,p,fifo);
          trial.push_back(copy);
        }
      }
      auto region=describePhysicalRegion(trial);
      for(auto op:trial)op->destroy();
      if(!region.fenceReason.empty() || region.first!=origin || !region.usesVxmState)return id;
      std::string reason;
      const I move=calendar.place(region,begin+guard,reason);
      if(move>=0)return id;
      calendar.commit(region,move);
      end=std::max(end,region.end+move);
      for(size_t h=0;h<width;++h) {
        auto &p=pairs[j+h];
        p.delta=origin+move-p.start;
        shifts[p.id]=p.delta;
        shifts[p.id+1]=p.delta-p.advance;
      }
      j+=width;
    }
    const I gain=limit-end-guard;
    if(gain<=0 || !llvm::any_of(pairs,[](const auto &p){return p.advance>0;}) ||
       !clearPanelTransfers(begin,limit))return id;
    translatePanelTransfers(limit,-gain);
    for(auto &p:pairs) {
      if(p.dual)pairedCaptures.insert(p.id);
      bool fifo=false;
      for(auto op:p.commands) {
        if(op==p.sxm)fifo=true;
        if(p.skip.count(op)){op->erase();continue;}
        routeFifoPacket(op,op,p,fifo);
        s.set(op,"cycle",integer(op,"cycle")+p.delta-(fifo?p.advance:0));
      }
      for(auto name:{"start","end"})s.set(p.line,name,integer(p.line,name)+p.delta-p.advance);
      if(p.advance)s.set(p.line,"start",integer(p.sxm,"cycle"));
    }
    for(Op op=cursor;op;op=op->getNextNode())
      for(auto key:{"cycle","start","end","result_cycle"})if(op->hasAttr(key))
        s.set(op,key,integer(op,key)-gain);
    for(auto records:{&nodeRanges,&physicalPlacements})
      for(auto &e:*records)if(auto r=e.getAsObject()) {
        auto node=r->getInteger("node");
        if(!node || *node<first)continue;
        const I delta=*node<id?shifts.at(*node):-gain;
        for(auto key:{"nominal_start","nominal_end","serial_start","start","end"})
          if(auto t=r->getInteger(key))(*r)[key]=*t+delta;
        if(*node<id && (*node-first)%2==1) {
          auto &p=pairs[(*node-first)/2];
          if(p.second && r->getString("capture_hemisphere"))(*r)["capture_hemisphere"]="west";
          if(p.second || p.dual)(*r)["shared_fifo_frame"]=p.second?p.id-2:p.id;
        }
        if(*node<id && (*node-first)%2==1 && r->getInteger("start")) {
          auto &p=pairs[(*node-first)/2];
          if(p.advance) {
            const I stamp=integer(p.sxm,"cycle");
            // The previous start was a MEM load, not the FIFO issue.
            // Move its serial counterpart by the same removed read hop.
            if(auto serial=r->getInteger("serial_start"))
              (*r)["serial_start"]=*serial+stamp-*r->getInteger("start");
            (*r)["start"]=stamp;
            (*r)["limiting_resource"]="vxm_fifo_direct";
          }
        }
      }
    s.cursor-=gain;
    return id;
  };
  for(I id=0;id+1<I(planner.nodes.size());) {
    if(!planner.nodes[id+1].gatheredFifo){++id;continue;}
    std::optional<I> at;
    for(auto &e:nodeRanges)if(auto r=e.getAsObject())
      if(r->getInteger("node")==id)at=r->getInteger("nominal_start");
    Op op=nullptr;
    if(at)for(auto &o:s.function.front())if(llvm::isa<NativeVxmFramesOp>(o) &&
        integer(&o,"cycle")==*at){op=&o;break;}
    id=op?bundle(id,op):id+1;
  }
#endif
}
