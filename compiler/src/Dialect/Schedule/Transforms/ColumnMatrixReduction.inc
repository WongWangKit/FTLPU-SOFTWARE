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
  if(!planner.columnQK || !planner.splitMxmResults || !graphScheduleEnabled ||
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
  auto program=[&](Op op) {
    auto a=op->getAttrOfType<mlir::DenseI32ArrayAttr>("ftlpu.column_program");
    if(!a || integer(op,"frames")!=1 || integer(op,"resident_count")!=word ||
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
  auto attempt=[&](I id) {
    auto &a=planner.nodes[id-1],&b=planner.nodes[id];
    if(!a.residentComputeRegion || !b.residentComputeRegion || a.deviceTaskDrain ||
       b.deviceTaskDrain || a.activationWindow>=0 || b.activationWindow>=0 ||
       a.parallel>=0 || b.parallel>=0 || !stage.count(id) || !stage.count(id-1) ||
       a.outputs.size()!=1 || a.outputs[0].shape!=V{word,word} ||
       a.outputs[0].dtype!="f32" || b.outputs.size()!=1 ||
       b.outputs[0].shape!=V{1,word} || b.outputs[0].dtype!="f32" ||
       b.inputs.size()!=1 || b.inputs[0].refs.empty())return;
    auto ref=b.inputs[0].refs.front();
    if(ref.node!=id-1 || ref.output || ref.index ||
       !b.inputs[0].refs.isWholeProducer(ref,word*word))return;
    const I start=stage.at(id-1),cut=stage.at(id);
    if(start>=cut || !frames.count(start) || !frames.count(cut) || folded.count(start))return;
    Op one=frames.at(start),two=frames.at(cut);
    const I stop=cut+integer(two,"frame_interval");
    if(start+integer(one,"frame_interval")>cut)return;
    auto p=program(one),q=program(two);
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
         cnt!=(at>=cut && out?1:word) || (cnt>1 && integer(op,"address_stride")!=1))return;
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
    const bool single=direct && eastOnly(id,cut,stop,matrix,writes);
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
    for(unsigned j=0;j<16;++j)if(src[j].active)columnUse[j]+=word;
#endif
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
#endif
}
