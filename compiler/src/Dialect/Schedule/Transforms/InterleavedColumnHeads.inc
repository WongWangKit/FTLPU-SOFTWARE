// One full-word probability train and an independent score reduction
// have the same cadence. Pack them into one NVX2 command. The score
// occupies the west return, while the probability FIFO keeps the east
// copy. Neither chain changes arithmetic or the rounding boundary.
// All edits are speculative until the enclosing placement succeeds.
struct ColumnPairEdits {
  std::map<Op,mlir::DictionaryAttr> before;
  std::vector<Op> remove;
  std::map<I,I> shift,end;
  void save(Op op){before.emplace(op,op->getAttrDictionary());}
  ~ColumnPairEdits(){
    for(auto &[op,attrs]:before)op->setAttrs(attrs);
  }
} columnPairs;
auto commitColumnPairs=[&]() {
  columnPairs.before.clear();
  for(auto op:columnPairs.remove)op->erase();
  for(auto [id,d]:columnPairs.shift)
    for(auto key:{"nominal_start","nominal_end","start","end"})
      if(auto t=report.at(id)->getInteger(key))(*report.at(id))[key]=*t+d;
  for(auto [id,end]:columnPairs.end)
    for(auto key:{"nominal_end","end"})
      if(report.at(id)->getInteger(key))(*report.at(id))[key]=end;
};
auto joinColumnPairs=[&]() {
  using F=ftlpu::rtl::Format;
  using Src=ftlpu::VxmColumnSource;
  using Alu=ftlpu::rtl::VxmOperation;
  if(!fillPrefix || s.target.streams().streams_per_direction!=32)return;
  const auto frameOp=[&](Job &j)->Op {
    Op found=nullptr;
    for(auto op:j.ops)if(llvm::isa<NativeVxmFramesOp>(op)) {
      if(found || integer(op,"cycle")!=j.at || integer(op,"frames")!=1 ||
         integer(op,"resident_count")!=word || integer(op,"resident_interval")!=1 ||
         !op->getAttrOfType<mlir::DenseI32ArrayAttr>("ftlpu.column_program"))return nullptr;
      found=op;
    }
    return found;
  };
  auto readProgram=[](Op op) {
    auto raw=op->getAttrOfType<mlir::DenseI32ArrayAttr>("ftlpu.column_program").asArrayRef();
    return ftlpu::decode_vxm_program_image(std::vector<uint32_t>(raw.begin(),raw.end())).first;
  };
  auto port=[](Op m)->Port {
    return {integer(m,"hemisphere"),integer(m,"slice"),integer(m,"bank")};
  };
  auto linked=[&](I producer,I consumer) {
    auto p=consumersByValue.find({producer,0});
    return p!=consumersByValue.end() && p->second==V{consumer} &&
        this->last.count({producer,0}) && this->last.at({producer,0})==consumer &&
        !retainedOutputHomes.count({producer,0});
  };
#if defined(FTLPU_EXPERIMENTAL_VXM_ALL_SPECIAL) && !defined(FTLPU_NVX2_DISABLE_HEAD_PAIRS)
  #include "DualColumnHeads.inc"
  #ifndef FTLPU_NVX2_DISABLE_QUAD_PROB
    #include "QuadColumnProbabilities.inc"
    #include "QuadColumnMaxima.inc"
  #endif
#endif
  // A mirrored home alone is insufficient: prove the omitted west
  // probability is dead through the next write to each physical row.
  std::map<Port,std::vector<Op>> queues;
  const std::set<Op> removed(columnPairs.remove.begin(),columnPairs.remove.end());
  for(auto &op:s.function.front())if(auto m=llvm::dyn_cast<MemTransferOp>(op))
    if(m.getHemisphere() && integer(&op,"cycle")>=left && !removed.count(&op))
      queues[port(&op)].push_back(&op);
  for(auto &[_,queue]:queues)
    std::sort(queue.begin(),queue.end(),[](Op a,Op b){return integer(a,"cycle")<integer(b,"cycle");});
  auto dead=[&](Op op) {
    const I base=integer(op,"address"),at=integer(op,"cycle");
    V alive(word,1);
    I leftRows=word;
    for(auto m:queues.at(port(op))) {
      if(integer(m,"cycle")<=at)continue;
      if(integer(m,"group_count")!=1 || integer(m,"wave_count")!=1 ||
         m->hasAttr("address_binding") || m->hasAttr("runtime_prefetch"))return false;
      auto code=llvm::cast<MemTransferOp>(m).getOpcode();
      I r=integer(m,"address")-base;
      for(I j=0;j<integer(m,"repeat_count");++j,r+=integer(m,"address_stride")) {
        if(r<0 || r>=word || !alive[r])continue;
        if(code!="write" && code!="write_tap")return false;
        alive[r]=0;
        if(!--leftRows)return true;
      }
    }
    return true;
  };
#ifdef FTLPU_EXPERIMENTAL_VXM_ALL_SPECIAL
  std::array<I,16> pairUse{};
#endif
  auto match=[&](Job &prob,Job &fifo,Job &score,Job &exp) {
    if(prob.unit!=5 || fifo.unit!=4 || score.unit!=5 || exp.unit!=5 ||
       prob.ids.size()!=1 || fifo.id!=prob.id+1 || score.id!=fifo.id+1 ||
       exp.id!=score.id+2 || score.ids.size()!=2 || exp.ids.size()!=2 ||
       !linked(prob.id,fifo.id) || !linked(score.id+1,exp.id))return false;
    const auto &t=planner.nodes[fifo.id],&b=planner.nodes[score.id];
    if(!t.mirroredJoin || t.inputs.size()!=1 || b.inputs.size()!=1 ||
       b.inputs[0].refs.empty())return false;
    auto q=b.inputs[0].refs.front();
    if(q.node<first || q.node>=prob.id || !planner.nodes[q.node].planarBf16Product ||
       q.output || q.index || !b.inputs[0].refs.isWholeProducer(q,word*word))return false;
    auto a=frameOp(prob),d=frameOp(score),e=frameOp(exp);
    if(!a || !d || !e)return false;
    auto x=readProgram(a),y=readProgram(d),z=readProgram(e);
    auto valid=[](const ftlpu::VxmProgram &p) {
      return p.runs.size()==1 && p.runs[0].command.columns;
    };
    if(!valid(x) || !valid(y) || !valid(z))return false;
    auto &ac=x.runs[0].command.columns->columns;
    auto &bc=y.runs[0].command.columns->columns;
    auto &ec=z.runs[0].command.columns->columns;
    auto input=[](const auto &in,unsigned pair) {
      return in.source==Src::Stream && in.format==F::Fp32 && in.index==pair && !in.delay;
    };
    unsigned root=y.runs[0].command.columns->first_column;
    unsigned diff=z.runs[0].command.columns->first_column;
    if(root>=15 || diff>=16 || x.runs[0].command.columns->first_column)return false;
    unsigned feedback=16;
    for(unsigned j=0;j<16;++j) {
      if(ac[j].active!=(j<2))return false;
      if(bc[j].active && j!=root && j!=root+1) {
        if(feedback!=16 || !ftlpu::vxm_column_reduce(bc[j],j))return false;
        feedback=j;
      }
      if(j!=diff && ec[j].active && (ec[j].lhs.source==Src::Stream || ec[j].rhs.source==Src::Stream))
        return false;
    }
    if(feedback==16 || !bc[root].active || !bc[root+1].active)return false;
    const auto &scale=bc[root], &copy=bc[root+1], &maximum=bc[feedback];
    if(ac[0].op!=Alu::Multiply || !ac[0].emit || ac[0].output_pair || ac[0].output!=F::Bf16 ||
       !input(ac[0].lhs,0) || !input(ac[0].rhs,2) ||
       ac[1].op!=Alu::Bypass || ac[1].lhs.source!=Src::Column || ac[1].lhs.index ||
       !ac[1].emit || ac[1].output_pair!=4 || ac[1].output!=F::Bf16 ||
       scale.op!=Alu::Multiply || scale.emit || !input(scale.lhs,0) ||
       scale.rhs.source!=Src::Immediate || copy.op!=Alu::Bypass ||
       !copy.emit || copy.output_pair!=4 || copy.lhs.source!=Src::Column || copy.lhs.index!=root ||
       maximum.op!=Alu::Max || maximum.output_pair!=6 ||
       maximum.lhs.source!=Src::Column || maximum.lhs.index!=root ||
       !ec[diff].active || ec[diff].op!=Alu::Subtract ||
       !input(ec[diff].lhs,0) || !input(ec[diff].rhs,2))return false;
    // All three trains are ordinary MEM macros. Preserve the original
    // slice, bank, row, per-byte phase and direction for every transfer.
    std::map<I,Op> ap,bp,cp;
    auto ports=[&](Job &job,Op frame,std::map<I,Op> &lanes) {
      for(auto op:job.ops)if(op!=frame) {
        auto m=llvm::dyn_cast<MemTransferOp>(op);
        if(!m || op->hasAttr("delay3") || op->hasAttr("address_binding") ||
           op->hasAttr("runtime_prefetch") || integer(op,"wave_count")!=1 ||
           integer(op,"group_count")!=1 || m.getRepeatInterval()!=1 ||
           (m.getOpcode()!="read" && m.getOpcode()!="write") ||
           (m.getOpcode()=="read")!=(m.getPackedStream()>=32) ||
           (m.getPackedStream()>=8 && m.getHemisphere()) ||
           (m.getPackedStream()<8 && !m.getHemisphere()) ||
           !lanes.emplace(m.getPackedStream(),op).second)return false;
      }
      return true;
    };
    if(!ports(prob,a,ap) || !ports(score,d,bp) || !ports(exp,e,cp) ||
       ap.size()!=12 || bp.size()!=12)return false;
    auto same=[](Op p,Op q) {
      for(auto key:{"slice","bank","address"})if(integer(p,key)!=integer(q,key))return false;
      return true;
    };
    std::set<Port> together,nextFrame;
    auto take=[&](auto &occupied,Op op,I side) {
      return occupied.emplace(side,integer(op,"slice"),integer(op,"bank")).second;
    };
    for(auto [sr,op]:ap) {
      if(sr<2) {
        if(integer(op,"repeat_count")!=word || integer(op,"address_stride")!=1 ||
           !ap.count(sr+8) || !same(op,ap.at(sr+8)) || !dead(op))return false;
      } else if(!((sr>=8 && sr<10) || (sr>=32 && sr<40)) || !take(together,op,0))return false;
    }
    for(auto [sr,op]:bp) {
      if(sr>=32 && sr<36) {
        if(!take(together,op,0) || integer(op,"repeat_count")!=word)return false;
      } else if(sr>=8 && sr<16) {
        if(!take(together,op,1) || !cp.count(sr+24) || !same(op,cp.at(sr+24)) ||
           integer(op,"repeat_count")!=(sr<12?word:1) ||
           integer(cp.at(sr+24),"repeat_count")!=word ||
           integer(cp.at(sr+24),"address_stride")!=(sr<12?1:0))return false;
      } else return false;
    }
    // The feedback scalar can reuse a consumed matrix/max row. In that
    // case the whole input train must leave the queue before the write,
    // even when the addresses differ. Never admit two reads, two writes,
    // or an overlapping matrix writer on one queue.
    std::set<Port> inputPorts;
    for(auto [sr,op]:cp) {
      if(sr>=40)return false;
      if(sr<32) {
        if(!take(nextFrame,op,integer(op,"hemisphere")))return false;
        continue;
      }
      if(!take(inputPorts,op,1))return false;
      if(take(nextFrame,op,1))continue;
#ifdef FTLPU_EXPERIMENTAL_VXM_ALL_SPECIAL
      const Port dest{1,integer(op,"slice"),integer(op,"bank")};
      bool retired=false;
      for(I w=4;w<8;++w)if(cp.count(w) && port(cp.at(w))==dest) {
        auto scalar=cp.at(w);
        if(!cp.count(w+8) || !same(scalar,cp.at(w+8)) ||
           integer(scalar,"repeat_count")!=1 || integer(cp.at(w+8),"repeat_count")!=1 ||
           integer(op,"repeat_count")!=word ||
           integer(scalar,"cycle")<integer(op,"cycle")+word+sl-1+physicalIcuRefill())return false;
        retired=true;
      }
      if(!retired)return false;
#else
      return false;
#endif
    }
    // The only intervening operation consumes this probability from
    // East. It may not alias a shifted read or write on either side.
    I capture=0;
    for(auto op:fifo.ops)if(auto m=llvm::dyn_cast<MemTransferOp>(op)) {
      if(m.getOpcode()=="read") {
        const I sr=m.getPackedStream();
        if(m.getHemisphere() || (sr!=16 && sr!=17) || !same(op,ap.at(sr-8)) ||
           m.getRepeatCount()!=word || integer(op,"address_stride")!=1)return false;
        ++capture;
      } else if(together.count(port(op)))return false;
    }
    if(capture!=2 || !ap.count(0) || !ap.count(1))return false;
#ifdef FTLPU_EXPERIMENTAL_VXM_ALL_SPECIAL
    // Keep the score's exact feedback distance, even across the long
    // return. Put the independent probability on two adjacent idle
    // columns without crossing the cut or changing either issue offset.
    unsigned slot=16;
    for(unsigned j=0;j<15;++j) {
      if(bc[j].active || bc[j+1].active || j+1==root)continue;
      if(slot==16 || pairUse[j]+pairUse[j+1]<pairUse[slot]+pairUse[slot+1])slot=j;
    }
    if(slot==16)return false;
    auto value=ac[0],mirror=ac[1];
    value.emit=false;
    mirror.lhs.index=slot;
    x.runs[0].command.columns->first_column=root;
    ac=bc;
    ac[slot]=value;
    ac[slot+1]=mirror;
    ac[root].lhs.index=4;
    ac[root+1].output_pair=0;
    ac[feedback].output_pair=2;
#else
    if(root || feedback!=3 || diff)return false;
    ac[0].emit=false;
    ac[2]=bc[0];ac[2].lhs.index=4;
    ac[3]=bc[1];ac[3].lhs.index=2;ac[3].output_pair=0;
    ac[5]=bc[3];ac[5].lhs.index=2;ac[5].rhs.index=5;ac[5].output_pair=2;
#endif
    ec[diff].lhs.index=8;ec[diff].rhs.index=10;
    auto encode=[&](const ftlpu::VxmProgram &p) {
      auto bits=ftlpu::encode_vxm_program_image(p);
      return s.b.getDenseI32ArrayAttr(llvm::ArrayRef<int32_t>(
          reinterpret_cast<const int32_t*>(bits.data()),bits.size()));
    };
    mlir::DenseI32ArrayAttr image,follow;
    try {image=encode(x);follow=encode(z);}
    catch(const std::invalid_argument &){return false;}
#ifdef FTLPU_EXPERIMENTAL_VXM_ALL_SPECIAL
    ++pairUse[slot];
    ++pairUse[slot+1];
#endif
    columnPairs.save(a);columnPairs.save(e);
    a->setAttr("ftlpu.column_program",image);
    e->setAttr("ftlpu.column_program",follow);
    s.set(a,"frame_interval",std::max(integer(a,"frame_interval"),integer(d,"frame_interval")));
    columnPairs.remove.push_back(d);
    for(I sr:{0,1}) {
      auto op=ap.at(sr);
      columnPairs.remove.push_back(op);
      prob.ops.erase(std::find(prob.ops.begin(),prob.ops.end(),op));
    }
    for(auto [sr,op]:bp) {
      columnPairs.save(op);
      s.set(op,"packed_stream",sr<32?sr-8:sr+8);
      if(sr<32)s.set(op,"hemisphere",1);
      s.set(op,"cycle",integer(op,"cycle")+prob.at-score.at);
      prob.ops.push_back(op);
    }
    for(auto [sr,op]:cp)if(sr>=32) {
      columnPairs.save(op);
      s.set(op,"hemisphere",1);s.set(op,"packed_stream",sr+16);
    }
    prob.end=std::max(prob.end,prob.at+score.end-score.at);
    for(I id:score.ids) {
      columnPairs.shift[id]=prob.at-score.at;
      prob.ids.push_back(id);
    }
    return true;
  };
  // Keep the first matrix wave free to retire on narrow W8 pages.
  // Only combine complete interior chains after a context was drained.
  bool context=false;
  for(I i=0;i+3<I(jobs.size());++i) {
    auto &j=jobs[i];
    if(j.unit<4 && planner.nodes[j.id].outputs.front().dtype=="bf16")context=true;
    if(context && match(j,jobs[i+1],jobs[i+2],jobs[i+3]))jobs.erase(jobs.begin()+i+2);
  }
  if(!columnPairs.remove.empty())
    for(I i=0;i<I(jobs.size());++i)for(I id:jobs[i].ids)owner[id]=i;
};
joinColumnPairs();
