#include "ForwardReductionCaptures.inc"

// Two independent sums of squares may share the VXM frame. The FP32
// updates on each column are unchanged and the scalar adds remain in
// their original order. Re-place the frames against the actual SXM and
// MEM calendars, including captures still in flight on either side.
void parallelRowReductions() {
#if defined(FTLPU_EXPERIMENTAL_VXM_COLUMNS) && defined(FTLPU_EXPERIMENTAL_VXM_ALL_SPECIAL)
  using namespace fc::schedule;
  using Op=mlir::Operation*;
  using Src=ftlpu::VxmColumnSource;
  using Alu=ftlpu::rtl::VxmOperation;
  const I word=s.target.memory().bytes_per_word;
  if(!graphScheduleEnabled || weightPingPong || s.target.streams().streams_per_direction!=32 ||
     planner.nodes.empty() || !planner.nodes.back().function ||
     !planner.nodes.back().function->hasAttr("ftlpu.column_affine"))return;

  using Frame=ReductionFrame;
  using Group=ReductionGroup;
  std::vector<ReductionCapture> inputs;
  std::vector<Frame> jobs;
  std::map<I,J*> regions,nodes;
  I captures=0,join=-1;
  for(auto &j:nodeRanges)if(auto *o=j.getAsObject())
    if(auto id=o->getInteger("node"))nodes[*id]=o;
  for(auto &j:physicalPlacements) {
    auto *o=j.getAsObject();
    if(!o)return;
    auto at=o->getInteger("start"),end=o->getInteger("end"),id=o->getInteger("node");
    if(!at || !end || !id || *id<0 || *id>=I(planner.nodes.size()) ||
       o->getString("role")!="kernel" || !nodes.count(*id) ||
       !regions.emplace(*id,o).second)return;
    auto &n=planner.nodes[*id];
    if(n.deviceTaskDrain)return;
    if(join>=0)continue;
    if(!o->getBoolean("sram_closed").value_or(false)) {
      if(!n.mirroredJoin || jobs.empty() || *at<jobs.back().end)return;
      join=*id;
    } else if(n.gatheredFifo) {
      if(!jobs.empty())return;
      inputs.push_back({*id,nullptr,{}});
      ++captures;
    } else {
      if(!n.function || n.outputs.size()!=1 || n.outputs.front().shape!=V{1,word} ||
         n.outputs.front().dtype!="f32" || (!jobs.empty() && jobs.back().end>*at))return;
      jobs.push_back(Frame{*id,*at,*end,nullptr,{}});
    }
  }
  I operations=jobs.size();
  for(auto &job:jobs) {
    const auto &n=planner.nodes[job.id];
    if(n.function->hasAttr("ftlpu.column_adds")) {
      if(n.inputs.size()<3 || n.inputs.size()>5)return;
      operations+=I(n.inputs.size())-2;
    }
  }
  if(join<0 || captures<2 || operations!=2*captures)return;
  const I oldTail=jobs.back().end;
  ResourceCalendar calendar;
  // A pair of adjacent captured words may start at an unaligned row
  // after a small broadcast table. Track actual SRAM rows in this
  // private calendar so two disjoint words do not alias the same
  // boundary bucket. Queue occupancy and refill still cover each macro.
  auto describe=[&](llvm::ArrayRef<Op> ops) {
    return describePhysicalRegion(ops,false,false,false,/*exactRows=*/true);
  };
  std::vector<Op> fifo,tail;
  I count=0,frames=0;
  for(auto &item:s.function.front()) {
    Op op=&item;
    if(auto b=llvm::dyn_cast<BindingOp>(op)) {
      if(physicalBindingFence(b))return;
      continue;
    }
    if(auto t=llvm::dyn_cast<TimelineOp>(op)) {
      if(physicalTimelineFence(t.getName()))return;
      if(frames==0) {
        auto r=describe(fifo);
        if(!r.fenceReason.empty() || r.empty())return;
        r.closed=true;
        calendar.commit(r,0);
        if(count>=captures)return;
        inputs[count].timeline=op;
        inputs[count].ops.swap(fifo);
        ++count;
      } else if(frames==I(jobs.size()) && integer(op,"start")>=oldTail-1)tail.push_back(op);
      else return;
      continue;
    }
    if(!op->hasAttr("cycle") || physicalPageFence(op) || op->hasAttr("delay3") ||
       op->hasAttr("ready_cycle") || op->hasAttr("result_cycle"))return;
    const I at=integer(op,"cycle");
    if(at>=oldTail) {
      tail.push_back(op);
      continue;
    }
    if(llvm::isa<NativeVxmFramesOp>(op)) {
      if(frames>=I(jobs.size()) || count!=captures || !fifo.empty() || at!=jobs[frames].at ||
         integer(op,"frames")!=1 || integer(op,"resident_interval")!=1 ||
         !op->getAttrOfType<mlir::DenseI32ArrayAttr>("ftlpu.column_program"))return;
      jobs[frames++].issue=op;
    }
    if(!frames)fifo.push_back(op);
    else {
      auto &f=jobs[frames-1];
      if(at<f.at || at>=f.end || (op!=f.issue && !llvm::isa<MemTransferOp>(op)))return;
      f.members.push_back(op);
    }
  }
  if(frames!=I(jobs.size()) || tail.empty())return;

  // Prepare reversible trials at a late anchor. The common resource
  // calendar can only advance a trial, never delay an already valid op.
  std::map<Op,mlir::DictionaryAttr> before;
  std::vector<Op> remove;
  auto restore=llvm::make_scope_exit([&]{for(auto &[op,a]:before)op->setAttrs(a);});
  auto decode=[](Op op) {
    auto raw=op->getAttrOfType<mlir::DenseI32ArrayAttr>("ftlpu.column_program").asArrayRef();
    return ftlpu::decode_vxm_program_image(std::vector<uint32_t>(raw.begin(),raw.end())).first;
  };
  const auto producer=[&](const Frame &f)->I {
    const auto &inputs=planner.nodes[f.id].inputs;
    if(inputs.empty() || inputs.front().refs.empty())return -1;
    const I id=inputs.front().refs.front().node;
    if(id<0 || !regions.count(id) || !planner.nodes[id].gatheredFifo)return -1;
    for(const auto &input:inputs)
      if(input.refs.empty() || llvm::any_of(input.refs,[&](auto r){return r.node!=id;}))return -1;
    return id;
  };
  std::vector<Group> accepted;
  I cursor=jobs.front().at;
  const I anchor=s.cursor+physicalStreamFlight();
  for(I i=0;i<frames;) {
    auto &a=jobs[i];
    const I src=producer(a);
    I n=1;
    if(src>=0 && i+1<frames && producer(jobs[i+1])>=0 &&
       integer(a.issue,"resident_count")==word && integer(jobs[i+1].issue,"resident_count")==word)
      n=2;
    std::vector<Op> ops;
    auto encoded=decode(a.issue);
    if(encoded.runs.size()!=1 || !encoded.runs.front().command.columns)return;
    auto &packed=*encoded.runs.front().command.columns;
    if(packed.first_column)return;
    I width=0,span=0;
    std::set<std::tuple<I,I,I>> ports;
    for(I k=0;k<n;++k) {
      auto &job=jobs[i+k];
      if(auto id=producer(job);id>=0)
        cursor=std::max(cursor,I(*regions.at(id)->getInteger("end")));
      span=std::max(span,integer(job.issue,"frame_interval"));
      if(n>1) {
        auto image=decode(job.issue);
        if(image.runs.size()!=1 || !image.runs.front().command.columns)return;
        auto &p=*image.runs.front().command.columns;
        if(p.first_column)return;
        const I offset=width;
        std::set<I> emitted;
        for(I c=0;c<16;++c) {
          auto col=p.columns[c];
          if(!col.active)continue;
          if(c+offset!=width || width>=16 ||
             (col.op!=Alu::Multiply && col.op!=Alu::Add && col.op!=Alu::Bypass))return;
          if(col.emit) {
            if(!ftlpu::vxm_column_reduce(col,c) || col.op!=Alu::Add ||
               !emitted.insert(col.output_pair).second)return;
            col.output_pair+=2*k;
          }
          for(auto in:{&col.lhs,&col.rhs}) {
            if(in->source==Src::Column)in->index+=offset;
            if(in->source==Src::Stream) {
              if(in->index || in->format!=ftlpu::rtl::Format::Bf16)return;
              in->index+=k;
            }
          }
          packed.columns[width++]=col;
        }
        if(emitted!=std::set<I>{0,4})return;
      }
      std::set<I> seen;
      for(auto op:job.members) {
        before.emplace(op,op->getAttrDictionary());
        if(op==job.issue && k) {remove.push_back(op);continue;}
        if(op!=job.issue && n>1) {
          auto m=llvm::cast<MemTransferOp>(op);
          const I sr=m.getPackedStream(),side=m.getHemisphere();
          if(integer(op,"wave_count",1)!=1 || integer(op,"group_count",1)!=1 ||
             integer(op,"repeat_interval",1)!=1 ||
             !ports.emplace(side,integer(op,"slice"),integer(op,"bank")).second ||
             !seen.insert(sr).second)return;
          if(m.getOpcode()=="read") {
            if(side || (sr!=32 && sr!=33) || m.getRepeatCount()!=word)return;
            s.set(op,"packed_stream",sr+2*k);
          } else if(m.getOpcode()=="write") {
            if(sr/4!=(side?0:2) || m.getRepeatCount()!=1)return;
            s.set(op,"packed_stream",sr+4*k);
          } else return;
        }
        s.set(op,"cycle",anchor+integer(op,"cycle")-job.at);
        ops.push_back(op);
      }
      if(n>1 && seen.size()!=10)return;
    }
    if(n>1) {
      try {
        ftlpu::validate_vxm_columns(packed,word,1);
        auto image=ftlpu::encode_vxm_program_image(encoded);
        a.issue->setAttr("ftlpu.column_program",s.b.getDenseI32ArrayAttr(llvm::ArrayRef<int32_t>(
             reinterpret_cast<const int32_t*>(image.data()),image.size())));
        s.set(a.issue,"frame_interval",span);
      } catch(const std::invalid_argument &){return;}
    }
    auto plan=describe(ops);
    if(plan.empty() || !plan.fenceReason.empty() || plan.first!=anchor || plan.end!=anchor+span)return;
    plan.closed=true;
    std::string reason;
    const I delta=calendar.place(plan,cursor,reason);
    if(delta>=0)return;
    calendar.commit(plan,delta);
    for(auto op:ops)s.set(op,"cycle",integer(op,"cycle")+delta);
    accepted.push_back({i,i+n,anchor+delta,plan.end+delta,std::move(reason)});
    cursor=plan.end+delta;
    i+=n;
  }
  // The factor transpose and all its readers move as one closed suffix.
  // They must start after both fabrics of the input captures have drained.
  if(remove.empty() || cursor>=oldTail)return;
  for(const auto &[id,r]:regions)
    if(planner.nodes[id].gatheredFifo && *r->getInteger("end")+physicalStreamFlight()>cursor)return;
  forwardReductionCaptures(inputs,jobs,accepted,remove,nodes,regions,cursor);
  const I left=oldTail-cursor;
  for(auto op:tail)for(auto f:{"start","end","cycle"})
    if(op->hasAttr(f))s.set(op,f,integer(op,f)-left);
  for(auto &g:accepted)for(I j=g.first;j<g.last;++j) {
    const I id=jobs[j].id;
    auto &r=*regions.at(id);
    r["start"]=g.at;r["end"]=g.end;
    r["advanced_by"]=*r.getInteger("serial_start")-g.at;
    r["limiting_resource"]=g.reason;
    if(g.last>g.first+1) {
      r["frame_owner"]=jobs[g.first].id;
      r["parallel_reductions"]=g.last-g.first;
    }
    (*nodes.at(id))["nominal_start"]=g.at;
    (*nodes.at(id))["nominal_end"]=g.end;
  }
  for(auto [id,r]:regions)if(id>=join) {
    for(auto f:{"start","end"})(*r)[f]=*r->getInteger(f)-left;
    (*r)["advanced_by"]=*r->getInteger("serial_start")-*r->getInteger("start");
    for(auto f:{"nominal_start","nominal_end"})
      if(auto t=nodes.at(id)->getInteger(f))(*nodes.at(id))[f]=*t-left;
  }
  for(auto &rec:s.transportDomains)if(auto r=rec.getAsObject())
    if(r->getInteger("start").value_or(-1)>=oldTail-1)
      for(auto f:{"start","end"})if(auto t=r->getInteger(f))(*r)[f]=*t-left;
  before.clear();
  for(auto op:remove)op->erase();
  s.cursor-=left;
  fencePhysicalRegions(s.cursor);
#endif
}
