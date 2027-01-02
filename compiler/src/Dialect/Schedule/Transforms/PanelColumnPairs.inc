// A panel reduction normally returns two replicas each of its matrix
// and feedback. Pair independent words when exactly one copy of each is
// live. Keep all FP32 row operations in order, including EXP, its square
// and both feedback chains. No reassociation across the word boundary.
llvm::json::Array pairPanelColumns() {
  llvm::json::Array report;
#if defined(FTLPU_EXPERIMENTAL_VXM_COLUMNS) && defined(FTLPU_EXPERIMENTAL_VXM_ALL_SPECIAL)
  using Op=mlir::Operation*;
  using M=fc::schedule::MemTransferOp;
  using F=fc::schedule::NativeVxmFramesOp;
  using B=fc::schedule::BindingOp;
  using T=fc::schedule::TimelineOp;
  using A=ftlpu::rtl::VxmOperation;
  using U=ftlpu::VxmColumnSource;
  using Format=ftlpu::rtl::Format;
  using C=ftlpu::VxmColumnProgram;
  const I rows=s.target.memory().bytes_per_word;
  const I skew=s.target.throughput().tile_rows-1;
  const I refill=physicalIcuRefill();
  if(!planner.panelQueryPipeline || !planner.foldPanelReductions ||
     !planner.panelDirectFifo || !planner.panelSoftmaxColumns ||
     !graphScheduleEnabled || !graphScheduleBoundary.empty() ||
     weightPingPong || planner.persistentState || !pairedWindows.empty() ||
     s.target.streams().streams_per_direction!=32 || rows<2 ||
     !planner.policies.get("ftlpu.vxm_output_each"))return report;
  using Queue=std::tuple<I,I,I>;
  std::multimap<I,Op> issued;
  std::map<Queue,std::map<I,Op>> accesses;
  std::map<I,Op> frames;
  auto queue=[&](M m)->Queue{return {I(m.getHemisphere()),I(m.getSlice()),integer(m,"bank")};};
  for(auto &o:s.function.front()) {
    if(o.hasAttr("ready_cycle") || physicalPageFence(&o))return report;
    if(auto b=llvm::dyn_cast<B>(o);b && physicalBindingFence(b))return report;
    if(llvm::isa<T>(o))issued.emplace(integer(&o,"start"),&o);
    if(!o.hasAttr("cycle"))continue;
    const I t=integer(&o,"cycle");
    issued.emplace(t,&o);
    if(llvm::isa<F>(o))frames.emplace(t,&o);
    if(auto m=llvm::dyn_cast<M>(o))
      if(!accesses[queue(m)].emplace(t,&o).second)return report;
  }
  const auto simple=[&](M m) {
    return !m->hasAttr("address_binding") && !m->hasAttr("delay3") &&
           !m->hasAttr("outer_group_size") && !m->hasAttr("runtime_prefetch") &&
           integer(m,"wave_count")==1 && integer(m,"group_count")==1 &&
           integer(m,"repeat_count")>=1 && m.getRepeatInterval()==1;
  };
  // An overwritten byte stops being live without invalidating the proof
  // for any other row. Non-affine accesses fail closed.
  auto unused=[&](M m) {
    const auto &ops=accesses.at(queue(m));
    const I start=integer(m,"cycle"),base=integer(m,"address");
    I n=integer(m,"repeat_count"),pending=n;
    if(n!=1 && integer(m,"address_stride")!=1)return false;
    V alive(n,1);
    for(auto it=ops.upper_bound(start);pending && it!=ops.end();++it) {
      auto u=llvm::cast<M>(it->second);
      if(it->first<start+n || u->hasAttr("address_binding") || u->hasAttr("outer_group_size") ||
         u->hasAttr("runtime_prefetch"))return false;
      I a=integer(u,"address")-base,d=integer(u,"address_stride");
      const I count=integer(u,"repeat_count"),waves=integer(u,"wave_count"),
              groups=integer(u,"group_count");
      if(count<1 || waves<1 || groups<1)return false;
      I lo=a,hi=a;
      auto extent=[&](I length,I stride) {
        const I delta=(length-1)*stride;
        lo+=std::min<I>(0,delta); hi+=std::max<I>(0,delta);
      };
      extent(count,d);
      extent(waves,integer(u,"wave_address_stride"));
      extent(groups,integer(u,"group_address_stride"));
      if(hi<0 || lo>=n)continue;
      // Singletons have no second issue. The saved repetition interval
      // in a reciprocal seed load does not expand its address footprint.
      if(waves!=1 || groups!=1 || (count>1 && !simple(u)))return false;
      for(I j=0;j<count;++j,a+=d)if(a>=0 && a<n && alive[a]) {
        if(u.getOpcode()!="write" && u.getOpcode()!="write_tap")return false;
        alive[a]=0;--pending;
      }
    }
    return true;
  };
  std::map<I,I> starts;
  for(auto &r:nodeRanges)if(auto rec=r.getAsObject())
    if(auto id=rec->getInteger("node"))
      if(auto t=rec->getInteger("nominal_start"))starts[*id]=*t;
  struct Block {
    I start,end;
    Op frame;
    ftlpu::VxmProgram image;
    I first,width,feedback,copy;
    std::map<I,Op> lanes;
  };
  auto parse=[&](I id,I floor,Block &b) {
    auto &a=planner.nodes[id],&r=planner.nodes[id+1];
    if(!starts.count(id) || !starts.count(id+1) ||
       starts.at(id)!=starts.at(id+1) || !frames.count(starts.at(id)) ||
       a.outputs.size()!=1 || r.outputs.size()!=1 ||
       a.outputs.front().shape!=V{rows,rows} || r.outputs.front().shape!=V{1,rows} ||
       r.inputs.size()!=1 || r.inputs[0].refs.empty())return false;
    auto ref=r.inputs[0].refs.front();
    if(ref.node!=id || ref.output || ref.index ||
       !r.inputs[0].refs.isWholeProducer(ref,rows*rows))return false;
    for(auto &input:a.inputs)
      for(auto [producer,output]:input.refs.producers())if(producer>=floor)return false;
    for(I j:{id,id+1}) {
      const Key key{j,0};
      auto &n=planner.nodes[j];
      if(!n.function || !n.function->hasAttr("ftlpu.column_rows") ||
         n.function->hasAttr("ftlpu.imem_drain_after") || n.deviceTaskDrain ||
         n.activationWindow>=0 || n.parallel>=0 || n.outputs[0].dtype!="f32" ||
         retainedOutputHomes.count(key) || publicTileSources.count(key) ||
         !last.count(key) || last.at(key)<floor+4)return false;
    }
    b.start=starts.at(id);
    auto frame=b.frame=frames.at(b.start);
    b.end=b.start+integer(frame,"frame_interval");
    auto attr=frame->getAttrOfType<mlir::DenseI32ArrayAttr>("ftlpu.column_program");
    if(!attr || !frame->hasAttr("output_each") || integer(frame,"frames")!=1 ||
       integer(frame,"resident_count")!=rows || integer(frame,"resident_interval")!=1)return false;
    auto data=attr.asArrayRef();
    b.image=ftlpu::decode_vxm_program_image(std::vector<uint32_t>(data.begin(),data.end())).first;
    if(b.image.runs.size()!=1 || !b.image.runs[0].command.columns)return false;
    auto &p=*b.image.runs[0].command.columns;
    auto &cols=p.columns;
    b.first=p.first_column;
    b.width=cols[b.first].op==A::Multiply?1:4;
    const I d=b.first+b.width-1;
    if(d>=16 || cols[d].op!=A::Multiply ||
       cols[b.first].lhs.source!=U::Stream || cols[b.first].lhs.format!=Format::Fp32)return false;
    if(b.width==1) {
      if(cols[d].rhs.source!=U::Immediate)return false;
    } else {
      auto &sub=cols[b.first];
      if(sub.op!=A::Subtract || sub.rhs.source!=U::Stream || sub.rhs.format!=Format::Fp32 ||
         cols[d-2].op!=A::Multiply || cols[d-2].rhs.source!=U::Immediate ||
         cols[d-1].op<A::Special0 || ftlpu::vxm_column_lut(d-1,cols[d-1])!=0 ||
         cols[d].rhs.source!=U::Column || cols[d].rhs.index!=d-1)return false;
    }
    I mask=0;
    b.copy=b.feedback=-1;
    for(I j=0;j<16;++j)if(cols[j].active) {
      const auto &c=cols[j];
      if(c.output!=Format::Fp32)return false;
      if(j>=b.first && j<=d) {
        if(c.emit!=(j==d))return false;
        if(j!=b.first && (c.lhs.source!=U::Column || c.lhs.index!=j-1))return false;
      } else if(c.emit && c.lhs.source==U::Column && c.lhs.index==d) {
        if(c.op==A::Bypass && c.output_pair==4 && b.copy<0)b.copy=j;
        else if(c.op==(b.width==1?A::Max:A::Add) && ftlpu::vxm_column_reduce(c,j) &&
                (c.output_pair==2 || c.output_pair==6)) {
          if(c.output_pair==2)b.feedback=j;
        } else return false;
      } else return false;
      if(c.emit) {
        if(mask&(1<<c.output_pair))return false;
        mask|=I(1)<<c.output_pair;
      }
    }
    if(b.feedback<0 || mask!=(0x54|(b.copy>=0)) || cols[d].output_pair!=(b.copy>=0?0:4))return false;
    for(auto it=issued.lower_bound(b.start);it!=issued.lower_bound(b.end);++it) {
      auto op=it->second;
      if(op==frame)continue;
      auto m=llvm::dyn_cast<M>(op);
      if(!m || !simple(m) || !b.lanes.emplace(m.getPackedStream(),op).second)return false;
    }
    std::set<I> ports={4,8,12,32+2*I(cols[b.first].lhs.index)};
    if(b.width>1)ports.insert(32+2*I(cols[b.first].rhs.index));
    if(b.copy>=0)ports.insert(0);
    if(b.lanes.size()!=4*ports.size())return false;
    for(I port:ports)for(I j=0;j<4;++j) {
      if(!b.lanes.count(port+j))return false;
      auto m=llvm::cast<M>(b.lanes.at(port+j));
      const bool read=port>=32,scalar=port==4 || port==12;
      if(m.getOpcode()!=(read?"read":"write") || m.getHemisphere()!=(read?port>=48:port<8) ||
         integer(m,"repeat_count")!=(scalar?1:rows) ||
         integer(m,"cycle")+(scalar?1:rows)>b.end)return false;
      if((port==0 || port==12) && !unused(m))return false;
    }
    return true;
  };  struct Edit {I time,sr;};
  struct Bundle {
    I begin,end,period;
    Op keep;
    std::vector<uint32_t> code;
    std::map<Op,Edit> timed;
    std::set<Op> remove;
  };
  std::map<I,Bundle> bundles;
  std::map<I,I> cuts;
  const auto tryPair=[&](I id) {
    Block a{},b{};
    if(!parse(id,id,a) || !parse(id+2,id,b) || a.width!=b.width ||
       a.end+refill>b.start || !clearPanelTransfers(a.start,b.end) ||
       issued.lower_bound(a.end)!=issued.lower_bound(b.start))return false;
    // Both are closed kernels with no other resident command in flight.
    I seen=0;
    for(auto &e:physicalPlacements)if(auto obj=e.getAsObject()) {
      auto lo=obj->getInteger("start"),hi=obj->getInteger("end");
      if(!lo || !hi || *lo>=b.end || *hi<=a.start)continue;
      auto producer=obj->getInteger("node");
      auto role=obj->getString("role");
      if(!producer || !role || *role!="kernel" || *producer<id || *producer>=id+4 ||
         *lo!=starts.at(*producer) || *hi>(*producer<id+2?a.end:b.end))return false;
      seen|=I(1)<<(*producer-id);
    }
    if(seen!=15)return false;
    Bundle result{};
    result.begin=a.start;
    result.end=b.end;
    result.keep=a.frame;
    result.remove.insert(b.frame);
    C graph{};
    // Put the second feedback on the return path. Two consecutive
    // scalars can then use a single packed gather bank, with full refill.
    graph.first_column=2;
    const bool exp=a.width>1;
    auto &cols=graph.columns;
    std::set<I> inputs;
    // Simple MEM transfers use one ICU and one single-port SRAM bank.
    // A slice's other bank has a different queue. Charge the full train
    // and refill to its bank; never infer independence from row numbers.
    const bool separateBanks=planner.panelBankedColumns;
    std::map<Queue,std::vector<Op>> portUses;
    I latest=0;
    auto chain=[&](Block &block,I j) {
      auto &old=block.image.runs[0].command.columns->columns;
      const I base=graph.first_column+j*(block.width+1);
      const I first=block.first,d=first+block.width-1,ret=base+block.width-1;
      const I fb=j?graph.first_column-1:ret+1;
      const I lhs=old[first].lhs.index*2+32;
      const I rhs=exp?old[first].rhs.index*2+32:-1;
      I input=lhs;
      if(exp) {
        const auto &other=a.image.runs[0].command.columns->columns[a.first];
        if(lhs==rhs || old[first].issue!=other.issue || rhs!=32+2*I(other.rhs.index))return false;
        if(j)for(I l=0;l<4;++l) {
          auto u=llvm::cast<M>(a.lanes.at(rhs+l)),v=llvm::cast<M>(b.lanes.at(rhs+l));
          if(queue(u)!=queue(v) || integer(u,"address")!=integer(v,"address") ||
             integer(u,"address_stride")!=0 || integer(v,"address_stride")!=0 ||
             integer(u,"cycle")-a.start!=integer(v,"cycle")-b.start)return false;
          result.remove.insert(v.getOperation());
        }
        if(!j)inputs.insert(rhs);
      }
      if(inputs.count(input)) {
        const I lo=input>=48?48:32;
        for(input=lo;input<lo+16 && inputs.count(input);input+=4){}
        if(input>=lo+16)return false;
      }
      inputs.insert(input);
      for(I offset=0;offset<block.width;++offset) {
        auto &c=cols[base+offset];
        c=old[first+offset];
        if(c.op>=A::Special0) {
          c.special_function=ftlpu::vxm_column_lut(first+offset,c);
          c.op=A::Special0;
        }
        if(!offset)c.lhs.index=(input-32)/2;
        else {
          c.lhs.index=base+offset-1;
          if(c.rhs.source==U::Column)c.rhs.index=c.lhs.index;
          c.issue=ftlpu::vxm_column_result(cols[c.lhs.index])+1;
        }
        c.emit=base+offset==ret;
        c.output_pair=c.emit?4+2*j:0;
      }
      auto &f=cols[fb];
      f=old[block.feedback];
      f.output_pair=2*j;
      f.lhs.index=ret;f.rhs.index=fb;
      f.issue=ftlpu::vxm_column_result(cols[ret])+ftlpu::vxm_column_distance(ret,fb);
      const I feedbackShift=I(ftlpu::vxm_column_result(f))-ftlpu::vxm_column_result(old[block.feedback]);
      const I matrixShift=I(ftlpu::vxm_column_result(cols[ret]))-
                       ftlpu::vxm_column_result(old[block.copy<0?d:block.copy]);
      for(auto [sr,op]:block.lanes) {
        auto m=llvm::cast<M>(op);
        const I port=sr-sr%4,n=integer(op,"repeat_count");
        if(port==0 || port==12){result.remove.insert(op);continue;}
        if(result.remove.count(op))continue;
        I at=integer(op,"cycle")-block.start,route=port;
        if(port==8){at+=matrixShift;route=8+4*j;}
        if(port==4){at+=feedbackShift;route=4*j;}
        if(port==lhs)route=input;
        if(at<0)return false;
        const I bank=integer(m,"bank");
        if(bank<0 || bank>=s.target.memory().banks_per_slice)return false;
        auto &owners=portUses[{I(m.getHemisphere()),I(m.getSlice()),separateBanks?bank:0}];
        for(auto prev:owners) {
          const I lo=result.timed.at(prev).time,span=integer(prev,"repeat_count");
          if(at<lo+span+refill && lo<at+n+refill)return false;
          // Even if disjoint in time, never reverse a physical dependency.
          auto other=llvm::cast<M>(prev);
          if(at<lo && m.getBank()==other.getBank() &&
             (m.getOpcode()!="read" || other.getOpcode()!="read"))return false;
        }
        owners.push_back(op);
        latest=std::max(latest,at+n+skew);
        result.timed.emplace(op,Edit{at,route+sr%4});
      }
      return true;
    };
    if(!chain(a,0) || !chain(b,1))return false;
    try {
      ftlpu::validate_vxm_columns(graph,rows,1);
      a.image.runs[0].command.columns=graph;
      result.code=ftlpu::encode_vxm_program_image(a.image);
    } catch(const std::invalid_argument &){return false;}
    result.period=std::max<I>(latest,ftlpu::vxm_column_last_result(graph,rows,1)+1+skew);
    const I saving=b.end-a.start-result.period;
    if(saving<=0)return false;
    cuts[b.end]=saving;
    bundles.emplace(id,std::move(result));
    report.push_back(J{{"first",id},{"second",id+2},{"rows",rows},
        {"reduction",exp?"sum":"maximum"},{"saved_cycles",saving}});
    return true;
  };
  for(I id=0;id+3<I(planner.nodes.size());)id+=tryPair(id)?4:1;
  if(bundles.empty())return report;
  I total=0;
  for(auto &[end,gain]:cuts)gain=total+=gain;
  auto shift=[&](I at) {
    auto it=cuts.upper_bound(at);
    return it==cuts.begin()?at:at-std::prev(it)->second;
  };
  for(auto &op:s.function.front()) {
    if(op.hasAttr("cycle"))s.set(&op,"cycle",shift(integer(&op,"cycle")));
    if(llvm::isa<T>(op))
      for(auto k:{"start","end"})s.set(&op,k,shift(integer(&op,k)));
  }
  for(auto &[id,b]:bundles) {
    s.set(b.keep,"frame_interval",b.period);
    b.keep->setAttr("ftlpu.column_program",s.b.getDenseI32ArrayAttr(
        llvm::ArrayRef<int32_t>(reinterpret_cast<const int32_t*>(b.code.data()),b.code.size())));
    for(auto [op,u]:b.timed) {
      s.set(op,"cycle",shift(b.begin)+u.time);
      s.set(op,"packed_stream",u.sr);
    }
    for(auto op:b.remove)op->erase();
  }
  for(auto arr:{&nodeRanges,&physicalPlacements,&s.transportDomains})
    for(auto &r:*arr)if(auto obj=r.getAsObject()) {
      auto id=obj->getInteger("node");
      auto it=id?bundles.upper_bound(*id):bundles.begin();
      const Bundle *job=nullptr;
      if(arr!=&s.transportDomains && it!=bundles.begin() && *id<std::prev(it)->first+4)
        job=&std::prev(it)->second;
      for(auto key:{"nominal_start","nominal_end","start","serial_start","end"})
        if(auto at=obj->getInteger(key)) {
          const bool end=llvm::StringRef(key).ends_with("end");
          (*obj)[key]=job?shift(job->begin)+(end?job->period:0):shift(*at);
        }
      if(job && obj->getInteger("advanced_by")) {
        (*obj)["advanced_by"]=0;
        (*obj)["limiting_resource"]="paired_fp32_columns";
      }
    }
  s.cursor=shift(s.cursor);
#endif
  return report;
}
