// Group independent terminal trains only after all word owners and physical
// port assignments are known. Retain the original return and rounding paths.
// The trials below don't alter the scheduled commands until a whole suffix
// passes the queue, stream, address, and lifetime checks.
void packTerminalColumnFrames() {
#if defined(FTLPU_EXPERIMENTAL_VXM_COLUMNS) && defined(FTLPU_EXPERIMENTAL_VXM_ALL_SPECIAL)
  using namespace fc::schedule;
  using C=ftlpu::VxmColumnProgram;
  using Source=ftlpu::VxmColumnSource;
  using Op=mlir::Operation*;
  using Port=std::tuple<I,I,I>;
  using Row=std::pair<Port,I>;
  const I total=planner.nodes.size(), width=s.target.memory().bytes_per_word;
  if(total<2 || s.target.streams().streams_per_direction!=32 || weightPingPong ||
     !graphScheduleEnabled)return;
  I first=total;
  while(first>0) {
    auto &node=planner.nodes[first-1];
    if(!node.function || !node.function->hasAttr("ftlpu.column_affine") ||
       node.outputs.size()!=1 || node.out.size()!=1 || node.deviceTaskDrain ||
       node.outputs[0].dtype!="bf16" || node.outputs[0].shape.size()!=2 ||
       node.outputs[0].shape[1]>width || node.outputs[0].shape[0]<=0 ||
       node.outputs[0].shape[0]>width ||
       text(node.out[0],"kind")!="fp16_pair_planar" || text(node.out[0],"hemisphere")!="both" ||
       !llvm::any_of(node.in,[](auto home){return field(home,"broadcast_row_repeat")>1;}))
      break;
    --first;
  }
  if(total-first<2)return;
  const I sl=s.target.throughput().tile_rows, refill=physicalIcuRefill();
  struct Train {
    I id=0,at=0,rows=0,span=0,ncol=0;
    Op frame=nullptr;
    C program;
    std::vector<Op> ops;
    struct Input { I key,pairs; std::vector<Op> reads; bool mirrored; };
    std::vector<Input> inputs;
    std::vector<Op> writes;
  };
  std::vector<Train> trains;
  std::set<Row> reads,writes;
  std::map<I,J*> report,regions;
  for(auto &j:nodeRanges)if(auto *o=j.getAsObject())
    if(auto id=o->getInteger("node"))report[*id]=o;
  for(auto &j:physicalPlacements)if(auto *o=j.getAsObject())
    if(auto id=o->getInteger("node"); id && *id>=first) {
      if(o->getString("role")!="kernel" || !o->getBoolean("sram_closed").value_or(false) ||
         !regions.emplace(*id,o).second)return;
    }
  for(I id=first;id<total;++id) {
    if(!report.count(id) || !regions.count(id))return;
    Train t;
    t.id=id;
    t.at=regions[id]->getInteger("start").value_or(-1);
    if(t.at<0 || (!trains.empty() && t.at<=trains.back().at))return;
    trains.push_back(std::move(t));
  }
  auto clock=[](Op op){return integer(op,"cycle");};
  I cursor=trains.front().at;
  I prefixEnd=0;
  auto endMem=[&](Op op) {
    return clock(op)+(integer(op,"repeat_count")-1)*integer(op,"repeat_interval")+
           (integer(op,"group_count")-1)*integer(op,"group_interval")+
           (integer(op,"wave_count")-1)*integer(op,"wave_interval")+1;
  };
  for(auto &item:s.function.front()) {
    Op op=&item;
    if(!op->hasAttr("cycle")) {
      if(op->hasAttr("end") && integer(op,"end")>cursor) {
        // A prefix copy may drain after the first affine command is
        // issued. Wait for its entire tail before forming a new batch.
        // Do not move a command across a synchronization or page stop.
        auto name=op->getAttrOfType<mlir::StringAttr>("name");
        if(!llvm::isa<TimelineOp>(op) || !name ||
           !name.getValue().starts_with("mem_materialize.") ||
           !op->hasAttr("start") || integer(op,"start")>=cursor)return;
        prefixEnd=std::max(prefixEnd,integer(op,"end")+refill);
      }
      continue;
    }
    if(clock(op)<cursor) {
      if(llvm::isa<MemTransferOp>(op))
        prefixEnd=std::max(prefixEnd,endMem(op)+sl-1+refill);
      else if(llvm::isa<NativeVxmFramesOp>(op))
        prefixEnd=std::max(prefixEnd,clock(op)+integer(op,"frame_interval")+refill);
      else if(!op->hasAttr("permute_map"))return;
      continue;
    }
    auto it=std::upper_bound(trains.begin(),trains.end(),clock(op),[](I t,auto &v){return t<v.at;});
    if(it==trains.begin())return;
    auto &j=*--it;
    if(llvm::isa<NativeVxmFramesOp>(op)) {
      if(j.frame || clock(op)!=j.at || integer(op,"resident_interval")!=1 ||
         integer(op,"frames")!=1 || !op->hasAttr("ftlpu.column_program"))return;
      j.frame=op;
      j.span=integer(op,"frame_interval");
      j.rows=integer(op,"resident_count");
    } else if(!llvm::isa<MemTransferOp>(op))return;
    j.ops.push_back(op);
  }
  // Use the program decoder shared with the machine. The order within
  // each contiguous chain is preserved, including every conversion.
  auto decode=[](Op op) {
    auto raw=op->getAttrOfType<mlir::DenseI32ArrayAttr>("ftlpu.column_program").asArrayRef();
    return ftlpu::decode_vxm_program_image(std::vector<uint32_t>(raw.begin(),raw.end())).first;
  };
  auto port=[](Op op,I side)->Port { return {side,integer(op,"slice"),integer(op,"bank")}; };
  for(auto &j:trains) {
    const auto &node=planner.nodes[j.id];
    if(!j.frame || j.rows!=node.outputs[0].shape[0])return;
    auto image=decode(j.frame);
    if(image.runs.size()!=1 || !image.runs.front().command.columns)return;
    j.program=*image.runs.front().command.columns;
    if(j.program.first_column)return;
    std::map<I,I> streams;
    std::set<I> outputs;
    for(I c=0;c<16;++c) {
      const auto &col=j.program.columns[c];
      if(!col.active)continue;
      if(c!=j.ncol++ || ftlpu::vxm_column_reduce(col,c))return;
      for(const auto &in:{col.lhs,col.rhs})if(in.source==Source::Stream)
        streams[in.index]=ftlpu::vxm_column_pairs(in.format);
      if(col.emit && (col.output!=ftlpu::rtl::Format::Bf16 || !outputs.insert(col.output_pair).second))return;
    }
    if(outputs!=std::set<I>{0,4})return;
    std::map<I,std::vector<Op>> sampled;
    std::set<I> result;
    for(auto op:j.ops)if(op!=j.frame) {
      auto m=llvm::cast<MemTransferOp>(op);
      const I side=m.getHemisphere(),sr=m.getPackedStream();
      if(m->hasAttr("delay3") || m->hasAttr("address_binding") || integer(op,"wave_count")<1 ||
         (integer(op,"wave_count")>1 && integer(op,"wave_interval")!=integer(op,"repeat_count")*integer(op,"group_count")) ||
         integer(op,"repeat_interval")!=1 || integer(op,"repeat_count")*integer(op,"group_count")*integer(op,"wave_count")>j.rows ||
         (integer(op,"group_count")>1 && integer(op,"group_interval")!=integer(op,"repeat_count")))return;
      if(m.getOpcode()=="read") {
        if((sr-32)/16!=side || sr<32 || sr>=64)return;
        sampled[sr].push_back(op);
      } else if(m.getOpcode()=="write") {
        if(sr/2!=(side?0:4) || !result.insert(sr).second || endMem(op)-clock(op)!=j.rows)return;
        j.writes.push_back(op);
      } else return;
    }
    if(result.size()!=4)return;
    // No in-place updates and no cross-row alias, even if a read is
    // routed to the other verified copy during packing.
    for(auto op:j.writes)for(I r=0;r<j.rows;++r) {
      if(integer(op,"address_stride")!=1 || integer(op,"group_count")!=1 || integer(op,"wave_count")!=1 ||
         !writes.emplace(port(op,integer(op,"hemisphere")),integer(op,"address")+r).second)return;
    }
    for(auto [key,pairs]:streams) {
      Train::Input input{key,pairs,{},false};
      V ids;
      for(I byte=0;byte<2*pairs;++byte) {
        const I sr=32+2*key+byte;
        if(!sampled.count(sr))return;
        auto &parts=sampled.at(sr);
        auto op=parts.front();
        I next=clock(op);
        for(auto m:parts) {
          if(port(m,key/8)!=port(op,key/8) || clock(m)!=next || endMem(m)<=next ||
             (parts.size()>1 && endMem(m)-clock(m)<refill))return;
          next=endMem(m);
          input.reads.push_back(m);
        }
        if(next-clock(op)!=j.rows)return;
        ids.push_back(integer(op,"slice"));
        sampled.erase(sr);
      }
      auto root=input.reads.front();
      for(auto home:node.in) {
        if(!home || text(home,"hemisphere")!="both" ||
           text(home,"kind")!=(pairs==1?"fp16_pair_planar":"fp32_quad_planar") ||
           slices(home)!=ids || field(home,"bank")!=integer(root,"bank") ||
           field(home,"base_row")!=integer(root,"address"))continue;
        if(llvm::all_of(input.reads,[&](Op op){
              const I offset=integer(op,"address")-field(home,"base_row");
              return offset>=0 && integer(op,"bank")==field(home,"bank") &&
               offset+(integer(op,"repeat_count")-1)*integer(op,"address_stride")+
               (integer(op,"wave_count")-1)*integer(op,"wave_address_stride")+
               (integer(op,"group_count")-1)*integer(op,"group_address_stride")<field(home,"instruction_count");
           }))input.mirrored=true;
      }
      for(auto op:input.reads) {
        if(integer(op,"wave_address_stride")<0 || integer(op,"address_stride")<0 || integer(op,"group_address_stride")<0)return;
        for(I w=0;w<integer(op,"wave_count");++w)
        for(I g=0;g<integer(op,"group_count");++g)
          for(I r=0;r<integer(op,"repeat_count");++r) {
            I row=integer(op,"address")+w*integer(op,"wave_address_stride")+g*integer(op,"group_address_stride")+r*integer(op,"address_stride");
            reads.emplace(port(op,key/8),row);
            if(input.mirrored)reads.emplace(port(op,1-key/8),row);
          }
      }
      j.inputs.push_back(std::move(input));
    }
    if(!sampled.empty())return;
  }
  for(const auto &row:reads)if(writes.count(row))return;
  struct Bundle {
    std::vector<Train*> members;
    C program;
    std::map<Op,I> wires;
    std::set<Op> duplicateReads;
    I span=0,lead=0;
    mlir::DenseI32ArrayAttr image;
  };
  auto pack=[&](std::vector<Train*> group)->std::optional<Bundle> {
    if(group.size()>4)return std::nullopt;
    Bundle b;
    b.members=group;
    I offset=0;
    std::set<Port> reserved;
    std::vector<const Train::Input*> inputs;
    std::map<const Train::Input*,const Train::Input*> shared;
    // Multiple chains may sample the same stream on the same edge. Only
    // issue one read if every byte of the entire mirrored train agrees.
    // Both the incoming command and the remapped program pass NVX2's
    // simultaneous sample, width and column timing validation.
    auto sameRead=[&](const Train::Input &a,const Train::Input &b,I delta) {
      if(!a.mirrored || !b.mirrored || a.pairs!=2 || b.pairs!=2 ||
         a.key!=b.key || a.reads.empty() || a.reads.size()!=b.reads.size())return false;
      for(size_t i=0;i<a.reads.size();++i) {
        auto x=a.reads[i],y=b.reads[i];
        if(clock(x)+delta!=clock(y) || x->getName()!=y->getName() ||
           x->getAttrs().size()!=y->getAttrs().size())return false;
        for(auto a:x->getAttrs())if(a.getName().getValue()!="cycle" &&
           y->getAttr(a.getName())!=a.getValue())return false;
      }
      return true;
    };
    for(I k=0;k<I(group.size());++k) {
      auto job=group[k];
      offset+=job->ncol;
      if(job->rows!=group.front()->rows || offset>16)return std::nullopt;
      b.span=std::max(b.span,job->span);
      for(auto op:job->writes) {
        if(!reserved.insert(port(op,integer(op,"hemisphere"))).second)return std::nullopt;
        b.wires[op]=integer(op,"packed_stream")+2*k;
      }
      auto &node=planner.nodes[job->id];
      const bool narrowGain=node.function->hasAttr("ftlpu.channel_affine") &&
          node.inputs.size()==5 && node.inputs[1].dtype=="bf16";
      for(auto &in:job->inputs) {
        if(k && narrowGain) {
          auto &other=group.front()->inputs;
          auto src=llvm::find_if(other,[&](auto &x) {
            return sameRead(x,in,job->at-group.front()->at);
          });
          if(src!=other.end()) {
            shared[&in]=&*src;
            b.duplicateReads.insert(in.reads.begin(),in.reads.end());
            continue;
          }
        }
        inputs.push_back(&in);
      }
    }
    // Assign an entire operand to one hemisphere. Allocate FP32 pairs
    // first, then fill the remaining BF16 ports without splitting a word.
    std::stable_sort(inputs.begin(),inputs.end(),[](auto a,auto b){
      return a->pairs!=b->pairs?a->pairs>b->pairs:a->mirrored<b->mirrored;
    });
    I taken[2]{};
    std::map<const Train::Input*,I> name;
    auto route=[&](auto &&self,size_t i)->bool {
      if(i==inputs.size())return true;
      auto p=inputs[i];
      for(I flip=0;flip<=I(p->mirrored);++flip) {
        I side=(p->key/8)^flip;
        if(taken[side]+p->pairs>8 ||
           llvm::any_of(p->reads,[&](Op m){return reserved.count(port(m,side));}))continue;
        for(auto m:p->reads)reserved.insert(port(m,side));
        name[p]=side*8+taken[side];taken[side]+=p->pairs;
        if(self(self,i+1))return true;
        taken[side]-=p->pairs;
        for(auto m:p->reads)reserved.erase(port(m,side));
      }
      return false;
    };
    if(!route(route,0))return std::nullopt;
    offset=0;
    for(I k=0;k<I(group.size());++k) {
      std::map<I,I> ids;
      for(auto &in:group[k]->inputs) {
        if(auto alias=shared.find(&in);alias!=shared.end()) {
          ids[in.key]=name.at(alias->second);
          continue;
        }
        const I pair=name.at(&in);
        ids[in.key]=pair;
        for(auto m:in.reads)b.wires[m]=integer(m,"packed_stream")+2*(pair-in.key);
      }
      for(I i=0;i<group[k]->ncol;++i) {
        auto c=group[k]->program.columns[i];
        if(c.emit)c.output_pair+=k;
        for(auto a:{&c.lhs,&c.rhs}) {
          if(a->source==Source::Stream)a->index=ids.at(a->index);
          if(a->source==Source::Column)a->index+=offset;
        }
        b.program.columns[offset+i]=c;
      }
      offset+=group[k]->ncol;
    }
    try {
      auto image=decode(group.front()->frame);
      image.runs.front().command.columns=b.program;
      ftlpu::validate_vxm_columns(b.program,group.front()->rows,1);
      auto raw=ftlpu::encode_vxm_program_image(image);
      b.image=s.b.getDenseI32ArrayAttr(llvm::ArrayRef<int32_t>(
          reinterpret_cast<const int32_t*>(raw.data()),raw.size()));
    } catch(const std::invalid_argument &) {return std::nullopt;}
    return b;
  };
  // Spread the most frequently used output ports first. Filling a run
  // of equally sized columns greedily can strand the entire last port.
  std::map<Port,std::vector<Train*>> queues;
  for(auto &j:trains)queues[port(j.writes.front(),0)].push_back(&j);
  std::vector<Train*> order;
  while(!queues.empty()) {
    auto pick=queues.end();
    for(auto it=queues.begin();it!=queues.end();++it) {
      if(!order.empty() && queues.size()>1 && it->first==port(order.back()->writes.front(),0))continue;
      if(pick==queues.end() || pick->second.size()<it->second.size())pick=it;
    }
    order.push_back(pick->second.front());
    pick->second.erase(pick->second.begin());
    if(pick->second.empty())queues.erase(pick);
  }
  std::vector<Bundle> batches;
  for(auto *train:order) {
    auto &j=*train;
    bool placed=false;
    for(auto &b:batches) {
      auto jobs=b.members;
      jobs.push_back(&j);
      if(auto fused=pack(std::move(jobs))) {
        b=std::move(*fused);placed=true;break;
      }
    }
    if(!placed) {
      auto single=pack({&j});
      if(!single)return;
      batches.push_back(std::move(*single));
    }
  }
  // A repeated broadcast can strand two underfilled frames on the
  // same input queue. Try one complete earlier group as an exchange.
  // At most eight trains are repacked, with all original port checks.
  if(batches.size()>=3) {
    const auto last=batches.size()-1;
    if(batches[last].members.size()+batches[last-1].members.size()<=4) {
      for(size_t pos=last-1;pos>0 && pos+8>=last;--pos) {
        std::vector<Train*> part=batches[pos-1].members;
        for(auto j:{last-1,last})
          part.insert(part.end(),batches[j].members.begin(),batches[j].members.end());
        const unsigned end=1u<<part.size();
        bool saved=false;
        for(unsigned mask=1;mask+1<end;mask+=2) {
          std::vector<Train*> a,b;
          for(unsigned i=0;i<part.size();++i)
            (mask&(1u<<i)?a:b).push_back(part[i]);
          if(a.size()>4 || b.size()>4)continue;
          auto x=pack(std::move(a));
          if(!x)continue;
          auto y=pack(std::move(b));
          if(!y)continue;
          batches[pos-1]=std::move(*x);
          batches[last-1]=std::move(*y);
          batches.pop_back();
          saved=true;
          break;
        }
        if(saved)break;
      }
    }
  }
  if(batches.size()>=trains.size())return;
  // The ordinary standalone emitter reserves a macro refill ahead
  // of its first MEM read. Here the entire prior train has drained
  // and the next issue already includes a refill. Use this gap once.
  // Shift the whole data path together including both return streams.
  for(size_t i=1;i<batches.size();++i) {
    auto &b=batches[i];
    I lead=refill;
    for(auto j:b.members)
      for(auto op:j->ops)if(op!=j->frame && !b.duplicateReads.count(op))
        lead=std::min(lead,clock(op)-j->at);
    for(auto &c:b.program.columns)if(c.active)
      lead=std::min(lead,I(c.issue)-3);
    if(lead<=0 || lead>=b.span)continue;
    auto shifted=b.program;
    for(auto &col:shifted.columns)if(col.active)col.issue-=lead;
    try {
      auto image=decode(b.members.front()->frame);
      image.runs.front().command.columns=shifted;
      ftlpu::validate_vxm_columns(shifted,b.members.front()->rows,1);
      if(I(ftlpu::vxm_column_last_result(shifted,b.members.front()->rows,1))+sl+1>b.span-lead)
        continue;
      auto raw=ftlpu::encode_vxm_program_image(image);
      b.image=s.b.getDenseI32ArrayAttr(llvm::ArrayRef<int32_t>(
          reinterpret_cast<const int32_t*>(raw.data()),raw.size()));
      b.lead=lead;
      b.span-=lead;
    } catch(const std::invalid_argument &) {continue;}
  }
  cursor=std::max(cursor,prefixEnd);
  // Respect the complete prior frame on every SL and the native ICU
  // refill interval. Same-side routes have identical propagation lengths.
  std::vector<I> starts;
  std::map<Port,I> ready;
  I pending=0;
  for(auto &b:batches) {
    if(b.lead)cursor=std::max(cursor,pending+sl-1);
    for(auto j:b.members)for(auto op:j->ops)if(op!=j->frame && !b.duplicateReads.count(op)) {
      auto sr=b.wires.at(op);
      auto queue=port(op,sr>=32?(sr-32)/16:integer(op,"hemisphere"));
      cursor=std::max(cursor,ready[queue]-(clock(op)-j->at-b.lead));
    }
    starts.push_back(cursor);
    for(auto j:b.members)for(auto op:j->ops)if(op!=j->frame && !b.duplicateReads.count(op)) {
      auto sr=b.wires.at(op);
      auto queue=port(op,sr>=32?(sr-32)/16:integer(op,"hemisphere"));
      I end=cursor+endMem(op)-j->at-b.lead;
      ready[queue]=std::max<I>(ready[queue],end+refill);
      pending=std::max(pending,end);
    }
    cursor+=b.span+refill;
  }
  if(cursor>=s.cursor || pending>=s.cursor)return;
  // The suffix consists only of the verified timed operations, plus
  // non-timed SSA declarations. Keep the commands in issue order.
  Op anchor=nullptr;
  for(auto &item:s.function.front())if(item.hasAttr("cycle"))anchor=&item;
  if(!anchor)return;
  for(size_t i=0;i<batches.size();++i) {
    auto &b=batches[i];
    const I at=starts[i];
    auto frame=b.members.front()->frame;
    frame->setAttr("ftlpu.column_program",b.image);
    s.set(frame,"frame_interval",b.span);
    for(auto j:b.members) {
      for(auto op:j->ops) {
        if((op==j->frame && op!=frame) || b.duplicateReads.count(op))continue;
        s.set(op,"cycle",clock(op)-j->at+at-(op==frame?0:b.lead));
        if(op!=frame) {
          auto sr=b.wires.at(op);
          s.set(op,"packed_stream",sr);
          if(sr>=32)s.set(op,"hemisphere",(sr-32)/16);
        }
      }
      auto &r=*regions.at(j->id);
      r["start"]=at;r["end"]=at+b.span;
      if(b.lead)r["column_issue_advance"]=b.lead;
      r["advanced_by"]=*r.getInteger("serial_start")-at;
      r["frame_owner"]=b.members.front()->id;
      r["parallel_columns"]=I(b.members.size());
      auto &out=*report.at(j->id);
      out["nominal_start"]=at;out["nominal_end"]=at+b.span;
    }
  }
  for(auto &b:batches)for(auto j:b.members)for(auto op:j->ops)
    if((op!=j->frame || j==b.members.front()) && !b.duplicateReads.count(op)) {
      if(op!=anchor)op->moveAfter(anchor);
      anchor=op;
    }
  for(auto &b:batches) {
    for(auto j:b.members)if(j!=b.members.front())j->frame->erase();
    for(auto op:b.duplicateReads)op->erase();
  }
  s.cursor=std::max(pending+sl,cursor-refill);
  fencePhysicalRegions(s.cursor);
#endif
}
