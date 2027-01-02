#ifdef FTLPU_EXPERIMENTAL_VXM_COLUMNS
struct ColumnFifoPacket {
  using Op=mlir::Operation*;
  I id,start,delta=0,advance=0;
  Op frame,sxm,line;
  std::vector<Op> commands;
  std::set<Op> tap,skip;
  bool dual=false,second=false;
  std::map<I,Op> io,out;
  std::vector<uint32_t> code;
};

// Two independent BF16 normalization results can be captured at opposite
// SXMs. Both multiplies read the same broadcast, at the same edge. Each
// keeps precisely its original FP32 -> BF16 result and the original
// terminal copies *after* the transpose. No public value is elided.
bool prepareFifoPair(ColumnFifoPacket &a,ColumnFifoPacket &b) {
  using Op=mlir::Operation*;
  using F=ftlpu::rtl::Format;
  using E=fc::target::StreamEndpoint;
  using D=fc::target::StreamDirection;
  const I word=s.target.memory().bytes_per_word;
  const I refill=physicalIcuRefill();
  if(!planner.panelPairedFifo || !a.advance || !b.advance ||
     s.target.memory().hemispheres!=2 || !planner.panelQueryPipeline ||
     !planner.policies.get("ftlpu.vxm_output_each") || b.id!=a.id+2 ||
     a.start+integer(a.frame,"frame_interval")+refill>b.start ||
     integer(a.frame,"frame_interval")!=integer(b.frame,"frame_interval") ||
     a.frame->getAttr("ftlpu.column_program")!=b.frame->getAttr("ftlpu.column_program"))
    return false;
  for(auto *p:{&a,&b}) {
    const Key key{p->id,0};
    const auto users=consumersByValue.find(key);
    const auto ports=tileReaders.find(key);
    if(publicTileSources.count(key) || retainedOutputHomes.count(key) ||
       !last.count(key) || last.at(key)!=p->id+1 ||
       users==consumersByValue.end() || users->second!=V{p->id+1} ||
       ports==tileReaders.end() || ports->second.size()!=1 ||
       ports->second.front()!=Key{p->id+1,0})return false;
    const auto &v=planner.nodes[p->id];
    if(v.inputs.size()!=2 || v.parallel>=0)return false;
    for(const auto &operand:v.inputs) {
      if(operand.dtype!="f32")return false;
      for(auto k:operand.refs.producers())if(k.first>=a.id)return false;
    }
  }
  // Use the original column samples, addressing and dispatch time. In
  // particular, a shared input must be the same broadcast, not merely
  // another row on the same queue.
  auto same=[&](Op x,Op y) {
    for(auto k:{"slice","address","bank","address_stride","repeat_count"})
      if(integer(x,k)!=integer(y,k))return false;
    return true;
  };
  for(I byte=0;byte<4;++byte) {
    auto x=a.io.at(36+byte),y=b.io.at(36+byte);
    if(!same(x,y) || integer(x,"address_stride") ||
       integer(x,"cycle")-a.start!=integer(y,"cycle")-b.start)return false;
  }
  for(auto *p:{&a,&b})for(I j=0;j<2;++j) {
    // The post-transpose layouts are mirrored. Reflect their two MEM
    // routes, retaining the measured local and cross-side transit times.
    if(!same(p->out.at(52+j),p->out.at(20+j)))return false;
  }
  auto words=a.frame->getAttrOfType<mlir::DenseI32ArrayAttr>("ftlpu.column_program").asArrayRef();
  auto image=ftlpu::decode_vxm_program_image({words.begin(),words.end()}).first;
  auto &graph=*image.runs[0].command.columns;
  auto &c=graph.columns;
  if(graph.first_column!=0 || c[1].lhs.format!=F::Bf16 ||
     c[1].issue!=ftlpu::vxm_column_result(c[0])+ftlpu::vxm_column_distance(0,1))return false;
  const I offset=I(ftlpu::vxm_column_result(c[1]))-ftlpu::vxm_column_result(c[0]);
  const auto direct=s.target.transport_latency(E::VxmResult,E::SxmInput,D::East,0);
  const auto cross=s.target.transport_latency(E::SxmResult,E::VxmInput,D::West,0);
  if(offset<0 || !direct || !cross || s.group<=0)return false;
  const I transpose=ftlpu::sxm_fifo::first_output_cycle(word,s.target.throughput().tile_rows);
  const I original=integer(b.sxm,"cycle");
  for(I j=0;j<2;++j) {
    auto tap=b.io.at(j),local=b.out.at(52+j),peer=b.out.at(20+j);
    const I capture=integer(tap,"slice"),store=integer(local,"slice");
    auto out=s.target.transport_latency(E::VxmResult,E::Mem,D::East,capture);
    auto hop=s.target.transport_latency(E::Mem,E::SxmInput,D::East,capture);
    auto back=s.target.transport_latency(E::SxmResult,E::Mem,D::West,store);
    // Require the original broadcast's two homes to be identical.
    // A West capture passes its local tap before entering the FIFO.
    if(!same(tap,b.io.at(8+j)) || !out || !hop || !back || *hop<=0 ||
       *out+*hop!=*direct ||
       integer(tap,"cycle")!=b.start+ftlpu::vxm_column_result(c[0])+*out ||
       integer(tap,"cycle")+*hop!=original-b.advance-offset ||
       integer(local,"cycle")!=original+transpose+*back ||
       integer(peer,"cycle")!=original+transpose+*cross+1+store/s.group)
      return false;
  }
  // Keep the old East bypass of the first product and the West
  // multiplier of the second. The second LHS uses E12..15 inbound.
  c[2]=c[0];c[2].lhs.index=6;c[0].emit=false;
  std::vector<uint32_t> code;
  try {
    ftlpu::validate_vxm_columns(graph,word,1);
    code=ftlpu::encode_vxm_program_image(image);
  } catch(const std::invalid_argument &){return false;}
  // Each FIFO return follows a complete transpose. A score read may
  // already have released its bank by then. Keep the two simultaneous
  // reads, capture writes, broadcast, and both mirrored returns exclusive
  // within their own phases. Never reverse a queue between the two words.
  using Port=std::tuple<I,I,I>;
  const auto key=[&](Op op,bool flip=false) {
    return Port{integer(op,"hemisphere")^I(flip),integer(op,"slice"),integer(op,"bank")};
  };
  std::set<Port> occupied,stores;
  std::map<Port,std::pair<Op,bool>> loads;
  auto load=[&](Op op,bool second) {
    auto port=key(op);
    if(!occupied.insert(port).second)return false;
    loads.emplace(port,std::make_pair(op,second));
    return true;
  };
  for(I i=0;i<4;++i) {
    if(!load(a.io.at(32+i),false) || !load(b.io.at(32+i),true) ||
       !occupied.insert(key(a.io.at(36+i))).second)return false;
  }
  auto store=[&](Op op,bool second) {
    const auto port=key(op,second);
    if(!stores.insert(port).second)return false;
    if(!occupied.count(port))return true;
    auto it=loads.find(port);
    if(!planner.panelFifoQueues || it==loads.end())return false;
    auto [read,later]=it->second;
    if(later && !second)return false;
    if(integer(read,"address_stride")!=1 || integer(op,"address_stride")!=1)
      return false;
    // The original emitter checked both single-word bursts. Apply all
    // offsets before comparing the last SL and ICU refill on this bank.
    const I start=integer(read,"cycle")-(later?b.start:a.start);
    const I arrival=integer(op,"cycle")-
        (second?b.start+b.advance+offset:a.start+a.advance);
    const I x=integer(read,"address"),y=integer(op,"address");
    // Equal-address ownership already changes from the source read to
    // this FIFO result in the original schedule. The only other reader
    // in this pair is on a different queue. Require the entire read,
    // including its last SL, to retire before changing ownership.
    return ResourceCalendar::drainedRowHandoff(
        s.target.memory().sram_depth_rows,word,x,y,start,arrival,refill,
        s.target.throughput().tile_rows);
  };
  for(I j=0;j<2;++j)
    if(!occupied.insert(key(a.io.at(8+j))).second ||
       !occupied.insert(key(b.io.at(j))).second)return false;
  for(I j=0;j<2;++j)for(I sr:{20,52})
    if(!store(a.out.at(sr+j),false) || !store(b.out.at(sr+j),true))return false;
  for(I j=0;j<2;++j) {
    a.skip.insert(a.io.at(j));
    b.skip.insert(b.io.at(8+j));
    b.tap.insert(b.io.at(j));
  }
  for(I j=0;j<4;++j)b.skip.insert(b.io.at(36+j));
  b.skip.insert(b.frame);
  a.code=std::move(code);
  a.dual=true;b.second=true;
  b.advance+=offset;
  return true;
}

// A dry run edits detached clones. The same edit is applied to the
// real instructions only after the calendar admits the entire train.
void routeFifoPacket(mlir::Operation *op,mlir::Operation *target,
                     const ColumnFifoPacket &p,bool fifo) {
  using M=fc::schedule::MemTransferOp;
  if(p.tap.count(op))target->setAttr("opcode",s.b.getStringAttr("write_tap"));
  if(op==p.frame && p.dual)
    target->setAttr("ftlpu.column_program",s.b.getDenseI32ArrayAttr(
      llvm::ArrayRef<int32_t>(reinterpret_cast<const int32_t*>(p.code.data()),p.code.size())));
  if(op==p.sxm && p.advance) {
    if(p.second) {
      s.set(target,"hemisphere",1);
      target->setAttr("source_streams",s.b.getI64ArrayAttr({0,1}));
      target->setAttr("destination_streams",s.b.getI64ArrayAttr({54,55}));
    } else target->setAttr("source_streams",s.b.getI64ArrayAttr({8,9}));
  }
  if(p.second && llvm::isa<M>(op)) {
    if(fifo) {
      s.set(target,"hemisphere",1-integer(op,"hemisphere"));
      s.set(target,"packed_stream",integer(op,"packed_stream")+2);
    } else if(integer(op,"packed_stream")>=32)
      s.set(target,"packed_stream",integer(op,"packed_stream")+12);
  }
}
#endif
