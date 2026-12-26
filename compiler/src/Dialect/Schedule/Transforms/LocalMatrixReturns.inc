// External FP32 NVX2 inputs occupy all sixteen inward East lanes in a
// four-head reduction. Move the two MXM return buses as a unit. Every
// result must terminate locally, before it can reach the passive bridge.
// Stream numbers are invocation-wide even across intervening W8 pages.
auto localMatrixReturns=[&]() {
  using WS=fc::target::NativeProjectionTiming;
  const I lanes=s.target.streams().streams_per_direction;
  const I width=s.target.throughput().mxm_result_streams;
  const I count=s.target.throughput().mxms_per_hemisphere;
  if(!WS::fits(s.target) || lanes!=32 || width!=4 || count!=2)return;
  const I base[]={lanes+lanes/2,2*lanes-width};
  // The new buses must be idle in the complete tensor schedule, including
  // delayed MEM, SXM and assembly traffic. No opcode may share a result.
  std::map<Key,Key> writes;
  std::map<I,I> old;
  std::map<Op,I> change;
  for(auto &op:s.function.front()) {
    if(llvm::isa<SxmOp>(op) && integer(&op,"hemisphere")==0) {
      for(auto name:{"source_streams","destination_streams"}) {
        auto slots=op.getAttrOfType<mlir::ArrayAttr>(name);
        if(!slots)return;
        for(auto elem:slots)for(I b:base) {
          I sr=llvm::cast<mlir::IntegerAttr>(elem).getInt();
          if(sr>=b && sr<b+width)return;
        }
      }
    }
    if(!llvm::isa<NativeW8TileOp>(op))continue;
    const I u=integer(&op,"unit_id");
    if(u<0 || u>=count)continue;
    I sr=integer(&op,"result_stream");
    if(sr<lanes || sr+width>base[0] || (old.count(u) && old.at(u)!=sr))return;
    old[u]=sr;
    change[&op]=base[u];
    auto backend=op.getAttrOfType<mlir::StringAttr>("backend");
    if(!backend)return;
    if(backend.getValue()=="acc_store" || backend.getValue()=="store")continue;
    if(backend.getValue()!="direct_out" && backend.getValue()!="acc_out")return;
    I t=integer(&op,"cycle")+integer(&op,"compute_offset")+WS::resultOffset();
    auto bf=op.getAttrOfType<mlir::BoolAttr>("bf16_output");
    if(!bf)return;
    for(I n=0;n<(bf.getValue()?2:4);++n)
      if(!writes.emplace(Key{sr+n,t},Key{base[u]+n,integer(&op,"tokens")}).second)return;
  }
  if(I(old.size())!=count || writes.empty())return;
  for(auto &op:s.function.front())if(auto m=llvm::dyn_cast<MemTransferOp>(op)) {
    if(m.getHemisphere())continue;
    const I sr=m.getPackedStream();
    for(I b:base)if(sr>=b && sr<b+width)return;
    if(m.getOpcode()!="write")continue;
    auto it=writes.find(Key{sr,integer(&op,"cycle")-WS::writeOffset(m.getSlice())});
    if(it==writes.end())continue;
    if(it->second.second!=m.getRepeatCount() || integer(&op,"address_stride")!=1 ||
       integer(&op,"repeat_interval")!=1 || integer(&op,"wave_count")!=1 ||
       integer(&op,"group_count")!=1 || op.hasAttr("delay3"))return;
    change[&op]=it->second.first;
    writes.erase(it);
  }
  if(!writes.empty())return;
  for(auto [op,next]:change) {
    auto name=llvm::isa<NativeW8TileOp>(op)?"result_stream":"packed_stream";
    rerouted.emplace_back(op,integer(op,name));
    s.set(op,name,next);
  }
};
localMatrixReturns();
