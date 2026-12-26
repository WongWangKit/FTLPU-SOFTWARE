// NMX2 fixes result ports for the entire program. A West direct result
// on the usual second MXM bus would cross the bridge on the return
// ports of the vector unit. Find a free aligned bus on both sides of
// the bridge. Change every WS and DirectOut producer and sink together.
std::vector<std::pair<Op,I>> rerouted;
auto undoRoute=llvm::make_scope_exit([&]{
  for(auto [op,sr]:rerouted)
    s.set(op,llvm::isa<NativeW8TileOp>(op)?"result_stream":"packed_stream",sr);
});
auto routeDirect=[&]() {
  using WS=fc::target::NativeProjectionTiming;
  const I reverse=s.target.streams().streams_per_direction;
  const I width=s.target.throughput().mxm_result_streams;
  const I unit=wideWaveCapacity()-1;
  if(reverse!=32 || width!=4 || !WS::fits(s.target))return;
  std::set<I> occupied;
  std::vector<Op> moves;
  std::map<std::pair<I,I>,I> returns;
  I base=-1;
  for(auto &op:s.function.front()) {
    if(auto m=llvm::dyn_cast<MemTransferOp>(op)) {
      I id=m.getPackedStream();
      if((id>=reverse)==bool(m.getHemisphere()))occupied.insert(id%reverse);
    }
    if(!llvm::isa<NativeW8TileOp>(op))continue;
    I u=integer(&op,"unit_id"),sr=integer(&op,"result_stream");
    if(u<s.target.throughput().mxms_per_hemisphere)continue;
    if(u!=unit) {
      for(I r=0;r<width;++r)occupied.insert(sr%reverse+r);
      continue;
    }
    if(base<0)base=sr;
    if(sr!=base || sr<reverse || sr+width>2*reverse)return;
    moves.push_back(&op);
    auto mode=op.getAttrOfType<mlir::StringAttr>("backend").getValue();
    if(mode!="acc_out")continue;
    const I result=integer(&op,"cycle")+integer(&op,"compute_offset")+WS::resultOffset();
    const I bytes=op.getAttrOfType<mlir::BoolAttr>("bf16_output").getValue()?2:4;
    for(I r=0;r<bytes;++r)
      if(!returns.emplace(std::pair{result,sr+r},integer(&op,"tokens")).second)return;
  }
  if(base<0 || returns.empty())return;
  for(auto &op:s.function.front())if(auto m=llvm::dyn_cast<MemTransferOp>(op)) {
    const I sr=m.getPackedStream();
    if(m.getHemisphere()!=1 || sr<base || sr>=base+width || m.getOpcode()!="write")continue;
    auto it=returns.find({integer(&op,"cycle")-WS::writeOffset(m.getSlice()),sr});
    if(it==returns.end() || it->second!=m.getRepeatCount() || m.getRepeatInterval()!=1 ||
       integer(&op,"wave_count")!=1 || integer(&op,"group_count")!=1)return;
    moves.push_back(&op);
    returns.erase(it);
  }
  if(!returns.empty())return;
  bool direct=false;
  for(auto &j:jobs)if(j.unit==unit) {
    std::set<I> seen;
    I widthOut=planner.nodes[j.id].outputs.front().dtype=="bf16"?2:4;
    for(auto op:j.ops)if(auto m=llvm::dyn_cast<MemTransferOp>(op)) {
      if(m.getOpcode()=="read")continue;
      I off=m.getPackedStream()+reverse-base;
      if(m.getOpcode()!="write" || m.getHemisphere()!=0 || off<0 || off>=widthOut ||
         !seen.insert(off).second)return;
      moves.push_back(op);
    }
    if(I(seen.size())!=widthOut)return;
    direct=true;
  }
  if(!direct)return;
  // Stay below direct weight inputs and the parameter and SXM pairs.
  const I limit=width;
  for(I r=0;r+width<=limit;r+=width) {
    bool available=true;
    for(I id=r;id<r+width;++id)if(occupied.count(id))available=false;
    if(!available)continue;
    for(auto op:moves) {
      auto name=llvm::isa<NativeW8TileOp>(op)?"result_stream":"packed_stream";
      I old=integer(op,name);
      rerouted.emplace_back(op,old);
      s.set(op,name,old+r+reverse-base);
    }
    break;
  }
};
routeDirect();
