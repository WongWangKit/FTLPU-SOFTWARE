// A carried BF16 drain retains the same MXM result ports as a later
// DirectOut. Move only complete, single-source mirrored transposes.
// All offsets are still in the old successor's coordinate system.
if(!llvm::all_of(q.tiles,[&](Op t) {
     return !t->hasAttr("weight_format") &&
            (backend(t)=="store" || backend(t)=="acc_store");
   }))return;
using Transfer=fc::schedule::MemTransferOp;
const I reverse=s.target.streams().streams_per_direction;
if(reverse!=32 || q.stop>=nextBegin)return;
std::set<I> routes;
std::set<std::tuple<I,I,I>> queues;
I earliest=nextBegin,latest=q.stop;
for(auto fifo:q.fifos) {
  const auto src=fifo->getAttrOfType<mlir::ArrayAttr>("source_streams");
  const auto dst=fifo->getAttrOfType<mlir::ArrayAttr>("destination_streams");
  if(!src || !dst || src.size()!=2 || dst.size()!=2)return;
  const auto pair=llvm::cast<mlir::IntegerAttr>(src[0]).getInt();
  const I side=integer(fifo,"hemisphere");
  if(pair<0 || pair+1>=reverse || side<0 || side>1)return;
  for(I b=0;b<2;++b) {
    if(llvm::cast<mlir::IntegerAttr>(src[b]).getInt()!=pair+b ||
       llvm::cast<mlir::IntegerAttr>(dst[b]).getInt()!=reverse+pair+b)return;
    routes.insert(pair+b);routes.insert(reverse+pair+b);
  }
  // Bind by the actual timeline interval, never by projection names.
  Op line=nullptr;
  I id=-1;
  for(auto &op:s.function.front())if(auto tl=llvm::dyn_cast<fc::schedule::TimelineOp>(op)) {
    if(integer(&op,"start")<q.stop || integer(&op,"start")>at(fifo) ||
       integer(&op,"end")<=at(fifo) || integer(&op,"end")>nextBegin)continue;
    for(I j=0;j<I(planner.nodes.size());++j) {
      const auto &n=planner.nodes[j];
      if(!n.gatheredFifo || tl.getName()!=n.name)continue;
      if(line || !n.mirroredJoin || n.deviceTaskDrain)return;
      line=&op;id=j;
    }
  }
  if(!line || !lines.emplace(line,id).second)return;
  const I start=integer(line,"start"),end=integer(line,"end");
  earliest=std::min(earliest,start);
  latest=std::max<I>(latest,std::max<I>(end,at(fifo)+
       ftlpu::sxm_fifo::first_output_cycle(rows,s.target.throughput().tile_rows)+
       rows+s.target.throughput().tile_rows-1));
  captures.insert(fifo);
  std::set<std::pair<I,I>> planes;
  for(auto op:q.mem) {
    if(at(op)<start || at(op)>=end)continue;
    auto m=llvm::cast<Transfer>(op);
    const I wire=m.getPackedStream();
    if(wire%reverse<pair || wire%reverse>pair+1)continue;
    if(m.getRepeatCount()!=rows || m.getRepeatInterval()!=1 ||
       integer(op,"group_count")!=1 || integer(op,"wave_count")!=1 ||
       integer(op,"address_stride")!=1 || at(op)+rows>end ||
       op->hasAttr("delay3") || op->hasAttr("runtime_prefetch") ||
       op->hasAttr("address_binding") || dynamicPageSlices.count(m.getSlice()))return;
    const bool read=m.getOpcode()=="read",tap=m.getOpcode()=="write_tap";
    if((!read && !tap && m.getOpcode()!="write") ||
       m.getHemisphere()!=(read || tap?side:1-side) || tap!=(wire>=reverse) ||
       !planes.emplace(read?0:tap?1:2,wire%reverse-pair).second ||
       !captures.insert(op).second)return;
    if(read) {
      // Both bytes must be the exact just-produced words, on the same
      // side. A later view or an unrelated FIFO cannot authorize a cut.
      if(!llvm::any_of(moved,[&](Op ret) {
        auto r=llvm::cast<Transfer>(ret);
        return r.getOpcode()=="write" && r.getHemisphere()==side &&
               r.getBank()==m.getBank() && r.getSlice()==m.getSlice() &&
               integer(ret,"address")==integer(op,"address") &&
               integer(ret,"address_stride")==1 && r.getRepeatCount()==rows;
      }))return;
    }
    queues.emplace(m.getHemisphere(),m.getSlice(),integer(op,"bank"));
  }
  if(planes.size()!=6)return;
}
// Preserve all spacing between the FIFO trains. Charge the complete
// flight before the first reader and reserve through the final SL.
captureDelay=finish+flight-earliest;
if(captureDelay<=0 || latest+captureDelay+flight>nextBegin)return;
captureEnd=latest+captureDelay+flight;
for(auto op:q.mem)if(!captures.count(op)) {
  auto m=llvm::cast<Transfer>(op);
  if(routes.count(m.getPackedStream()) ||
     queues.count(std::make_tuple(I(m.getHemisphere()),I(m.getSlice()),integer(op,"bank"))))return;
}
