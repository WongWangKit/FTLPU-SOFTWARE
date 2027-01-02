// Snapshot the linked MEM program before any frames are erased. A
// mirror may disappear only if every one of its bytes dies without a
// read. A later write kills the previous definition of that byte only.
// A dead write followed by another dead write is safe by induction.
struct Use {
  I at,n,base,stride;
  bool simple,read;
};
using Port=std::tuple<I,I,I>;
std::map<Port,std::vector<Use>> uses;
for(auto [at,op]:issued)if(auto m=llvm::dyn_cast<Mem>(op)) {
  const bool read=m.getOpcode()=="read";
  const bool simple=integer(op,"wave_count")==1 && integer(op,"group_count")==1 &&
      !op->hasAttr("address_binding") && !op->hasAttr("runtime_prefetch") &&
      (read || m.getOpcode()=="write" || m.getOpcode()=="write_tap");
  uses[{I(m.getHemisphere()),I(m.getSlice()),integer(op,"bank")}].push_back(
      {at,integer(op,"repeat_count"),integer(op,"address"),integer(op,"address_stride"),simple,read});
}
auto eastOnly=[&](I id,I cut,I stop,const std::map<I,Mem> &matrix,
                  const std::map<I,Mem> &writes,I matrixRows=0) {
  // Require the matrix's reduction plus one native reader, and a
  // single independent consumer of the feedback. Never modify a public
  // or cross-task result. Use the original times until the final shift.
  // The panel form removes only the matrix replica. Cross-page
  // reductions keep *both* scalar results and their precise write times.
  const bool matrixOnly=matrixRows>0;
  if(matrixOnly ? !panel : (!weightPingPong || !planner.splitMxmResults))return false;
  for(I producer:{id-1,id}) {
    const bool scalar=producer==id;
    if(scalar && matrixOnly)break;
    auto users=consumersByValue.find({producer,0});
    if(users==consumersByValue.end() || users->second.size()!=(scalar?1u:2u) ||
       (!scalar && users->second.front()!=id) || retainedOutputHomes.count({producer,0}) ||
       !last.count({producer,0}))return false;
    I reader=users->second.back();
    if(reader<=id || reader>=I(planner.nodes.size()) || last.at({producer,0})!=reader ||
       !stage.count(reader) || stage.at(reader)<stop || !frames.count(stage.at(reader)))return false;
    if(matrixOnly) {
      const Key key{producer,0};
      const auto &consumer=planner.nodes[reader];
      auto ports=tileReaders.find(key);
      if(publicTileSources.count(key) || ports==tileReaders.end() || ports->second.size()!=2 ||
         ports->second.front()!=Key{id,0} || ports->second.back()!=Key{reader,0} ||
         !consumer.function || !consumer.function->hasAttr("ftlpu.column_rows") ||
         consumer.inputs.empty() || consumer.inputs.front().refs.empty())return false;
      auto ref=consumer.inputs.front().refs.front();
      if(ref.node!=producer || ref.output || ref.index ||
         !consumer.inputs.front().refs.isWholeProducer(ref,matrixRows*word))return false;
    } else if(!planner.nodes[reader].residentComputeRegion)return false;
    for(I k=producer;k<=reader;++k) {
      const auto &n=planner.nodes[k];
      if(n.deviceTaskDrain || (n.function && n.function->hasAttr("ftlpu.imem_drain_after")))return false;
    }
    const I begin=stage.at(reader);
    const I end=begin+integer(frames.at(begin),"frame_interval");
    const auto &stores=scalar?writes:matrix;
    for(auto [lane,m]:stores) {
      const bool east=lane<4;
      const I base=integer(m,"address"),n=scalar?1:(matrixOnly?matrixRows:word);
      const I at=integer(m,"cycle");
      if(m->hasAttr("address_binding") || m->hasAttr("runtime_prefetch") ||
         !stores.count(lane^4))return false;
      auto other=stores.at(lane^4);
      if(m.getSlice()!=other.getSlice() || m.getBank()!=other.getBank() ||
         base!=integer(other,"address"))return false;
      const auto &queue=uses.at({I(m.getHemisphere()),I(m.getSlice()),integer(m,"bank")});
      auto next=std::upper_bound(queue.begin(),queue.end(),at,[](I t,const Use &u){return t<u.at;});
      V alive(n,1);
      I pending=n,seen=0;
      for(;pending && next!=queue.end();++next) {
        const auto &u=*next;
        if(!u.simple || u.n<=0 || u.at<at+n)return false;
        const I high=u.base+u.stride*(u.n-1);
        if(std::min(high,u.base)>=base+n || std::max(high,u.base)<base)continue;
        // The matrix read by the reduction itself disappears in this
        // exact transformation. The remaining consumer must read the
        // entire original word or the broadcast feedback scalar.
        if(u.read && east && !scalar && u.at>=cut && u.at<stop)continue;
        bool hit=false;
        for(I i=0,r=u.base-base;i<u.n;++i,r+=u.stride) {
          if(r<0 || r>=n || !alive[r])continue;
          hit=true;
          if(!u.read){alive[r]=0;--pending;}
        }
        if(!hit || !u.read)continue;
        if(!east || u.at<begin || u.at>=end || u.base!=base || pending!=n ||
           (!scalar && (u.n!=n || u.stride!=1)) ||
           (scalar && u.n>1 && u.stride!=0))return false;
        ++seen;
      }
      if(seen!=I(east))return false;
    }
  }
  return true;
};
