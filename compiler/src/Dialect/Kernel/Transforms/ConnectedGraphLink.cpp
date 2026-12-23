#include "ConnectedGraphPlanner.hpp"
#include "PhysicalResourceCalendar.hpp"
#include "BoundMemoryPlan.hpp"

namespace ftlpu::connected {
struct Domain {
  std::array<I, 3> count, src, dst;
};
bool affine(const V &src, const V &dst, Domain &d) {
  I n = src.size();
  if (!n || dst.size() != src.size())
    throw std::runtime_error("empty or inconsistent copy view");
  V divisors;
  for (I i = 1; i <= n; ++i)
    if (n % i == 0)
      divisors.push_back(i);
  for (auto inner = divisors.rbegin(); inner != divisors.rend(); ++inner)
    for (I wave : divisors) {
      if (n % (*inner * wave))
        continue;
      I group = n / (*inner * wave);
      d.count = {*inner, wave, group};
      bool valid = true;
      for (I side = 0; side < 2 && valid; ++side) {
        auto &v = side ? dst : src;
        auto &s = side ? d.dst : d.src;
        s = {*inner > 1 ? v[1] - v[0] : 0, wave > 1 ? v[*inner] - v[0] : 0,
             group > 1 ? v[*inner * wave] - v[0] : 0};
        for (I i = 0; i < n; ++i)
          if (v[i] != v[0] + (i % *inner) * s[0] + (i / *inner % wave) * s[1] +
                          (i / (*inner * wave)) * s[2]) {
            valid = false;
            break;
          }
      }
      if (valid)
        return true;
    }
  return false;
}
#include "ProjectionSolveOverlap.inc"
#include "ProjectionConvOverlap.inc"
#include "ProjectionVectorOverlap.inc"

  #include "GraphInstructionEmitter.inc"
static void applyGraphOrder(Planner &planner,std::vector<Tensor> &finals,const V &order) {
  const I count=planner.nodes.size();
  V remap(count);for(I i=0;i<count;++i)remap[order[i]]=i;
  const auto tensor=[&](Tensor &t){t.refs.remapNodes([&](I n){return n<0?n:remap[n];});};
  std::vector<Node> reordered;reordered.reserve(count);
  for(I old:order) {
    auto &n=planner.nodes[old];
    for(auto &t:n.inputs)tensor(t);for(auto &t:n.outputs)tensor(t);
    if(n.materializedView)tensor(*n.materializedView);
    for(I *id:{&n.parallel,&n.pointwiseGroup,&n.projectionPageFamily,&n.projectionConvGroup,&n.projectionSolvePeer})
      if(*id>=0)*id=remap.at(*id);
    reordered.push_back(std::move(n));
  }
  planner.nodes=std::move(reordered);for(auto &t:finals)tensor(t);
}
#include "SymbolicTileOrder.inc"
#include "ColumnPipeline.inc"
#include "RotaryColumnPipeline.inc"


bool packedActivationConsumer(fc::kernel::MatmulOp projection) {
  return feedsPackedActivation(projection);
}
class Linker {
public:
  mlir::OwningOpRef<mlir::ModuleOp> exportedPlan;
  Planner &planner;
  Scheduler s;
  std::vector<Tensor> finals;
  // Only selected results cross the invocation's external boundary. Other
  // returned roots remain live in native SRAM without a validation gather.
  std::set<I> externalOutputs;
  fs::path directory;
  std::map<I,I> captureBirth;
  std::vector<std::pair<I,mlir::DictionaryAttr>> retiredCaptureHomes;
  std::map<Key, mlir::DictionaryAttr> cache, live;
  std::set<Key> directPeerPorts;
  std::map<Key, I> last;
  std::map<Key,V> consumersByValue;
  std::set<I> pairedSumRounds;
  // Only terminal unary converters may retain their separate output bands.
  // A supplied physical Tensor selects this via the producer body itself.
  bool tryTerminalBands=false;
  std::set<I> savedTerminalBands,terminalBands;
  // A peer drain owns two disjoint directions in sequence. An unrelated
  // full-word input may use another bridge pair over their combined span.
  struct PeerDrain {
    I owner,begin,end,passiveReady;
    mlir::DictionaryAttr home;
    size_t transfers;
    mlir::Operation *last;
  };
  std::optional<PeerDrain> adjacentPeer;
  bool maySharePeer = false;
  I sharedStart = -1;
  bool independentPeerTap(mlir::DictionaryAttr from,mlir::DictionaryAttr far,I rows) {
    if(!maySharePeer || !adjacentPeer || !graphRegion ||
       graphRegion->barrier!="dynamic_prefetch" ||
       transportNode!=adjacentPeer->owner+1 || s.cursor!=adjacentPeer->end ||
       s.transferRegions.size()!=adjacentPeer->transfers ||
       s.target.streams().streams_per_direction!=32 ||
       rows!=s.target.memory().bytes_per_word ||
       s.independentTapStreams || s.deferTransportDrains || s.pendingTransportDrain ||
       !s.concurrentTransportStreams.empty()) return false;
    const auto peer=slices(adjacentPeer->home), src=slices(from), dst=slices(far);
    if(src.size()!=2 || dst.size()!=2 || peer.size()!=2) return false;
    for(I id:peer)
      if(llvm::is_contained(src,id) || llvm::is_contained(dst,id))return false;
    for(I id:src)if(llvm::is_contained(dst,id))return false;
    // No intervening issue, rendezvous or reload. Bindings alone have no
    // execution time. Both operations belong to the same compute epoch.
    for(auto *op=adjacentPeer->last->getNextNode();op;op=op->getNextNode())
      if(op->hasAttr("cycle") || llvm::isa<fc::schedule::TimelineOp>(op))return false;
    return true;
  }
  struct ExclusiveReadQueue { Key owner; I begin, end; mlir::DictionaryAttr p; };
  std::vector<ExclusiveReadQueue> exclusiveReadQueues;
  std::map<std::pair<std::string, I>, std::vector<Key>> native;
  struct TimedWorkspace { I node, begin, end; };
  std::map<std::pair<std::string,I>,std::vector<TimedWorkspace>> nativeTimed, nativeBank0;
  std::map<std::pair<std::string, I>, I> staticEnd;
  struct Static {
    mlir::DictionaryAttr p;
    I index;
    mlir::Value binding;
  };
  std::map<std::string, Static> statics;
  std::vector<Tensor> inputs;
  llvm::json::Array nodeRanges;
  #include "PhysicalRegionSchedule.inc"
  #include "GraphRegionPlacement.inc"
  #include "GraphPrivateStreamAllocation.inc"
  bool tryIndependentOutputRows=false;
  DelayedRowMode rowMode=DelayedRowMode::None;
  bool reservedDelayedRows=false;
  bool placedIndependentOutputRows=false;
  #include "GraphOverlapOutputPlacement.inc"
  llvm::json::Array projectionSolveReport;
  llvm::json::Array projectionConvReport;
  llvm::json::Array projectionVectorReport;
  llvm::json::Array headIngressReport;
  std::map<I,mlir::DictionaryAttr> recurrentStates;
  std::map<I,mlir::Value> initialStateBindings;
  std::map<Key,mlir::DictionaryAttr> partitionOutputHomes;
  std::map<Key,mlir::DictionaryAttr> retainedOutputHomes;
  std::map<Key,mlir::DictionaryAttr> pointwiseHomes;
  std::map<Key,mlir::DictionaryAttr> externalVectorHomes;
  std::map<Key,Static> overlapExternalBindings;
  std::map<I,std::pair<I,I>> weightIngressWindows;
  // A packed producer row can serve multiple tiled consumers. Retain one
  // scalar-vector table per row, rather than expanding each consumer's view.
  std::map<Key,mlir::DictionaryAttr> plannedScalarTables;
  using BroadcastKey = std::tuple<I,I,I>;
  std::map<BroadcastKey,mlir::DictionaryAttr> wideBroadcastHomes;
  std::map<Key,BroadcastKey> wideBroadcastOperands;
  std::set<BroadcastKey> emittedWideBroadcasts;
  bool weightPingPong = false;
  fc::target::GraphWeightPaging weightPolicy;
  std::set<I> weightSlotSlices;
  I transportNode = -1;
  llvm::json::Array transportBufferPlan;
  llvm::json::Array memoryResourceAllocations;
  BoundMemoryPlan memoryPlan;
  // The optional reservation changes both the lifetime of the second
  // half and the sequence of allocation decisions in a physical Tensor.
  // Older Tensors have no such reservation. Logical Plans are unaffected.
  mlir::DenseI64ArrayAttr suppliedHalfReaders;
  V boundHalfReaders;
  bool tightFitMemory = false;
  std::map<I, fc::analysis::MemoryAccessInterval> accessStageCache;
  fc::analysis::MemoryAccessInterval accessStage(I index) {
    if(auto found=accessStageCache.find(index);found!=accessStageCache.end())return found->second;
    I begin=index,end=index+1;
    // Enclose the whole concurrent group. No queue may be borrowed between
    // beats of a coarse instruction, including paired/overlapped producers.
    bool changed=true;
    while(changed) {
      changed=false;
      for(I member=begin;member<end && member<I(planner.nodes.size());++member) {
        const auto& node=planner.nodes[member];
        for(I peer=0;peer<I(planner.nodes.size());++peer) {
          const auto& other=planner.nodes[peer];
          if((node.parallel>=0 && node.parallel==other.parallel) ||
              (node.projectionConvGroup>=0 && node.projectionConvGroup==other.projectionConvGroup) ||
              node.projectionSolvePeer==peer || other.projectionSolvePeer==member) {
            if(peer<begin) { begin=peer;changed=true; }
            if(peer>=end) { end=peer+1;changed=true; }
          }
        }
      }
    }
    return accessStageCache[index]={begin,end};
  }
  // A source-side SXM cannot read a MEM ICU while the same queue writes the
  // unpacked words. Keep queue identity independent of source row and order.
  using UnpackQueues=std::pair<I,V>; // bank (-1 for all banks), sorted slices
  static UnpackQueues unpackQueues(I bank,V ids) {
    llvm::sort(ids);
    ids.erase(std::unique(ids.begin(),ids.end()),ids.end());
    return {bank,std::move(ids)};
  }
  static std::string unpackClass(const UnpackQueues &source) {
    std::string key=source.first<0 ? "_all_banks" : "_src_bank"+std::to_string(source.first);
    for (I slice:source.second) key+="_s"+std::to_string(slice);
    return key;
  }
  fc::analysis::MemoryResourcePlanner transportConstraints(
      I nodeIndex, const std::string &side, llvm::ArrayRef<mlir::DictionaryAttr> protectedBuffers,
      size_t &excludedQueues,std::set<UnpackQueues> *unpackSources=nullptr) {
    // Each request lives for one fully drained copy operation. Keep address
    // occupancy distinct from queue exclusion: a prefetched page owns its
    // MEM ICU even when the requested rows do not intersect that page.
    fc::analysis::MemoryResourcePlanner resources(fc::analysis::memoryResourceLimits(s.target));
    const auto reserve=[&](mlir::DictionaryAttr p,bool queue=false) {
      if(!p || (text(p,"hemisphere")!=side && text(p,"hemisphere")!="both" && side!="both"))return;
      const auto firstRegion=resources.regions().size();
      if(!fc::analysis::addMemoryPlacementConstraint(resources,s.target,p,
          queue?"transport.busy_queue":"transport.live",0,1,queue))
        throw GraphSramAllocationFailure("invalid transport resource constraint at node "+
            std::to_string(nodeIndex)+" layout="+text(p,"kind")+" rows="+
            std::to_string(field(p,"instruction_count")));
      if (!unpackSources || queue) return;
      for (auto index=firstRegion;index<resources.regions().size();++index) {
        const auto &region=resources.regions()[index];
        const I bank=region.banks.size()>1 ? -1 : region.banks.front();
        // Preserve the plane order of an ordinary placement. Segmented
        // operands publish a separate physical footprint per segment.
        const auto ids=(p.get("mxm_rhs_segments") || p.get("projection_source_segments"))
            ? region.slices : slices(p);
        if (!ids.empty()) unpackSources->insert(unpackQueues(bank,ids));
        // Planar stripes and distributed producers can be viewed one byte
        // pair or FP32 word at a time by the SXM.
        for (I planes:{2,4}) for (I first=0;first+planes<=I(ids.size());first+=2)
          unpackSources->insert(unpackQueues(bank,V(ids.begin()+first,ids.begin()+first+planes)));
      }
    };
    std::set<I> pageQueues=weightSlotSlices;
    for(const auto &node:planner.nodes)for(auto p:node.in) {
      if(!field(p,"page_rows") && !p.get("paged_weight"))continue;
      for(I slice:slices(p))pageQueues.insert(slice);
      if(auto ids=p.getAs<mlir::ArrayAttr>("page_storage_slices"))
        for(auto id:ids)pageQueues.insert(llvm::cast<mlir::IntegerAttr>(id).getInt());
    }
    for(I bank=0;bank<s.target.memory().banks_per_slice;++bank)
      for(I slice:pageQueues)
        if(!resources.addConstraint({"transport.weight_queue",{slice},{bank},3,0,0,0,1,false,true}))
          throw GraphSramAllocationFailure("invalid transport weight queue");
    for(const auto &entry:statics) {
      const Key key{-2,entry.second.index};
      if(!last.count(key) || last.at(key)>=nodeIndex)reserve(entry.second.p);
    }
    for(const auto &entry:cache) {
      const I born=entry.first.first==-3 ? I(planner.nodes.size()) : std::max<I>(0,entry.first.first);
      const I dead=last.count(entry.first)?last.at(entry.first):I(planner.nodes.size());
      if(born<=nodeIndex && dead>=nodeIndex)reserve(entry.second);
    }
    for(const auto &entry:exclusiveReadQueues)
      if(entry.begin<=nodeIndex && nodeIndex<=entry.end)reserve(entry.p,true);
    if(nodeIndex>=0 && nodeIndex<I(planner.nodes.size())) {
      const auto &node=planner.nodes[nodeIndex];
      // Earlier operand materializations remain live until this consumer.
      for(auto p:node.in)reserve(p);
      for(auto p:node.out)reserve(p);
      // An explicitly overlapped group can still be executing during another
      // member's preparation. Preserve all of its native queues, not just rows.
      for(I i=0;i<I(planner.nodes.size());++i) {
        const auto &peer=planner.nodes[i];
        const bool concurrent=(node.parallel>=0 && peer.parallel==node.parallel)
            || (node.projectionConvGroup>=0 && peer.projectionConvGroup==node.projectionConvGroup)
            || node.projectionSolvePeer==i || peer.projectionSolvePeer==nodeIndex;
        if(!concurrent)continue;
        for(auto p:peer.in)reserve(p,true);
        for(auto p:peer.out)reserve(p,true);
        for(auto p:peer.workspaces)reserve(p,true);
      }
    }
    for(auto p:protectedBuffers)reserve(p,true);
    excludedQueues = pageQueues.size();
    return resources;
  }
  std::vector<fc::analysis::MemoryResourceCandidate> transportRoutes(I planes, I preferredBank,
                                                                      const std::string &side) {
    V banks{preferredBank};
    for (I bank=0;bank<s.target.memory().banks_per_slice;++bank)
      if (bank!=preferredBank) banks.push_back(bank);
    std::vector<fc::analysis::MemoryResourceCandidate> routes;
    for (I bank:banks) for (I first=0;first+planes<=s.target.memory().slices_per_hemisphere;++first)
      routes.push_back({range(planes,first),{bank},fc::analysis::memoryHemisphereMask(side),0});
    return routes;
  }
  // The peer hop's endpoints are both on the other hemisphere. Their MEM
  // queues therefore add no constraints on the relay's side. Bind its row
  // capacity ranges before scheduling, for each tile and byte-plane width.
  mlir::DenseI64ArrayAttr peerRelayPlanes;
  mlir::ArrayAttr peerRelayBindings;
  mlir::ArrayAttr encodeRelayBands(const std::vector<fc::analysis::MemoryResourceRegion> &bands) {
    llvm::SmallVector<mlir::Attribute> entries;
    for (const auto &slot:bands) entries.push_back(s.b.getDictionaryAttr({
        s.b.getNamedAttr("bank",s.b.getI64IntegerAttr(slot.banks.front())),
        s.b.getNamedAttr("base_row",s.b.getI64IntegerAttr(slot.base_row)),
        s.b.getNamedAttr("first_slice",s.b.getI64IntegerAttr(slot.slices.front())),
        s.b.getNamedAttr("rows_through",s.b.getI64IntegerAttr(slot.rows))}));
    return s.b.getArrayAttr(entries);
  }
  mlir::ArrayAttr bindPeerRelays() {
    llvm::SmallVector<mlir::Attribute> tiles;
    // The last entry covers gathers of public outputs after all tiles drain.
    for (I n=0;n<=I(planner.nodes.size());++n) {
      mlir::NamedAttrList classes;
      if (peerRelayPlanes) for (std::string side:{"east","west"}) {
        size_t excluded=0;
        std::set<UnpackQueues> sources;
        auto resources=transportConstraints(n,side,{},excluded,&sources);
        for (I planes:peerRelayPlanes.asArrayRef()) for (I bank=0;bank<s.target.memory().banks_per_slice;++bank) {
          const auto key=relayClass(side,planes,bank);
          const auto depth=s.target.memory().sram_depth_rows;
          const auto routes=transportRoutes(planes,bank,side);
          auto bands=resources.drainedScratchBindings(routes,depth);
          classes.set(key,encodeRelayBands(bands));
          if (bank!=0 || (planes!=2 && planes!=4)) continue;
          for (const auto &source:sources) {
            auto blocked=[&](const auto &slot) {
              return (source.first<0 || source.first==slot.banks.front()) &&
                  llvm::any_of(slot.slices,[&](I id){return llvm::is_contained(source.second,id);});
            };
            if (!llvm::any_of(bands,blocked)) continue;
            auto available=routes;
            llvm::erase_if(available,blocked);
            classes.set(key+unpackClass(source),encodeRelayBands(resources.drainedScratchBindings(available,depth)));
          }
        }
      }
      tiles.push_back(classes.getDictionary(&s.context));
    }
    return s.b.getArrayAttr(tiles);
  }
  static std::string relayClass(const std::string &side,I planes,I bank) {
    return side+"_planes"+std::to_string(planes)+"_bank"+std::to_string(bank);
  }
  mlir::DictionaryAttr allocateTransportBuffer(mlir::DictionaryAttr preferred,
      llvm::ArrayRef<mlir::DictionaryAttr> protectedBuffers) {
    const I planes=slices(preferred).size(), rows=field(preferred,"instruction_count");
    const I depth=s.target.memory().sram_depth_rows;
    const auto side=text(preferred,"hemisphere");
    if(planes<=0 || planes>4 || rows<=0 || rows>depth)
      throw GraphSramAllocationFailure("planar transport request exceeds a bank or four byte planes");
    size_t excludedQueues=0;
    auto resources=transportConstraints(transportNode,side,protectedBuffers,excludedQueues);
    const I bank=field(preferred,"bank");
    if (transportNode<0 || transportNode>I(planner.nodes.size()) || !peerRelayPlanes ||
        !llvm::is_contained(peerRelayPlanes.asArrayRef(),planes) || protectedBuffers.size()!=2)
      throw GraphSramAllocationFailure("transport has no planned tile or plane width at "+s.transportPhase);
    const auto other=side=="east"?"west":"east";
    const auto src=protectedBuffers[0];
    const bool unpack=text(src,"hemisphere")==side;
    if (text(protectedBuffers[1],"hemisphere")!=other || (!unpack && text(src,"hemisphere")!=other))
      throw GraphSramAllocationFailure("transport endpoints disagree with the planned relay at "+s.transportPhase);
    auto tile=llvm::dyn_cast<mlir::DictionaryAttr>(peerRelayBindings[transportNode]);
    const auto key=relayClass(side,planes,bank);
    auto ranges=tile ? tile.getAs<mlir::ArrayAttr>(key) : mlir::ArrayAttr{};
    if (!ranges) throw GraphSramAllocationFailure("missing bound peer relay for "+s.transportPhase);
    if (unpack) {
      const bool allBanks=field(src,"bank_tile_rows") && s.target.memory().banks_per_slice>1;
      const auto queues=unpackQueues(allBanks ? -1 : field(src,"bank"),slices(src));
      if (auto alternative=tile.getAs<mlir::ArrayAttr>(key+unpackClass(queues))) ranges=alternative;
    }
    I previous=0;
    for (auto entry:ranges) {
      auto band=llvm::dyn_cast<mlir::DictionaryAttr>(entry);
      auto integer=[&](llvm::StringRef key)->I {
        auto v=band ? band.getAs<mlir::IntegerAttr>(key) : mlir::IntegerAttr{};
        if (!v) throw GraphSramAllocationFailure("invalid bound peer relay field for "+s.transportPhase);
        return v.getInt();
      };
      I through=integer("rows_through"),first=integer("first_slice"),selected=integer("bank"),row=integer("base_row");
      if (through<=previous || through>depth || first<0 || first>s.target.memory().slices_per_hemisphere-planes ||
          selected<0 || selected>=s.target.memory().banks_per_slice || row<0 || row>depth-through)
        throw GraphSramAllocationFailure("invalid bound peer relay geometry for "+s.transportPhase);
      previous=through;
      if (rows>through) continue;
      fc::analysis::MemoryResourceRegion home{"transport.relay",range(planes,first),{selected},
          fc::analysis::memoryHemisphereMask(side),row,rows,0,1,true,true};
      if (!resources.reserve(home)) throw GraphSramAllocationFailure("bound peer relay conflicts with live MEM or ICU queue at "+s.transportPhase);
      transportBufferPlan.push_back(J{{"consumer_node",transportNode},{"phase",s.transportPhase},
          {"side",side},{"bank",selected},{"slices",s.array(home.slices)},{"base_row",row},{"rows",rows},
          {"binding","physical_tensor"},{"relay_role",unpack?(s.selectedScalarPack.empty()?"source_sxm_unpack":"source_sxm_pack"):"peer_copy"},
          {"release","after_copy_drain"},{"excluded_weight_queues",I(excludedQueues)}});
      return s.change(preferred,J{{"slices",s.array(home.slices)},{"base_row",row},{"bank",selected}});
    }
    throw GraphSramAllocationFailure("no bound relay capacity for "+s.transportPhase+"; replan its transfer");
  }
  Linker(Planner &p, std::vector<Tensor> out, fs::path dir,bool tightFit,
         const fs::path &planOnly,mlir::ModuleOp suppliedPlan)
      : planner(p), s(p.context, p.target), finals(std::move(out)),
        directory(std::move(dir)),tightFitMemory(tightFit) {
    if(auto policy=p.policies.get("ftlpu.external_output_indices")) {
      auto indices=llvm::dyn_cast<mlir::ArrayAttr>(policy);
      if(!indices) throw std::runtime_error("external_output_indices must be an integer array");
      for(auto item:indices) {
        auto index=llvm::dyn_cast<mlir::IntegerAttr>(item);
        if(!index || index.getInt()<0 || index.getInt()>=I(finals.size()) ||
           !externalOutputs.insert(index.getInt()).second)
          throw std::runtime_error("external_output_indices contains a duplicate or invalid result index");
      }
    } else for(I i=0;i<I(finals.size());++i)externalOutputs.insert(i);
    if (!suppliedPlan) {
      for (I i:externalOutputs)
        p.exportFeatureRowNorm(finals[i],"export"+std::to_string(i));
      orderStripedBiasPages(p,finals);
      planProjectionSolveOverlap(p,finals);
      planProjectionConvOverlap(p,finals);
      planProjectionVectorOverlap(p,finals);
      orderResidentProducts(p,finals);
      orderSplitRowPrefix(p,finals);
      orderTerminalPageSums(p,finals);
      orderColumnPipeline(p,finals);
      orderRotaryColumns(p,finals);
      verifyColumnWindows(p); verifyRotaryColumns(p);
      if (p.kernelHandoffPlan) saveTileOrder(p,*p.kernelHandoffPlan,finals);
      indexTileReaders();
      planPlanarHandoffs();
      exportedPlan=makeSymbolicHandoffs();
      if (llvm::any_of(p.nodes,[](const auto &n){return n.fifoPanelRows>0 && n.outputs.size()==5;}))
        (*exportedPlan)->setAttr("ftlpu.plan.fifo_quarters",mlir::UnitAttr::get((*exportedPlan).getContext()));
      if (llvm::any_of(p.nodes,[](const auto &n){return n.fifoPanelRows>0;}))
        (*exportedPlan)->setAttr("ftlpu.plan.fifo_panels",mlir::UnitAttr::get((*exportedPlan).getContext()));
      if (mlir::failed(fc::plan::verifyResolvedHandoffs(*exportedPlan)))
        throw std::runtime_error("Kernel -> Plan requires resolved symbolic handoffs");
      if (!planOnly.empty()) writeSymbolicHandoffs(*exportedPlan,planOnly);
      return;
    }
    if (!planOnly.empty())
      throw std::runtime_error("cannot export a new Plan while binding a supplied Plan");
    if(p.alternateSumPages!=p.usedAlternateSumPages)
      throw std::runtime_error("saved alternate sum pages do not match the graph");
    if(p.pairRemainderRows!=p.usedRemainderRows)
      throw std::runtime_error("saved remainder rows do not match the graph");
    if(p.allowIndependentTails!=llvm::any_of(p.nodes,[](const auto &n){return n.independentActivationSides;}))
      throw std::runtime_error("saved independent activation selection does not match the graph");
    if(p.quarterFifoPanels!=llvm::any_of(p.nodes,[](const auto &n){
        return n.fifoPanelRows>0 && n.outputs.size()==5;}))
      throw std::runtime_error("saved FIFO panel partition does not match the graph");
    if(p.useFifoPanels!=llvm::any_of(p.nodes,[](const auto &n){return n.fifoPanelRows>0;}))
      throw std::runtime_error("saved FIFO panel selection does not match the graph");
    for (const auto &n:p.nodes) if(n.fifoPanelRows>0)
      for (const auto &out:n.outputs)
        physicalRowQuantum=std::gcd(physicalRowQuantum,I(out.shape[0]));
    restoreTileOrder(p,finals,suppliedPlan);
    verifyColumnWindows(p); verifyRotaryColumns(p);
    // Check the private conversion while it still contains the Kernel
    // operation. The scheduled function no longer owns that operation.
    for (I i=1;i<I(p.nodes.size());++i)
      if (p.nodes[i].replicateColumns &&
          convertsPairedPageSum(p.nodes[i-1],p.nodes[i],i-1))
        pairedSumRounds.insert(i);
    indexTileReaders();
    consumingSavedPlan=true;
    bindSymbolicHandoffs(suppliedPlan);
    for(auto edge:suppliedPlan.getOps<fc::plan::PlanHandoffOp>()) {
      auto index=edge->getAttrOfType<mlir::IntegerAttr>("consumer_index");
      if(index && edge.getKind()=="direct_read")
        directPeerPorts.emplace(index.getInt(),edge.getInputAttr().getInt());
    }
    weightPolicy=fc::target::GraphWeightPaging::resolve(p.target,p.policies);
    weightPingPong=weightPolicy.overlap;
    for(auto attr:p.policies) (*s.module)->setAttr(attr.getName(),attr.getValue());
    if(s.planarTransport())
      s.requestTransportBuffer=[this](auto preferred,auto protectedBuffers) {
        return allocateTransportBuffer(preferred,protectedBuffers);
      };
    if (weightPingPong) {
      // Reserve both slots before allocating graph values. A bank's MEM ICU
      // cannot read an activation while a page WRITE_SYNC owns that queue,
      // even when their row ranges are disjoint. The executable's MEM/SR
      // lease proof therefore also checks queue lifetimes before a refill.
      // Use one contiguous weight group, leaving contiguous 16-slice
      // activation groups available to the wide transpose/norm kernels.
      // Change the tensor placements before native lowering so MEM issue
      // times are recomputed for the new physical SR distances.
      const I residentGroups=residentPlaneGroups(weightPolicy);
      const I bankCount=s.target.memory().banks_per_slice;
      fc::target::weight_pages::SlotPlanner slots({s.target.memory().sram_depth_rows,
          bankCount,residentGroups});
      I nextSlot=0;
      std::vector<KPageSlot> residentSlots(p.nodes.size(),KPageSlot{-1,0});
      // Bind one saved wave at a time, using actual page sizes. Earlier
      // waves can reuse the same rows only after their last consumer.
      for(I start=0;start<I(p.nodes.size());) {
        auto flagsAt=[&](I idx)->mlir::DictionaryAttr {
          if(!p.nodes[idx].function)return {};
          auto tasks=p.nodes[idx].function.getOps<fc::tensor::ProjectionTaskOp>();
          if(!llvm::hasSingleElement(tasks))return {};
          return (*tasks.begin()).getConfig();
        };
        auto flags=flagsAt(start);
        if(!flags || !flags.contains("resident_k_chain")) { ++start;continue; }
        // The original single-chain Plan did not encode an explicit
        // first wave. Its first and only reduction starts at node zero.
        const bool implicitFirst=!flags.contains("resident_wave_start");
        if(implicitFirst && start!=0)
          throw GraphSramAllocationFailure("replan resident projection: missing wave head");
        V sizes;
        I end=start;
        bool joined=false;
        for(;end<I(p.nodes.size());++end) {
          auto cfg=flagsAt(end);
          if(!cfg || !cfg.contains("resident_k_chain") ||
             (end>start && cfg.contains("resident_wave_start")))break;
          auto &n=p.nodes[end];
          if(n.in.size()<2 || text(n.in[1],"kind")!="w8a16_mxm_weight_striped" ||
             I(slices(n.in[1]).size())!=weightPolicy.slice_count ||
             !cfg.contains("acc_reduction") ||
             (cfg.contains("paired_w8_stripes") && !cfg.contains("paired_planar_drain")))
            throw GraphSramAllocationFailure("replan resident projection: incompatible WS binding");
          if(implicitFirst && (cfg.contains("resident_join_next") ||
             cfg.getAs<mlir::DictionaryAttr>("acc_reduction").get("chain")!=
             flags.getAs<mlir::DictionaryAttr>("acc_reduction").get("chain")))
            throw GraphSramAllocationFailure("replan resident projection: ambiguous legacy wave");
          joined |= cfg.contains("resident_join_next");
          sizes.push_back(field(n.in[1],"instruction_count"));
          n.residentWaveHead=start;
        }
        auto packed=packKPages(sizes,bankCount*(joined?residentGroups:1),weightPolicy.rows);
        if(packed.empty())
          throw GraphSramAllocationFailure("replan resident projection: wave exceeds physical page capacity");
        std::copy(packed.begin(),packed.end(),residentSlots.begin()+start);
        start=end;
      }
      // A spatial tile consumes the same immutable convolution page as the
      // next tile. Window assembly and bias do not evict it. Identify equal
      // consecutive page uses after graph ordering, including across frames.
      std::map<I,I> pageOwner,pageEnd;
      I owner=-1;
      for (I i=0;i<I(p.nodes.size());++i) {
        const auto &n=p.nodes[i];
        if (!n.causalWindowProjection) {owner=-1;continue;}
        if (n.projectionPageFamily<0) continue;
        if (n.inputs.size()!=2 || n.in.size()!=2 || !n.inputs[1].external() ||
            text(n.in[1],"kind")!="w8a16_mxm_weight_striped" || field(n.in[1],"page_rows")) {
          owner=-1;continue;
        }
        if (owner>=0) {
          const auto &a=p.nodes[owner].inputs[1],&b=n.inputs[1];
          if (p.nodes[owner].in[1]==n.in[1] && a.constant==b.constant &&
              a.sourceOffset==b.sourceOffset && a.sourceView==b.sourceView &&
              a.shape==b.shape && a.data==b.data) {
            pageOwner[i]=owner;pageEnd[owner]=i;continue;
          }
        }
        owner=i;
      }
      for (I ni=0;ni<I(p.nodes.size());++ni) {
        auto& node=p.nodes[ni];
        for (I operand=0;operand<I(node.in.size());++operand) {
        auto placement=node.in[operand];
        // Dense/native composite adapters have already planned their complete
        // residency using the common planner. Do not rewrite one role without
        // also rewriting its internal page traversals and workspace ABI.
        if(auto native=placement.getAs<mlir::BoolAttr>("paged_weight");
            native && native.getValue()) continue;
        if (text(placement,"kind")=="w8a16_mxm_weight_striped") {
          if (auto it=pageOwner.find(ni);it!=pageOwner.end()) {
            auto resident=p.nodes[it->second].in[operand];
            if (field(resident,"page_last_consumer_node",-1)>=ni) {
              node.in[operand]=resident;
              for (auto &slot:node.inputSlots[operand]) slot.set(resident);
              continue;
            }
          }
          const I weightGroup=node.projectionWeightGroup;
          if(weightGroup>=0 && ni>0 && p.nodes[ni-1].projectionWeightGroup==weightGroup) {
            placement=p.nodes[ni-1].in.at(operand);
            node.in[operand]=placement;
            for(auto& slot:node.inputSlots[operand]) slot.set(placement);
            continue;
          }
          I lastConsumer=ni;
          while(weightGroup>=0 && lastConsumer+1<I(p.nodes.size()) &&
                p.nodes[lastConsumer+1].projectionWeightGroup==weightGroup) ++lastConsumer;
          const I rows=field(placement,"instruction_count");
          if (rows>weightPolicy.rows)
            throw std::runtime_error("projection page exceeds planned slot capacity");
          const I count=slices(placement).size();
          if(count>weightPolicy.slice_count)
            throw std::runtime_error("projection weight planes exceed reserved slice group");
          const bool resident=node.residentWaveHead>=0;
          const auto slot=residentSlots[ni];
          if(resident && operand!=1)
            throw GraphSramAllocationFailure("replan resident projection: unexpected weight operand");
          const I groupId=resident?slot.index/bankCount:0;
          const auto group=range(count,weightPolicy.slice_base-groupId*weightPolicy.slice_count);
          std::optional<fc::target::weight_pages::Slot> selected;
          I release=0;
          auto reserveThrough=[&](I until) {
            for(I attempt=0;attempt<s.target.memory().banks_per_slice;++attempt) {
              fc::target::weight_pages::Slot candidate{(nextSlot+attempt)%s.target.memory().banks_per_slice,
                  0,1,weightPolicy.base_row,rows};
              if(resident) {
                if(attempt)break;
                candidate.bank=slot.index%bankCount;
                candidate.slice_group_begin=groupId;
                candidate.base_row+=slot.offset;
              }
              bool conflict=false;
              for(I consumer=resident?node.residentWaveHead:ni;consumer<=until;++consumer)
                for(auto workspace:p.nodes[consumer].workspaces)
                if(field(workspace,"bank")==candidate.bank
                    && field(workspace,"base_row")<candidate.base_row+rows
                    && candidate.base_row<field(workspace,"base_row")+field(workspace,"instruction_count")
                    && llvm::any_of(slices(workspace),[&](I slice){return contains(group,slice);}))
                  conflict=true;
              if(conflict) continue;
              release=slots.earliestReuse(candidate,0).value_or(ni+1);
              const I begin=resident?node.residentWaveHead:ni;
              if(release>begin || !slots.reserve(candidate,{begin,until+1})) continue;
              selected=candidate;lastConsumer=until;break;
            }
          };
          if (auto end=pageEnd.find(ni);end!=pageEnd.end()) reserveThrough(end->second);
          if (!selected) reserveThrough(lastConsumer);
          if(!selected) throw GraphSramAllocationFailure("weight page conflicts with native consumer workspace");
          nextSlot=(selected->bank+1)%s.target.memory().banks_per_slice;
          placement=s.change(placement,J{{"slices",s.array(group)},
              {"bank",selected->bank},{"base_row",selected->base_row},
              {"page_consumer_node",ni},{"page_release_before_node",release}});
          for (auto task:node.function.getOps<fc::tensor::ProjectionTaskOp>())
            if (task.getConfig().contains("paired_w8_stripes")) {
              if (lastConsumer!=ni || count!=8 || operand!=1)
                throw std::runtime_error("paired W8 page requires eight private weight planes");
              placement=s.change(placement,J{{"paired_w8_stripes",true}});
            }
          if(weightGroup>=0 || lastConsumer>ni)
            placement=s.change(placement,J{{"page_last_consumer_node",lastConsumer}});
          node.in[operand]=placement;
          for(auto& slot:node.inputSlots[operand]) slot.set(placement);
          for(I slice:slices(placement)) weightSlotSlices.insert(slice);
        }
        }
      }
    }
    for (I i = 0; i < I(p.nodes.size()); ++i) {
      for (auto &a : p.nodes[i].inputs)
        for (auto source : a.refs.producers()) {
          last[source] = i;
          auto &users=consumersByValue[source];
          if (users.empty() || users.back()!=i) users.push_back(i);
        }
      if (!p.nodes[i].module)
        continue;
      // Scaled/KS/delta results are physical scratch even if not exposed by
      // the graph. Give them real homes until the composite step retires.
      if(!p.nodes[i].function.getOps<fc::kernel::ScaledMatvecOp>().empty())
        for(I oi=0;oi<I(p.nodes[i].outputs.size());++oi)
          last.try_emplace({i,oi},i);
      for (auto workspace : p.nodes[i].workspaces) {
        if (field(workspace,"bank")==0) {
          for(auto h:{"east","west"})
            if(text(workspace,"hemisphere")==h || text(workspace,"hemisphere")=="both")
              for(I slice:slices(workspace)) nativeBank0[{h,slice}].push_back(
                {i,field(workspace,"base_row"),field(workspace,"base_row")+field(workspace,"instruction_count")});
          continue;
        }
        if (field(workspace, "bank") != 1) continue;
        for (auto h : {"east", "west"})
          if (text(workspace, "hemisphere") == h ||
              text(workspace, "hemisphere") == "both")
            for (I slice : slices(workspace))
              nativeTimed[{h, slice}].push_back(
                  {i, field(workspace, "base_row"),
                   field(workspace, "base_row") +
                       field(workspace, "instruction_count")});
      }
    }
    // Generic layout-conversion workspaces are graph resources too. They
    // cannot alias a long-lived producer result, including a paired result on
    // both hemispheres. Reserve them before selecting retained output slices.
    const I half = s.target.memory().sram_depth_rows / 2;
    if(!s.planarTransport())for (I slice = 0; slice < 8; ++slice)
      native[{"east", slice}].push_back({0, half});
    if(!s.planarTransport())for (I slice = 32; slice < s.target.memory().slices_per_hemisphere; ++slice)
      native[{"east", slice}].push_back({0, half});
    if(!s.planarTransport())for (I slice = s.linkerScratchSlice(); slice < s.target.memory().slices_per_hemisphere; ++slice)
      native[{"west", slice}].push_back({0, half});
    for (auto &f : finals)
      for (auto source : f.refs.producers())
        last[source] = p.nodes.size();
  }
  #include "GraphMemoryAllocation.inc"
  #include "GraphInputBinding.inc"
  #include "GraphOperandTransport.inc"
  #include "GraphResidentPlacement.inc"
  #include "PackedRowScalePlan.inc"
  std::map<I,std::vector<mlir::DictionaryAttr>> scaleCoefficients,scaleStripes;

  bool preferMirroredTap(I ni) const {
    if(ni<0 || ni>=I(planner.nodes.size()) || s.target.streams().streams_per_direction<22)
      return false;
    const auto enabled=planner.policies.getAs<mlir::BoolAttr>("ftlpu.passive_sr_multicast");
    if(enabled && !enabled.getValue())return false;
    const auto &node=planner.nodes[ni];
    if(!node.mirroredJoin || node.gatheredFifo || node.inputs.size()!=1 ||
       node.inputs[0].external() || node.inputs[0].refs.empty() ||
       !joinedRegions.count({ni,0})) return false;
    const auto users=consumersByValue.find({ni,0});
    return users!=consumersByValue.end() && llvm::any_of(users->second,[&](I id){
      return id>=0 && id<I(planner.nodes.size()) && planner.nodes[id].residentActivationTileCommands;
    });
  }
  #include "PlanarAccessPlanning.inc"
  #include "PlanarHandoffs.inc"
#include "FlashNativeAddresses.inc"
#include "ProjectionNativeAddresses.inc"
  #include "RotaryPlanarSchedule.inc"
  #include "ProjectionBiasSchedule.inc"
  #include "PairedProjectionSum.inc"
  #include "PlanarRmsNormSchedule.inc"
  #include "WideBf16ProductSchedule.inc"
  #include "RotaryTilePipeline.inc"
  // The MEM ABI remains one planar buffer per stripe. When the physical
  // ports agree, keep one K tile in WS and issue all token stripes against it.
  void planResidentWeightStripes() {
    const auto &hw=s.target.throughput();
    const auto tile=hw.mxm_rows;
    if(!s.target.supports_mxm_weight_activation_overlap() || hw.mxm_weight_buffers!=2)
      return;
    auto &nodes=planner.nodes;
    for(I first=0;first<I(nodes.size());) {
      const I group=nodes[first].projectionWeightGroup;
      I end=first+1;
      while(group>=0 && end<I(nodes.size()) && nodes[end].projectionWeightGroup==group)++end;
      const I count=end-first;
      const I leader=first;
      first=end;
      if(count<2 || count>hw.mxm_accumulator_blocks)continue;
      std::vector<fc::tensor::ProjectionTaskOp> tasks;
      std::set<I> ingress,egress,weights;
      for(I j=leader;j<end;++j) {
        auto &n=nodes[j];
        if(!n.module || n.parallel>=0 || n.projectionSolvePeer>=0 || n.projectionConvGroup>=0 ||
           n.inputs.size()!=2 || n.out.size()!=1 || !n.inputs[0].external() || !n.inputs[1].external() ||
           n.in[1]!=nodes[leader].in[1] || n.function->hasAttr("ftlpu.imem_drain_after"))break;
        auto ops=n.function.getOps<fc::tensor::ProjectionTaskOp>();
        if(!llvm::hasSingleElement(ops))break;
        auto op=*ops.begin();
        auto cfg=op.getConfig();
        auto scale=cfg.getAs<mlir::DictionaryAttr>("w8_scale_home");
        if(op.getKind()!="linear" || !cfg.get("rhs_block_scales") || !scale ||
           field(cfg,"m")!=tile || field(cfg,"n")!=hw.mxms_per_hemisphere*s.target.memory().hemispheres*tile ||
           cfg.get("graph_live_output_columns") || field(n.out[0],"bank_tile_rows")!=tile ||
           text(n.in[0],"kind")!="fp16_pair_planar" || op.getMemoryPlan().get("source_input") ||
           n.in[0].get("projection_source_segments") || n.in[0].get("bank_tile_rows") ||
           (!tasks.empty() && (cfg.get("k")!=tasks.front().getConfig().get("k") ||
              cfg.get("rhs_block_scales")!=tasks.front().getConfig().get("rhs_block_scales") ||
              scale!=tasks.front().getConfig().get("w8_scale_home"))))break;
        tasks.push_back(op);
        for(I slice:slices(n.in[0]))ingress.insert(slice);
        for(I slice:slices(n.out[0]))egress.insert(slice);
        for(auto home:{n.in[1],scale})for(I slice:slices(home))weights.insert(slice);
      }
      if(I(tasks.size())!=count || llvm::any_of(ingress,[&](I slice){return weights.count(slice)||egress.count(slice);}) ||
         llvm::any_of(egress,[&](I slice){return weights.count(slice);}))continue;
      const auto overlap=tasks.back().getConfig().get("paired_sum_overlap");
      separatePlanarStreamDirections |= weightPingPong;
      for(I i=0;i<count;++i) {
        auto task=tasks[i];
        mlir::NamedAttrList cfg(task.getConfig());
        cfg.set("resident_token_stripes",s.b.getI64IntegerAttr(count));
        cfg.set("resident_token_index",s.b.getI64IntegerAttr(i));
        if(overlap)cfg.set("paired_sum_overlap",overlap);
        task->setAttr("config",cfg.getDictionary(&s.context));
        nodes[leader+i].residentStripeFirst=leader;
        nodes[leader+i].residentStripeCount=count;
      }
      planner.strategySelections.push_back(J{{"node",nodes[leader].name},{"selected","reuse_ws_across_token_stripes"},
          {"token_stripes",count},{"accumulator_rows_per_mxm",count*tile}});
    }
    for(I next=1;next<I(nodes.size());++next) {
      auto &head=nodes[next];
      const auto &tail=nodes[next-1];
      if(head.residentStripeFirst!=next || tail.residentStripeFirst<0 || tail.opensActivationWindow ||
         head.residentStripeCount!=tail.residentStripeCount || !weightPingPong ||
         field(head.in[1],"bank")==field(tail.in[1],"bank") ||
         field(head.in[1],"page_consumer_node",-1)!=next ||
         field(tail.in[1],"page_last_consumer_node",-1)!=next-1)continue;
      const I previous=tail.residentStripeFirst;
      auto previousTask=*nodes[previous].function.getOps<fc::tensor::ProjectionTaskOp>().begin();
      const auto previousCfg=previousTask.getConfig();
      const I blocks=field(previousCfg,"k")/tile;
      if(blocks<2 || hw.mxm_prefill_weight_streams<hw.mxms_per_hemisphere ||
         hw.mxm_prefill_weight_streams>=hw.mxm_int8_load_streams_per_cycle)continue;
      auto nextTask=*head.function.getOps<fc::tensor::ProjectionTaskOp>().begin();
      std::set<I> incoming;
      for(auto home:{head.in[1],nextTask.getConfig().getAs<mlir::DictionaryAttr>("w8_scale_home")})
        for(I slice:slices(home))incoming.insert(slice);
      bool independent=true;
      for(I j=previous;j<next;++j)
        for(auto home:{nodes[j].in[0],nodes[j].out[0]})
          for(I slice:slices(home))independent &= !incoming.count(slice);
      if(!independent)continue;
      const I phase=(field(previousCfg,"resident_ws_phase")+blocks)%hw.mxm_weight_buffers;
      for(I j=previous;j<next+head.residentStripeCount;++j) {
        auto task=*nodes[j].function.getOps<fc::tensor::ProjectionTaskOp>().begin();
        mlir::NamedAttrList cfg(task.getConfig());
        if(j<next)cfg.set("yield_before_final_compute",s.b.getUnitAttr());
        else {
          cfg.set("previous_resident_rows",s.b.getI64IntegerAttr(tail.residentStripeCount*tile));
          cfg.set("resident_ws_phase",s.b.getI64IntegerAttr(phase));
        }
        task->setAttr("config",cfg.getDictionary(&s.context));
      }
      head.takesResidentWeightHandoff=true;
      planner.strategySelections.push_back(J{{"node",head.name},{"selected","install_ws_during_previous_final_compute"},
          {"previous_page",nodes[previous].name},{"first_ws_bank",phase}});
    }
  }

  // Both halves are still needed in their original queues while the
  // passive bridge is reading them. Reserve an independent receive pair
  // for this node only, or keep the in-place two-round implementation.
  void tryPeerReceivers(I ni,std::vector<mlir::DictionaryAttr> ports) {
    auto &node=planner.nodes[ni];
    if (!node.preferSplitPeerRhs || ni<2 || node.parallel>=0 ||
        node.activationWindow>=0 || node.deviceTaskDrain ||
        node.inputs.size()!=2 || node.outputs.size()!=1 || ports.size()!=6 ||
        s.target.streams().streams_per_direction!=32 ||
        s.target.memory().slices_per_hemisphere<32) return;
    auto seed=planner.nodes[ni-1].function;
    if (!seed) return;
    auto a=seed->getAttrOfType<mlir::ArrayAttr>("ftlpu.row_chain_scratch");
    auto z=node.function->getAttrOfType<mlir::ArrayAttr>("ftlpu.row_chain_scratch");
    if (!a || a.size()!=2 || !z || z.size()!=3 || a[0]!=z[1] || a[1]!=z[0]) return;
    Tensor tile;
    tile.dtype="f32";
    tile.shape={node.outputs[0].shape[0]/2,node.outputs[0].shape[1]/2};
    V busy;
    auto exclude=[&](mlir::DictionaryAttr p) {
      for (I id:slices(p)) busy.push_back(id);
    };
    for(auto port:ports)exclude(port);
    const Key low{ni,-520}, high{ni,-521};
    if (memoryPlan.replaying()) {
      // Older bound graphs have no receiver probes. Only consume these
      // optional records if the first one belongs to this pair. A partial
      // or invalid reservation is still checked by BoundMemoryPlan,
      // followed by full workspace and native body comparison.
      auto next=memoryPlan.peek();
      auto name="graph."+std::to_string(ni)+":"+std::to_string(low.second);
      if (!next || next.get("name")!=s.b.getStringAttr(name)) return;
    }
    last[low]=ni;
    auto l=allocate(low,tile,"both",1,{},ports,{},busy,false,false,true);
    if(!l) {last.erase(low);return;}
    ports.push_back(l);
    exclude(l);
    last[high]=ni;
    auto h=allocate(high,tile,"both",1,{},ports,{},busy,false,false,true);
    if(!h) {
      memoryResourceAllocations.pop_back();
      cache.erase(low);
      live.erase(low);
      last.erase(low);
      last.erase(high);
      return;
    }
    node.workspaces.push_back(l);
    node.workspaces.push_back(h);
  }

  #include "GraphMemoryPlanning.inc"
  #include "GraphNativeScheduling.inc"
  #include "GraphTensorBinding.inc"
  #include "GraphPublicOutputs.inc"
  bool bindSplitPeerRhs(I i) {
    auto &n=planner.nodes[i], &seed=planner.nodes[i-1], &d=planner.nodes[i-2];
    const Key source{i-2,0}, left{i-1,0};
    if(!d.replicateColumns || retainedOutputHomes.count(source) ||
       publicTileSources.count(source) || last.at(source)!=i ||
       tileReaders.at(source).size()!=2 || !directPeerPorts.count({i-1,0}) ||
       !directPeerPorts.count({i,0}) || !directPeerPorts.count({i,1}) ||
       !seed.stagedInputs.at(0) || !seed.function->hasAttr("ftlpu.keep_row_chain_output") ||
       seed.function->hasAttr("ftlpu.previous_row_chain_input"))return false;
    auto a=seed.function->getAttrOfType<mlir::ArrayAttr>("ftlpu.row_chain_scratch");
    auto z=n.function->getAttrOfType<mlir::ArrayAttr>("ftlpu.row_chain_scratch");
    if(!a || a.size()!=2 || !z || z.size()!=3 || a[0]!=z[1] || a[1]!=z[0])return false;
    auto rhs=cache.at(source), lhs=cache.at(left);
    const I rows=n.outputs.front().shape[0];
    auto full=[&](mlir::DictionaryAttr p,I size) {
      if(!p || text(p,"kind")!="fp32_quad_planar" || text(p,"hemisphere")!="both" ||
         field(p,"instruction_count")!=size || field(p,"bank_tile_rows") ||
         field(p,"address_stride",1)!=1 ||
         p.get("storage_shape") || p.get("storage_offset") || p.get("planar_read") ||
         p.get("native_read_home") || field(p,"base_row")<0 ||
         field(p,"base_row")>s.target.memory().sram_depth_rows-size ||
         field(p,"bank")<0 || field(p,"bank")>=s.target.memory().banks_per_slice)return false;
      auto ids=slices(p);
      return ids.size()==4 && ids.front()>=0 &&
             ids.back()<s.target.memory().slices_per_hemisphere && ids==range(4,ids.front());
    };
    auto slots=[](Node &reader,I port) {
      auto &bindings=reader.inputSlots.at(port);
      return !bindings.empty() && llvm::all_of(bindings,[&](const auto &slot) {
        return slot.op && slot.get()==reader.in.at(port);
      });
    };
    if(rhs!=d.out.at(0) || lhs!=seed.out.at(0) || n.in.at(1)!=rhs || n.in.at(0)!=lhs ||
       !slots(seed,0) || !slots(n,0) || !slots(n,1))return false;
    auto input=seed.in.at(0);
    if(input!=rhs) {
      auto view=fc::analysis::decodePlanarRead(input);
      if(!view || view->offset || view->columns!=2 || view->rows!=rows ||
         view->rowChunk!=rows || view->columnStride!=rows || view->groupStride ||
         view->rowStride!=1)return false;
      mlir::NamedAttrList base(input);
      base.erase("planar_read");
      if(base.getDictionary(&s.context)!=rhs)return false;
    }
    // Three full homes and their three half-row queues are simultaneous
    // inverse ports. Different row numbers do not make a queue independent.
    std::vector<mlir::DictionaryAttr> ports{lhs,rhs,n.out.at(0)};
    for(auto home:z)ports.push_back(llvm::cast<mlir::DictionaryAttr>(home));
    for(unsigned j=0;j<ports.size();++j) {
      if(!full(ports[j],j<3?2*rows:rows/2))return false;
      for(unsigned k=0;k<j;++k)if(overlap(ports[j],ports[k]))return false;
    }
    // Keep the logical Plan and both allocator entries intact. Capture
    // the proven continuation in the independently checked Tensor body.
    // The two high quarters may survive in the same 1/2-word queue.
    // Retain the normal seed staging unless all three reservations meet.
    auto useSeedAssembly=[&]() {
      if(!n.preferSplitSeedAssembly || rows%4 || d.inputs.size()!=1 ||
         d.function->hasAttr("ftlpu.keep_row_chain_output") ||
         d.function->hasAttr("ftlpu.share_row_chain_output") ||
         d.function->hasAttr("ftlpu.subdivide_row_chains") ||
         d.function->hasAttr("ftlpu.stream_quarter_pairs") ||
         d.in.size()!=1 || !slots(d,0) || d.in[0].get("native_read_home"))return false;
      auto q=d.function->getAttrOfType<mlir::ArrayAttr>("ftlpu.row_chain_scratch");
      if(!q || q.size()!=6 || q[1]!=a[0])return false;
      const auto staged=llvm::cast<mlir::DictionaryAttr>(q[1]);
      for(Key key:{Key{i-2,-501},Key{i-1,-500},Key{i,-501}}) {
        auto it=cache.find(key);
        if(it==cache.end() || it->second!=staged || !last.count(key) || last.at(key)!=key.first)
          return false;
      }
      std::vector<mlir::DictionaryAttr> queues{rhs,d.in[0]};
      for(unsigned j=0;j<q.size();++j) {
        auto entry=llvm::cast<mlir::DictionaryAttr>(q[j]);
        if(!full(entry,j==1?rows/2:rows/4))return false;
        queues.push_back(entry);
      }
      for(unsigned j=0;j<queues.size();++j)
        for(unsigned k=0;k<j;++k)if(overlap(queues[j],queues[k]))return false;
      const I group=s.target.streams().mem_slices_per_register_group;
      if(group<=0)return false;
      for(I b=0;b<4;++b) {
        if(slices(queues[5])[b]/group==slices(rhs)[b]/group ||
           slices(queues[7])[b]/group==slices(staged)[b]/group)return false;
      }
      return true;
    };
    // When a four-head tail has kept every quarter, two consecutive
    // quarters can feed each of two independent add chains. The existing
    // seed and refinement must share the same high half. Keep all the
    // original scratch reservations so choosing this route never moves
    // another live value or invalidates a saved fallback.
    auto pairInsideWindow=[&]() {
      if(!n.preferPairedSeedWindow || i<6 || !d.residentComputeRegion ||
         d.activationWindow>=0 || d.opensActivationWindow ||
         d.function->hasAttr("ftlpu.reuse_row_chain_ports") ||
         !closesSplitWindow(planner,i-3))return false;
      auto &tail=planner.nodes[i-3];
      auto &page=planner.nodes[i-6];
      auto prev=d.function->getAttrOfType<mlir::IntegerAttr>("ftlpu.previous_row_chain_input");
      auto q=d.function->getAttrOfType<mlir::ArrayAttr>("ftlpu.row_chain_scratch");
      auto t=tail.function->getAttrOfType<mlir::ArrayAttr>("ftlpu.row_chain_scratch");
      if(!prev || prev.getInt()!=0 || !t || t.size()!=6 || !q || q.size()!=6 ||
         q[0]!=t[1] || q[2]!=t[3] || q[4]!=t[5] || q[1]!=a[0] ||
         tail.out.size()!=1 || !tail.function->hasAttr("ftlpu.keep_row_chain_output") ||
         !full(tail.out[0],2*rows) || page.out.size()!=1 || !page.out[0] ||
         d.pairedColumnReader!=(tail.pairedColumnReader^1))return false;
      auto input=d.in[0];
      if(input!=tail.out[0] &&
         input!=withPlanarRead(tail.out[0],ReadPlan{rows,2,0,rows,1,0,rows}))return false;
      const auto drain=slices(page.out[0]);
      if(drain.empty())return false;
      auto free=[&](mlir::DictionaryAttr home) {
        for(I id:slices(home))
          if(weightSlotSlices.count(id) || llvm::is_contained(drain,id))return false;
        return true;
      };
      if(!free(rhs) || !free(tail.out[0]))return false;
      for(unsigned k:{0u,1u,2u,4u})
        if(!free(llvm::cast<mlir::DictionaryAttr>(q[k])))return false;
      d.function->setAttr("ftlpu.row_chain_planes",s.b.getDenseI64ArrayAttr({4,4}));
      d.function->setAttr("ftlpu.row_chain_scratch",s.b.getArrayAttr({q[2],q[1]}));
      d.function->setAttr("ftlpu.row_chain_continuations",s.b.getArrayAttr({q[0],q[4]}));
      d.function->setAttr("ftlpu.stream_quarter_pairs",s.b.getUnitAttr());
      d.function->setAttr("ftlpu.keep_row_chain_output",s.b.getUnitAttr());
      d.activationWindow=i-6;
      return true;
    };
    if(useSeedAssembly()) {
      if(!pairInsideWindow())d.function->setAttr("ftlpu.split_seed_write",a[0]);
      seed.function->setAttr("ftlpu.split_seed_read",a[0]);
    }
    n.function->setAttr("ftlpu.split_peer_rhs",a[0]);
    if(auto it=cache.find({i,-520});it!=cache.end()) {
      auto low=it->second, high=cache.at({i,-521});
      std::set<I> used;
      for(auto p:ports)for(I id:slices(p))used.insert(id);
      for(auto p:{low,high}) {
        if(!full(p,rows/2) || !llvm::is_contained(n.workspaces,p))
          throw GraphSramAllocationFailure("invalid peer receive storage at "+n.name);
        for(I id:slices(p))
          if(!used.insert(id).second || weightSlotSlices.count(id) || dynamicPageSlices.count(id))
            throw GraphSramAllocationFailure("conflicting peer receive queue at "+n.name);
      }
      n.function->setAttr("ftlpu.peer_receive_halves",s.b.getArrayAttr({low,high}));
    }
    return true;
  }

  #include "GraphBindingPreparation.inc"
  #include "LoadedPanelPipeline.inc"
  #include "ColumnPageReduction.inc"
  #include "GraphProgramEmission.inc"

  void build(mlir::OwningOpRef<mlir::ModuleOp> *tensorOutput,mlir::func::FuncOp suppliedTensor) {
    if (tensorOutput) memoryPlan.beginRecording();
    auto bindings=prepareBindings(suppliedTensor);
    if (tensorOutput) { *tensorOutput=boundTensorGraph(); return; }
    if (suppliedTensor) {
      memoryPlan.finishReplay();
      bindPhysicalTensor(suppliedTensor);
    }
    emitProgram(std::move(bindings));
  }
};

// A frame node is an immutable ingress binding. Once all such inputs are
// bound, distinct spatial phases across frames are independent. Keep equal
// rotated weights resident until every frame has consumed that phase.
static void scheduleVideoGatherPhases(Planner &planner,std::vector<Tensor> &finals) {
  if (planner.nodes.empty() || llvm::any_of(planner.nodes,[](const Node &n) {
        return n.videoWeightPhase<0 && !(n.videoGather && n.videoGather->band<0);
      })) return;
  V order(planner.nodes.size());std::iota(order.begin(),order.end(),0);
  std::stable_sort(order.begin(),order.end(),[&](I a,I b) {
    return planner.nodes[a].videoWeightPhase<planner.nodes[b].videoWeightPhase;
  });
  applyGraphOrder(planner,finals,order);
}

// A capacity fallback schedules complete producer/consumer groups depth-first.
// Tensor views remain aliases; no transfers or FU instructions are synthesized.
static void scheduleAttentionConsumers(Planner &planner,std::vector<Tensor> &finals) {
  const I count=planner.nodes.size();
  const bool attention=llvm::any_of(planner.nodes,[](const Node &n){
    auto function=n.function;
    return function && !function.getOps<fc::kernel::AttentionCoreOp>().empty();
  });
  if(!attention || llvm::any_of(planner.nodes,[](const Node &n){return n.recurrent || n.ffn;}))return;
  V parent(count);std::iota(parent.begin(),parent.end(),0);
  std::function<I(I)> root=[&](I n)->I {return parent[n]==n?n:parent[n]=root(parent[n]);};
  const auto unite=[&](I a,I b){a=root(a);b=root(b);parent[std::max(a,b)]=std::min(a,b);};
  std::map<std::pair<I,I>,I> groups;
  std::map<std::tuple<I,I,V,I,I>,I> projectionRows;
  for(I i=0;i<count;++i) {
    const auto &n=planner.nodes[i];
    // Finish every M tile of an immutable projection page together. Otherwise
    // a row-major consumer requests only M0 of every head group and pins all
    // full-sequence context producers until it eventually requests M32.
    if(n.projectionPageFamily>=0 && n.inputs.size()==2 && n.inputs[1].external()) {
      const auto &w=n.inputs[1];
      // Only tie M tiles that actually retain a common producer output.
      // Independent producer tiles can flow into projection immediately;
      // grouping them by weight alone would pin the whole attention tensor.
      std::set<std::pair<I,I>> sources;
      for(const auto& ref:n.inputs[0].refs)if(ref.node>=0)sources.emplace(ref.node,ref.output);
      for(auto [producer,output]:sources) {
        auto [it,added]=projectionRows.emplace(std::make_tuple(w.constant,w.sourceOffset,w.shape,producer,output),i);
        if(!added)unite(i,it->second);
      }
    }
    for(auto [kind,id]:{std::pair<I,I>{0,n.parallel},{1,n.pointwiseGroup},{2,n.projectionConvGroup}})
      if(id>=0){auto [it,added]=groups.emplace(std::make_pair(kind,id),i);if(!added)unite(i,it->second);}
    if(n.projectionSolvePeer>=0)unite(i,n.projectionSolvePeer);
  }
  std::map<I,V> members;for(I i=0;i<count;++i)members[root(i)].push_back(i);
  std::map<I,std::set<I>> dependencies;
  for(I i=0;i<count;++i) {
    const auto add=[&](const Tensor &t){for(const auto &r:t.refs)if(r.node>=0 && root(r.node)!=root(i))dependencies[root(i)].insert(root(r.node));};
    for(const auto &t:planner.nodes[i].inputs)add(t);
    if(planner.nodes[i].materializedView)add(*planner.nodes[i].materializedView);
  }
  V order,state(count,0);
  std::function<void(I)> visit=[&](I group){
    if(state[group]==2)return;
    if(state[group]==1)throw std::runtime_error("cyclic attention scheduling group");
    state[group]=1;for(I dep:dependencies[group])visit(dep);
    for(I n:members[group])order.push_back(n);state[group]=2;
  };
  for(const auto &t:finals)for(const auto &r:t.refs)if(r.node>=0)visit(root(r.node));
  for(I i=0;i<count;++i)visit(root(i));
  applyGraphOrder(planner,finals,order);
  if(std::getenv("FTLPU_GRAPH_PROGRESS"))llvm::errs()<<"graph: consumer-first attention order applied to "<<count<<" nodes\n";
}

static mlir::OwningOpRef<mlir::ModuleOp> finishSchedule(
    Linker &linker, const GraphPolicy &policy, const PlacementFeedback &feedback,
    bool hasNormHandoffs, I ffnCount, I deltaCount, bool boundTensor) {
  auto &context=linker.s.context;
  const auto &directory=linker.directory;
  if(linker.usedProjectionBands || !linker.terminalBands.empty() || policy.tightFitMemory || linker.placedIndependentOutputRows || hasNormHandoffs) {
    // A capacity fit is only a candidate: native emitters may impose further
    // exact-cycle queue constraints. Validate before accepting the restart;
    // failure resumes the bounded shape/overlap fallbacks from the original
    // SSA, with no address edits or post-hoc instruction splitting.
    mlir::PassManager verifier(&context);
    verifier.enableVerifier(false);
    verifier.addNestedPass<mlir::func::FuncOp>(fc::create_verify_schedule_pass());
    if(mlir::failed(verifier.run(*linker.s.module))) {
      if(linker.usedProjectionBands && !boundTensor)
        throw ProjectionBandRetry("projection bands failed schedule verification",linker.usedFirstAddBands);
      if(!linker.terminalBands.empty() && !boundTensor)
        throw TerminalBandRetry("terminal output bands failed schedule verification");
      if(hasNormHandoffs)throw NormalizationHandoffRetry("partitioned normalization failed exact-cycle schedule verification");
      if(linker.placedIndependentOutputRows)
        throw GraphOutputPlacementRetry("independent output placement failed exact-cycle schedule verification");
      throw GraphSramAllocationFailure("tight-fit placement failed exact-cycle schedule verification");
    }
  }
  (*linker.s.module)->setAttr("ftlpu.decoder_graph_matcher",mlir::StringAttr::get(&context,"shared"));
  std::ofstream(directory/"lowering_path.json") << "{\"entry\":\"kernel\",\"graph_matcher\":\"match_decoder_graph\",\"ffn_subgraphs\":"
      << ffnCount << ",\"deltanet_subgraphs\":" << deltaCount
      << ",\"shared_native_rhs_reuses\":" << feedback.nativeRhsReuses
      << ",\"projection_conv_sram_fallback\":" << (policy.allowConvOverlap?"false":"true")
      << ",\"projection_vector_fallback\":" << (policy.allowVectorOverlap?"false":"true")
      << ",\"projection_vector_fallback_reason\":" << std::quoted(policy.vectorFallbackReason)
      << ",\"scaled_matvec_head_limit\":" << policy.scaledMatvecHeadLimit
      << ",\"tight_fit_memory\":" << (policy.tightFitMemory?"true":"false")
      << ",\"weight_page_rows\":" << feedback.effectiveWeightPageRows
      << ",\"weight_page_capacity_fallback\":" << (policy.weightPageRowLimit>0?"true":"false")
      << ",\"memory_planning\":\"whole_graph_tensor_before_schedule\"}\n";
  return std::move(linker.s.module);
}

// Own the placement proof, including private scratch, lifetimes, routes
// and external payloads. Linker borrows Planner, so destroy it first.
class PlacedGraph final : public fc::PreparedSchedule {
  std::unique_ptr<Planner> graph;
  std::unique_ptr<Linker> linker;
  Linker::PreparedBindings bindings;
  GraphPolicy policy;
  PlacementFeedback feedback;
  bool hasNormHandoffs;
  I ffnCount,deltaCount;
public:
  PlacedGraph(std::unique_ptr<Planner> graph, std::unique_ptr<Linker> linker,
              Linker::PreparedBindings bindings, const GraphPolicy &policy,
              const PlacementFeedback &feedback, bool norm, I ffn, I delta)
      : graph(std::move(graph)), linker(std::move(linker)), bindings(std::move(bindings)),
        policy(policy), feedback(feedback), hasNormHandoffs(norm), ffnCount(ffn), deltaCount(delta) {}

  mlir::OwningOpRef<mlir::ModuleOp> emit(mlir::func::FuncOp tensor) override {
    if (!linker) throw std::runtime_error("connected Tensor already scheduled");
    auto placed=std::move(linker);
    placed->bindPhysicalTensor(tensor);
    placed->emitProgram(std::move(bindings));
    return finishSchedule(*placed,policy,feedback,hasNormHandoffs,ffnCount,deltaCount,true);
  }
};

mlir::OwningOpRef<mlir::ModuleOp> linkConnectedGraph(
    std::unique_ptr<Planner> graph, std::vector<Tensor> finals, const GraphStage &stage,
    const GraphPolicy &policy, const PlacementChoices &placement,
    PlacementFeedback &feedback, bool hasNormHandoffs, I ffnCount, I deltaCount) {
  auto &planner=*graph;
  auto [module,directory,planOnlyOutput,suppliedPlan,tensorOnly,boundTensor,prepared]=stage;
  if (!suppliedPlan) {
    scheduleVideoGatherPhases(planner,finals);
    if(!policy.tightFitMemory)schedulePairedWindowLookahead(planner,finals);
    if(policy.tightFitMemory)scheduleAttentionConsumers(planner,finals);
  }
  feedback.usedPageFirst = planner.canRetryRowFirst();
  if (suppliedPlan && planner.nextNativeRegion!=planner.savedNativeRegions.size())
    throw std::runtime_error("saved Plan contains unused native tile decisions");
  auto owner=std::make_unique<Linker>(planner,std::move(finals),directory,policy.tightFitMemory,planOnlyOutput,suppliedPlan);
  auto &linker=*owner;
  if (!suppliedPlan) return std::move(linker.exportedPlan);
  feedback.plannedConvOverlap=llvm::any_of(planner.nodes,[](const Node& node){
    return node.projectionConvGroup>=0 && !node.projectionVectorMember;
  });
  feedback.plannedVectorOverlap=llvm::any_of(planner.nodes,[](const Node& node){return node.projectionVectorMember || splitPrefixSlot(node);});
  linker.tryIndependentOutputRows=policy.useIndependentOutputRows;
  linker.rowMode=placement.rowMode;
  linker.tryFirstAddBands=placement.tryFirstAddBands;
  linker.tryProjectionBands=placement.tryProjectionBands;
  linker.tryTerminalBands=placement.tryTerminalBands;
  try {
    mlir::OwningOpRef<mlir::ModuleOp> tensor;
    if (prepared) {
      if (!tensorOnly || boundTensor || *prepared)
        throw std::runtime_error("invalid connected Tensor stage transition");
      linker.memoryPlan.beginRecording();
      auto bindings=linker.prepareBindings({});
      tensor=linker.boundTensorGraph();
      *prepared=std::make_unique<PlacedGraph>(std::move(graph),std::move(owner),
          std::move(bindings),policy,feedback,hasNormHandoffs,ffnCount,deltaCount);
      return tensor;
    }
    linker.build(tensorOnly ? &tensor : nullptr,boundTensor);
    if (tensorOnly) return tensor;
  } catch(const GraphSramAllocationFailure &error) {
    if(linker.usedProjectionBands) {
      if(boundTensor)throw;
      throw ProjectionBandRetry(error.what(),linker.usedFirstAddBands);
    }
    if(!linker.terminalBands.empty()) {
      if(boundTensor)throw;
      throw TerminalBandRetry(error.what());
    }
    if(!boundTensor && planner.allowIndependentTails &&
       llvm::any_of(planner.nodes,[](const Node &n){return n.independentActivationSides;}))
      throw IndependentTailRetry(error.what());
    if(linker.reservedDelayedRows) {
      // Retry only reservations this attempt actually made. A physical
      // Tensor which records halves must never be rebound without them.
      if(!linker.boundHalfReaders.empty()) {
        if(boundTensor)throw;
        throw DelayedRowPlacementRetry(error.what(),DelayedRowMode::Whole);
      }
      throw DelayedRowPlacementRetry(error.what(),DelayedRowMode::None);
    }
    if(hasNormHandoffs)throw NormalizationHandoffRetry(error.what());
    if(llvm::any_of(planner.nodes,[](const Node &n){return n.pairedPageSum;}))
      throw GraphPairedSumRetry(error.what());
    // A paired native read can require two producer ICUs and all the
    // scratch queues at once. Retry from SSA with ordinary gathers;
    // a strict Plan replay instead reports the unsatisfied constraint.
    if (policy.pageSumPlacement!=PageSumPlacement::Independent &&
        (!linker.pageSumReads.empty() || !linker.localSumRhs.empty()))
      throw GraphLocalRowSumRetry(error.what());
    if(linker.placedIndependentOutputRows)throw GraphOutputPlacementRetry(error.what());
    throw;
  }
  return finishSchedule(linker,policy,feedback,hasNormHandoffs,ffnCount,deltaCount,bool(boundTensor));
}
} // namespace ftlpu::connected
