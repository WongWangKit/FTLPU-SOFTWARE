// Logical BF16 word handoffs. Construct this table once after the graph is
// ordered, before choosing weight slots, allocating SRAM or binding inputs.
struct PlanarHandoff {
  Key source;
  ReadPlan view;
};

// A vector port requiring mirrored words must gather an alternating
// hemisphere result, including a BF16 drain from the final MXM K page.
bool needsPairedWordGather(const Node &consumer,I operand) const {
  const auto &v=consumer.inputs[operand];
  if(v.external() || v.dtype!="bf16" || v.refs.empty() || !consumer.module ||
      operand>=I(consumer.in.size()) || !consumer.in[operand] ||
      text(consumer.in[operand],"kind")!="fp16_pair_planar" ||
      operand>=I(consumer.inputSlots.size()) || consumer.inputSlots[operand].empty() ||
      !llvm::all_of(consumer.inputSlots[operand],[](const auto &slot) {
        return llvm::isa<fc::kernel::VectorAluOp>(slot.op);
      }))return false;
  const auto sources=v.refs.producers();
  return llvm::any_of(sources,[&](Key source) {
    if (source.first<0) return false;
    const auto &writer=planner.nodes[source.first];
    return writer.pairedPageSum ||
        (source.second>=0 && source.second<I(writer.out.size()) && writer.out[source.second] &&
         text(writer.out[source.second],"kind")=="fp16_hemisphere_pair_planar");
  });
}

// Packed FP32 vector chains address four byte planes per word. A captured
// operand is read before the chain issues, so it can share a producer with
// an operand that streams during issue.
bool packedFp32Reader(const Node &consumer,I i,bool includeSingleRow=false) const {
  const auto &v=consumer.inputs[i];
  const I word=s.target.memory().bytes_per_word;
  if (v.dtype!="f32" || v.shape.size()!=2 || v.shape[0]<(includeSingleRow ? 1 : 2) || v.shape[1]!=word ||
      v.refs.empty() || !consumer.module || !acceptsPackedVectorPort(consumer,i) ||
      text(consumer.in[i],"kind")!="fp32_quad_planar" || text(consumer.in[i],"hemisphere")!="both")
    return false;
  const auto r=v.refs.front();
  const auto &src=planner.nodes[r.node];
  if (!src.module || !src.function->hasAttr("ftlpu.vector_bf16_spill") ||
      src.function->hasAttr("ftlpu.vector_native_partition_outputs") ||
      src.function->hasAttr("ftlpu.vector_token_partition") || !src.out[r.output] ||
      !llvm::isa_and_nonnull<fc::kernel::VectorAluOp>(src.outputSlots[r.output].op)) return false;
  const auto p=src.out[r.output];
  return src.outputs[r.output].shape.size()==2 && src.outputs[r.output].shape[1]==word &&
      text(p,"kind")=="fp32_quad_planar" && text(p,"hemisphere")=="both" &&
      wordPlaneCount(p)==4 && !p.get("storage_shape") && !p.get("storage_offset") && !p.get("planar_read");
}

bool acceptsPackedVectorPort(const Node &n,I i) const {
  return n.function->hasAttr("ftlpu.vector_bf16_spill") && n.function->hasAttr("ftlpu.vector_independent_ports") &&
      !n.function->hasAttr("ftlpu.vector_token_partition") && !n.inputSlots[i].empty() &&
      llvm::all_of(n.inputSlots[i],[](const auto &slot){return llvm::isa<fc::kernel::VectorAluOp>(slot.op);});
}

bool oppositeProductArms(const Node &n,I i,I j) const {
  // The first two operands stream from East, the remaining operands
  // from West. The emitter requires every input to be mirrored.
  return planner.fuseColumnProducts && (n.inputs.size()==4 || n.inputs.size()==3) && i>=0 && i<I(n.inputs.size()) && j>=0 && j<I(n.inputs.size()) &&
      n.function && n.function->hasAttrOfType<mlir::UnitAttr>("ftlpu.column_products") &&
      (i<2)!=(j<2);
}
bool separatePlanarPorts(const Node &n,I i,I j) const {
  if(oppositeProductArms(n,i,j))return false;
  const auto captured=n.function->getAttrOfType<mlir::ArrayAttr>("ftlpu.vector_capture_arguments");
  return fc::plan::readsConcurrently(captured,i,j);
}

// Include external arguments, but not inputs already captured by the reader.
// The same peers constrain affine, contiguous and serial word transfers.
V concurrentReadPorts(const Node &node,I input) const {
  V peers;
  for (I j=0;j<I(node.inputs.size());++j)
    if (separatePlanarPorts(node,input,j)) peers.push_back(j);
  return peers;
}

bool sameStreamingFp32Source(const Node &node,I i) const {
  // A one-row view still occupies its producer's MEM port when it is
  // streamed concurrently. Captured operands are excluded by the port test.
  if (!packedFp32Reader(node,i,true)) return false;
  const auto first=node.inputs[i].refs.front();
  if (node.inputs[i].refs.producers().size()!=1) return false;
  for (I j=0;j<i;++j) {
    if (!separatePlanarPorts(node,i,j) || !packedFp32Reader(node,j,true)) continue;
    const auto &v=node.inputs[j];
    if (v.refs.front().node==first.node && v.refs.front().output==first.output && v.refs.producers().size()==1)
      return true;
  }
  return false;
}

// A saved, in-bounds affine view can still describe the wrong tensor (for
// example, it could swap RoPE's two halves). Verify the logical Kernel
// references before allowing it to drive physical addressing.
void bindSymbolicWordRead(fc::plan::PlanHandoffOp edge,Key source,Key port,ReadPlan view) {
  const auto &[n,i]=port;
  if (n<0 || n>=I(planner.nodes.size()) || i<0 || i>=I(planner.nodes[n].inputs.size()) ||
      planner.nodes[n].name!=edge.getConsumer() || source.first<0 || source.first>=n ||
      source.second<0 || source.second>=I(planner.nodes[source.first].outputs.size()))
    throw std::runtime_error("Plan word read names a stale producer or consumer port");
  const auto &node=planner.nodes[n];
  const auto &input=node.inputs[i];
  const auto &producer=planner.nodes[source.first];
  const auto &result=producer.outputs[source.second];
  auto owner=edge.getBuffer().getDefiningOp<fc::plan::PlanBufferOp>();
  const I lanes=s.target.memory().bytes_per_word;
  if (owner.getProducer()!=producer.name || owner.getBuffer().getType()!=type(&s.context,result) ||
      (input.dtype!="bf16" && !packedFp32Reader(node,i)) || result.dtype!=input.dtype || input.shape.size()!=2 || result.shape.size()!=2 ||
      (!acceptsPlanarRead(node,i) && !packedFp32Reader(node,i)) || sameStreamingFp32Source(node,i) || needsPairedWordGather(node,i) || input.refs.empty() || input.shape[1]!=lanes ||
      view.rows!=input.shape[0] || view.columns!=1)
    throw std::runtime_error("Plan word read is incompatible with the Kernel operand "+node.name);
  const I words=result.shape[0]*((result.shape[1]+lanes-1)/lanes);
  std::string reason;
  if (input.refs.front().node!=source.first || input.refs.front().output!=source.second ||
      !planarReadForRefs(input,lanes,words,std::nullopt,reason,&view))
    throw std::runtime_error("Plan word read changes the Kernel word mapping at "+node.name+
                             " operand "+std::to_string(i)+": "+reason);
  if (!planarHandoffs.emplace(port,PlanarHandoff{source,view}).second)
    throw std::runtime_error("duplicate Plan word read at "+node.name);
  const auto independent=edge.getPorts().getAs<mlir::ArrayAttr>("distinct_from_inputs");
  if (!independent) throw std::runtime_error("Plan word read is missing its independent port contract");
  const auto peers=concurrentReadPorts(node,i);
  std::set<I> actual,required(peers.begin(),peers.end());
  for (auto item:independent) {
    auto index=llvm::dyn_cast<mlir::IntegerAttr>(item);
    if (!index || !required.count(index.getInt()) || !actual.insert(index.getInt()).second)
      throw std::runtime_error("invalid independent port for Plan word read at "+node.name);
    competingReadPorts[source].insert({n,index.getInt()});
  }
  if (actual!=required)
    throw std::runtime_error("Plan omits an independent read port at "+node.name);
}
std::map<Key,PlanarHandoff> planarHandoffs; // (consumer, operand)
std::set<Key> sharedPlanarResults;
// Keep consumer ports, including external arguments and materialized views.
// Their execution queues can differ from the homes of their producers.
std::map<Key,std::set<Key>> competingReadPorts;
std::map<Key,std::string> peerFallbacks;
std::map<Key,std::string> peerAlternatives;
bool consumingSavedPlan=false;

// The failed allocation has committed no address. Apply the alternative that
// Kernel → Plan declared for this result before asking for a single-side home.
bool selectPeerFallback(Key source) {
  const auto alt=peerAlternatives.find(source);
  if (alt==peerAlternatives.end() || alt->second!="local_read_peer_staging") return false;
  if (consumingSavedPlan)
    throw GraphSramAllocationFailure("Plan requires replanning: producer "+planner.nodes[source.first].name+
      " needs both hemispheres with free MEM rows and independent reader queues; alternative=local_read_peer_staging");
  sharedPlanarResults.erase(source);
  peerFallbacks[source]="no_legal_mirrored_allocation";
  return true;
}

void planPlanarHandoffs() {
  const I word=s.target.memory().bytes_per_word;
  for (I ni=0;ni<I(planner.nodes.size());++ni) {
    const auto &consumer=planner.nodes[ni];
    if (!consumer.module) continue;
    llvm::SmallVector<fc::kernel::VectorAluOp> ops;
    auto function=consumer.function;
    function.walk([&](fc::kernel::VectorAluOp op){ops.push_back(op);});
    fc::plan::recordVectorCaptureArguments(function,ops);
    for (I i=0;i<I(consumer.inputs.size());++i) {
      const auto &value=consumer.inputs[i];
      if (value.shape.size()!=2 || value.shape[1]!=word || value.refs.empty()) continue;
      if (value.dtype=="f32") {
        if (!packedFp32Reader(consumer,i) || sameStreamingFp32Source(consumer,i) ||
            !tilePortContract(ni,i).empty()) continue;
      } else if (value.dtype!="bf16" || !acceptsPlanarRead(consumer,i) || needsPairedWordGather(consumer,i) ||
                 tilePortContract(ni,i)=="gather_partitioned_vector") continue;
      const auto ref=value.refs.front();
      if (ref.node<0) continue;
      const Key source{ref.node,ref.output};
      const auto &result=planner.nodes[ref.node].outputs[ref.output];
      if (result.dtype!=value.dtype || result.shape.size()!=2) continue;
      // A biased projection drains to a single side. The other
      // operand and the result also need their own queues. An affine row
      // map cannot by itself promise an in-place port on both sides.
      if (planner.shortBiasedAttention && value.dtype=="bf16" &&
          value.shape[0]>0 && value.shape[0]<word && result.shape==value.shape &&
          planner.nodes[ref.node].projectionBias && consumer.parallel<0 &&
          consumer.pairedColumnReader<0 && consumer.inputs.size()==2 &&
          consumer.inputs[1-i].dtype=="bf16" &&
          ((i==0 && consumer.inputs[1].shape==V{1,word}) ||
           (i==1 && consumer.inputs[0].shape==value.shape)) &&
          consumer.outputs.size()==1 && consumer.outputs[0].dtype=="f32" &&
          ops.size()==1 && ops.front().getKind()=="multiply" &&
          !ops.front().getUseImmediate() && !ops.front().getReduce() &&
          tilePortContract(ni,i)=="gather_serial_vector_operand")
        continue;
      // A direct FIFO capture pins the physical layout of its producer.
      // A second reader may have an affine logical view, but replacing the
      // shared BF16 drain with allocator-selected planar_words loses the
      // mirrored FIFO contract. Use the ordinary element-run path, which
      // can still select direct contiguous reads or an explicit gather.
      if (value.dtype=="bf16") {
        const auto readers=tileReaders.find(source);
        if (readers!=tileReaders.end() && llvm::any_of(readers->second,[&](Key port) {
              return port.second==0 && planner.nodes[port.first].gatheredFifo;
            })) {
          if (fixedNativeDrain(source) &&
              fixedDrainLayout(source)==std::make_pair(std::string("fp16_pair_planar"),std::string("both")))
            continue;
          // A mirrored one-word ingress already supplies the same two
          // planes. Keep the row contract for its direct FIFO reader.
          auto ingress=symbolicIngress(source);
          if (ingress && field(ingress,"word_groups")==1 &&
              text(ingress,"layout")=="fp16_pair_planar" && text(ingress,"hemisphere")=="both" &&
              llvm::any_of(readers->second,[&](Key port) {
                const auto &n=planner.nodes[port.first];
                return port.second==0 && n.gatheredFifo && fifoReadSide(n.inputs[0])>=0;
              })) continue;
        }
      }
      const I words=result.shape[0]*((result.shape[1]+word-1)/word);
      std::string reason;
      if (auto view=planarReadForRefs(value,word,words,std::nullopt,reason)) {
        planarHandoffs.emplace(Key{ni,i},PlanarHandoff{source,*view});
      }
    }
  }
}

// Apply the planned port-separation requirement as each producer gets a
// home. Unknown addresses remain subject to the consumer's final queue check.
std::vector<mlir::DictionaryAttr> sharedReadExclusions(
    Key source,std::vector<mlir::DictionaryAttr> busy) const {
  auto add=[&](mlir::DictionaryAttr p) {
    if (p && !llvm::is_contained(busy,p)) busy.push_back(p);
  };
  if (auto peers=directReadQueuePeers.find(source); peers!=directReadQueuePeers.end())
    for (Key peer:peers->second)
      if (auto bound=cache.find(peer); bound!=cache.end()) add(bound->second);
  auto it=competingReadPorts.find(source);
  if (it!=competingReadPorts.end()) for (auto port:it->second) {
    auto direct=planarHandoffs.find(port);
    if (direct!=planarHandoffs.end()) {
      auto home=cache.find(direct->second.source);
      if (home!=cache.end() && direct->second.source!=source) add(home->second);
    } else {
      const auto &consumer=planner.nodes[port.first];
      auto ingress=externalVectorHomes.find(port);
      add(ingress!=externalVectorHomes.end() ? ingress->second : consumer.in.at(port.second));
      for (auto producer:consumer.inputs[port.second].refs.producers()) {
        auto home=cache.find(producer);
        if (home!=cache.end() && producer!=source) add(home->second);
      }
    }
  }
  return busy;
}

// C2C may place the external coefficient after the shared word has already
// been placed. Apply the same saved port constraint from the other endpoint.
void reserveReaderSources(Key port,std::vector<mlir::DictionaryAttr> &busy) const {
  const auto &consumer=planner.nodes[port.first];
  for (I i=0;i<I(consumer.inputs.size());++i) {
    auto direct=planarHandoffs.find({port.first,i});
    if (direct==planarHandoffs.end()) continue;
    const auto source=direct->second.source;
    auto peers=competingReadPorts.find(source);
    if (peers==competingReadPorts.end() || !peers->second.count(port)) continue;
    auto home=cache.find(source);
    if (home!=cache.end() && !llvm::is_contained(busy,home->second)) busy.push_back(home->second);
  }
}

std::optional<ReadPlan> bindPlannedRead(I consumer,I operand,mlir::DictionaryAttr home,
                                       std::string &reason,bool localPort) {
  const auto &value=planner.nodes[consumer].inputs[operand];
  const auto it=planarHandoffs.find({consumer,operand});
  if (it!=planarHandoffs.end() && text(home,"kind")=="fp16_pair_planar" &&
      wordPlaneCount(home)==2 && (localPort || text(home,"hemisphere")=="both") &&
      field(home,"address_stride")==1 && !field(home,"bank_tile_rows") &&
      !home.get("dense_attention_role") && !home.get("storage_shape") &&
      !home.get("storage_offset") && !home.get("planar_read")) {
    const auto [node,output]=it->second.source;
    const auto &shape=planner.nodes[node].outputs[output].shape;
    const I word=s.target.memory().bytes_per_word;
    if (field(home,"instruction_count")>=shape[0]*((shape[1]+word-1)/word))
      return it->second.view;
  }
  // Existing native storage can itself be an address view. Compose its
  // addressing and validate it before letting a consumer use that home.
  return analyzePlanarView(value,home,reason,localPort);
}

llvm::json::Array reportPlanarHandoffs() const {
  llvm::json::Array result;
  for (const auto &[input,handoff]:planarHandoffs) {
    const auto &[ni,i]=input;
    const auto &node=planner.nodes[ni];
    const auto &view=handoff.view;
    J entry{{"producer",planner.nodes[handoff.source.first].name},{"output",handoff.source.second},
        {"consumer",node.name},{"input",i},{"planned_before_allocation",true},
        {"requested",peerAlternatives.count(handoff.source)?"shared_peer":"native_planar_read"},
        {"relative_base",view.offset},{"row_chunk",view.rowChunk},{"row_stride",view.rowStride},
        {"group_stride",view.groupStride},{"column_stride",view.columnStride}};
    if (auto it=peerFallbacks.find(handoff.source);it!=peerFallbacks.end()) {
      entry["producer_fallback"]=it->second;
      if (auto alt=peerAlternatives.find(handoff.source);alt!=peerAlternatives.end())
        entry["selected_alternative"]=alt->second;
    }
    entry["realized"]="native_binding";
    for (const auto &decision:node.accessPlans) if (auto *a=decision.getAsObject()) {
      if (a->getInteger("input")!=i) continue;
      if (auto d=a->getString("decision")) entry["realized"]=d->str();
      if (auto r=a->getString("reason")) entry["reason"]=r->str();
    }
    if (consumingSavedPlan) {
      const auto actual=entry.getString("realized");
      if (actual=="materialize" || actual=="materialize_or_legacy")
        throw GraphSramAllocationFailure("Plan requires replanning: unresolved physical direct_read from "+
            planner.nodes[handoff.source.first].name+" to "+node.name+" operand "+std::to_string(i)+
            " could not use its physical word view: "+entry.getString("reason").value_or("MEM port or layout conflict").str());
    }
    result.push_back(std::move(entry));
  }
  return result;
}

#include "SymbolicGraphHandoffs.inc"
