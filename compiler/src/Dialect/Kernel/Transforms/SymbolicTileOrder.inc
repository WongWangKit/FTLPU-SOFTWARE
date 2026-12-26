// Each partition provides half the query rows to each hemisphere. A
// footprint larger than both banks of one slice pair puts pressure on
// the queues normally used to overlap the score and context drains.
static bool spreadQueryIngress(const PhysicalGraph &p) {
  const auto &mem=p.target.memory();
  I words=0;
  for(const auto &n:p.nodes)if(n.partitionQueryIngress && !n.inputs.empty()) {
    words+=n.inputs.front().size()/(2*mem.bytes_per_word);
    if(words>mem.sram_depth_rows*mem.banks_per_slice)return true;
  }
  return false;
}

// A wide multi-row projection can pin more FP32 output than a bank
// across both hemispheres. Bring each bias behind the last row of its
// column page. Leave the matrix tiles and FP32-to-BF16 boundaries intact.
static void orderStripedBiasPages(Planner &p,std::vector<Tensor> &outputs) {
  if(!p.stripedBiasedAttention)return;
  auto &nodes=p.nodes;
  const auto &mem=p.target.memory();
  const I bankBytes=mem.hemispheres*mem.slices_per_hemisphere*
                    mem.words_per_bank*mem.bytes_per_word;
  V order(nodes.size());
  std::iota(order.begin(),order.end(),0);
  bool changed=false;
  for(I table=1;table+1<I(nodes.size());++table) {
    const auto &bias=nodes[table];
    if(!nodes[table+1].projectionBias || !bias.mirroredJoin || bias.module ||
       bias.inputs.size()!=1 || !bias.inputs.front().external() ||
       bias.inputs.front().dtype!="f32" || bias.deviceTaskDrain)continue;
    I end=table+1, first=table, bytes=0;
    V sequence{table};
    std::set<I> pages;
    bool ok=true;
    while(end<I(nodes.size()) && nodes[end].projectionBias) {
      const auto &n=nodes[end];
      if(n.deviceTaskDrain || n.parallel>=0 || n.inputs.size()!=2 ||
         n.inputs[1].refs.producers()!=std::vector<Key>{{table,0}}) {ok=false;break;}
      // The same physical accumulator can straddle two logical
      // token bands. Keep all of its reads in the same column page.
      std::set<Key> sources;
      I after=end;
      while(after<I(nodes.size()) && nodes[after].projectionBias &&
            nodes[after].biasWordOffset==n.biasWordOffset) {
        const auto &piece=nodes[after];
        if(piece.deviceTaskDrain || piece.parallel>=0 || piece.inputs.size()!=2 ||
           piece.inputs[1].refs.producers()!=std::vector<Key>{{table,0}}) {ok=false;break;}
        for(auto key:piece.inputs[0].refs.producers())sources.insert(key);
        ++after;
      }
      if(!ok || sources.size()<2) {ok=false;break;}
      for(auto [id,slot]:sources) {
        if(id<0 || id>=table || slot || !pages.insert(id).second) {ok=false;break;}
        const auto &v=nodes[id];
        if(v.projectionPageFamily<0 || v.projectionWeightGroup>=0 ||
           v.deviceTaskDrain || v.parallel>=0 || v.recurrent ||
           v.inputs.size()!=2 || !v.inputs[1].external() ||
           v.inputs[1].dtype!="i8" || v.outputs.size()!=1 ||
           v.outputs[0].dtype!="f32" ||
           (v.function && v.function->hasAttr("ftlpu.imem_drain_after"))) {
          ok=false;break;
        }
        first=std::min(first,id);
        bytes+=4*v.outputs[0].size();
        sequence.push_back(id);
      }
      if(!ok)break;
      while(end<after)sequence.push_back(end++);
    }
    if(!ok || bytes<=bankBytes || I(pages.size())!=table-first ||
       I(sequence.size())!=end-first)continue;
    // A closed rectangle may read only pre-existing activations. In
    // particular, do not permute slices of a split K reduction.
    for(I i:pages) {
      const auto &n=nodes[i];
      for(auto key:n.inputs[0].refs.producers())if(key.first>=first)ok=false;
      if(!pages.count(n.projectionPageFamily))ok=false;
      auto function=n.function;
      if(function)for(auto op:function.getOps<fc::tensor::ProjectionTaskOp>())
        if(op.getConfig().get("acc_reduction"))ok=false;
    }
    if(!ok)continue;
    std::copy(sequence.begin(),sequence.end(),order.begin()+first);
    changed=true;
    table=end-1;
  }
  if(changed)applyGraphOrder(p,outputs,order);
}

// Move one independent group of score contractions into the preceding
// window's reduction. Only do this within an image, never across a drain.
// Kernel -> Plan saves this permutation. Replay uses restoreTileOrder.
static void schedulePairedWindowLookahead(Planner &p,std::vector<Tensor> &outputs) {
  auto enabled=p.policies.getAs<mlir::BoolAttr>("ftlpu.vxm_output_each");
  auto overlap=p.policies.getAs<mlir::BoolAttr>("ftlpu.graph_schedule_overlap");
  const I w=p.target.memory().bytes_per_word;
  if(!enabled || !enabled.getValue() || (overlap && !overlap.getValue()) ||
     !p.policies.get("ftlpu.vxm_rne_boundaries") || w!=32 ||
     p.target.memory().slices_per_hemisphere<48 || p.target.throughput().vxm_alus!=16 ||
     !p.target.supports_mxm_weight_activation_overlap())return;
  auto &nodes=p.nodes;
  if(llvm::none_of(nodes,[](const Node &n){return n.partitionQueryIngress;}))return;
  std::map<Key,std::vector<Key>> readers;
  std::set<Key> visible;
  for(I i=0;i<I(nodes.size());++i)
    for(auto [port,x]:llvm::enumerate(nodes[i].inputs))
      for(auto src:x.refs.producers())readers[src].emplace_back(i,I(port));
  for(const auto &v:outputs)for(auto src:v.refs.producers())visible.insert(src);
  V order(nodes.size());std::iota(order.begin(),order.end(),0);
  const bool includeTranspose=spreadQueryIngress(p);
  bool changed=false;
  std::optional<fc::plan::PairedWindow> last;
  for(I n=0;n<I(nodes.size());++n) {
    auto window=fc::plan::analyzePairedWindow(nodes,readers,visible,n,w);
    if(!window)continue;
    auto prior=std::exchange(last,window);
    if(!prior || window->scores.size()!=4 || prior->scores.size()!=4 ||
       prior->sum!=prior->shifted+1)continue;
    // The first head group of a new request pair has a fresh KV gather
    // for each stripe. Subsequent heads reuse those gathers in place.
    const I start=n-2*I(window->scores.size()), insertion=prior->sum;
    if(start<=prior->transpose || insertion>=start)continue;
    bool ready=true;
    for(I i=insertion;i<n && ready;++i) {
      auto &op=nodes[i];
      if(op.parallel>=0 || op.recurrent || op.deviceTaskDrain ||
         (op.function && op.function->hasAttr("ftlpu.imem_drain_after")))ready=false;
      if(i<start)continue;
      const auto independent=[&](const Tensor &t) {
        for(auto key:t.refs.producers())
          if(key.first>=insertion && (key.first<start || key.first>=i))return false;
        return true;
      };
      if(!llvm::all_of(op.inputs,independent) ||
         (op.materializedView && !independent(*op.materializedView)))ready=false;
    }
    for(I i=0;i<I(window->scores.size()) && ready;++i) {
      const I gather=start+2*i;
      auto &kv=nodes[gather],&score=nodes[gather+1];
      if(window->scores[i]!=Key{gather+1,0} || !kv.mirroredJoin || !kv.pairedMatrixRows ||
         score.inputs.size()!=2 || score.inputs[0].refs.empty() ||
         score.inputs[0].refs.front().node!=gather || score.inputs[0].shape.size()!=2 ||
         score.inputs[0].shape[0]!=2*w || score.inputs[0].shape[1]%w ||
         score.inputs[1].refs.empty() || score.inputs[1].refs.front().node<0 ||
         !nodes.at(score.inputs[1].refs.front().node).partitionQueryIngress)ready=false;
    }
    if(!ready)continue;
    // Move the next scale, reductions and V gathers ahead of the
    // preceding terminal context multiply when all their inputs are
    // already available. The former and latter can then overlap PV
    // without extending a live range across an image boundary.
    const I terminal=start-1;
    bool pipeline=terminal>prior->transpose && window->cast<I(nodes.size()) &&
                  window->transpose>window->cast && nodes[terminal].inputs.size()==2 &&
                  nodes[terminal].outputs.size()==1 && visible.count({terminal,0}) &&
                  !readers.count({terminal,0});
    const I boundary=window->transpose+I(includeTranspose);
    for(I i=n;pipeline && i<boundary;++i) {
      auto &op=nodes[i];
      const auto independent=[&](const Tensor &t) {
        for(auto key:t.refs.producers())if(key.first==terminal || key.first>=i)return false;
        return true;
      };
      pipeline=op.parallel<0 && !op.recurrent && !op.deviceTaskDrain &&
               (!op.function || !op.function->hasAttr("ftlpu.imem_drain_after")) &&
               llvm::all_of(op.inputs,independent) &&
               (!op.materializedView || independent(*op.materializedView)) &&
               (i<=window->cast || i==window->transpose || (op.mirroredJoin && op.pairedMatrixRows));
    }
    std::rotate(order.begin()+insertion,order.begin()+start,order.begin()+n);
    if(pipeline)
      std::rotate(order.begin()+n-1,order.begin()+n,order.begin()+boundary);
    changed=true;
  }
  if(changed)applyGraphOrder(p,outputs,order);
}

// Tile indices here are relative to the semantic decomposition, before any
// locality/overlap reordering. A replay must never run the ordering heuristics.
static const llvm::StringRef projectionOverlapFlags[]={
    "projection_solve_overlap","projection_conv_overlap","activation_page_overlap",
    "paired_sum_overlap","projection_vector_overlap","projection_consumer_overlap",
    "paired_w8_stripes","reserved_sibling_weight","paired_planar_drain","paired_activation_ports","split_mxm_results","resident_k_chain","resident_wave_start","resident_join_next","resident_product_overlap","resident_activation_overlap"};

// Keep the K order and physical owner fixed across a page boundary.
// Intervening activation tiles may not touch the accumulator or drain
// the invocation. Their independent MEM/FIFO preparation is legal too.
static bool residentPageRoute(Node &node) {
  if (!node.function) return false;
  auto tasks=node.function.getOps<fc::tensor::ProjectionTaskOp>();
  if(llvm::hasSingleElement(tasks))
    return (*tasks.begin()).getConfig().contains("resident_activation_overlap");
  return hasResidentNativeRoute(node);
}

static bool independentResidentMember(Node &n,I anchor) {
  if (!n.function || n.deviceTaskDrain || n.parallel>=0 || n.recurrent ||
      n.function->hasAttr("ftlpu.imem_drain_after") || n.nativeChunkwiseState ||
      !n.function.getOps<fc::tensor::ProjectionTaskOp>().empty()) return false;
  auto ops=n.function.getOps<fc::kernel::VectorAluOp>();
  if (n.function->hasAttr("ftlpu.resident_narrow_product")) {
    auto it=ops.begin();
    if(it==ops.end() || (*it).getKind()!="cast")return false;
    ++it;
    if(it==ops.end() || (*it).getKind()!="multiply" || ++it!=ops.end())return false;
  } else if (!llvm::hasSingleElement(ops) || (*ops.begin()).getKind()!="silu")return false;
  for(const auto &input:n.inputs)
    for(auto key:input.refs.producers()) if(key.first>=anchor)return false;
  return true;
}

static bool supportsPairedSweep(Planner &p,mlir::DictionaryAttr cfg);

// The interleaved order is the decision stored in Plan. On both paths,
// reconstruct the physical context from its position in a *complete*
// wave. The opening and closing page of each chain have the same fixed
// output tile and no other page may write its private ACC rows.
static bool groupedOutputChains(Planner &p,const V &wave,bool bind,bool restoring=false) {
  const I contexts=p.target.throughput().mxm_accumulator_blocks;
  const I width=p.target.memory().bytes_per_word;
  const bool mixed=p.groupedOutputPipeline && I(wave.size())==2*contexts+2;
  if(!(p.groupedHeadPipeline || p.groupedOutputPipeline) || !p.columnFlash || !p.columnQK || !p.splitMxmResults ||
     contexts<2 || width<=0 || (!mixed && I(wave.size())!=2*contexts) ||
     p.target.throughput().mxm_rows!=width)return false;
  std::set<std::string> names;
  std::vector<fc::tensor::ProjectionTaskOp> tasks;
  I split=0,total=0;
  for(I i=0;i<I(wave.size());++i) {
    auto &n=p.nodes[wave[i]];
    const bool last=i>=2*contexts;
    const bool closing=last?i>2*contexts:i>=contexts;
    const bool narrow=mixed && !last && i%contexts==contexts-1;
    if(!n.function || n.inputs.size()!=2 || n.inputs[0].external() ||
       n.inputs[0].dtype!="bf16" || !n.inputs[1].external() || n.inputs[1].dtype!="i8" ||
       n.deviceTaskDrain || n.recurrent || n.nativeChunkwiseState ||
       n.parallel>=0 || n.activationWindow>=0 || n.opensActivationWindow ||
       n.projectionSolvePeer>=0 || n.projectionConvGroup>=0 || n.projectionVectorMember ||
       n.function->hasAttr("ftlpu.imem_drain_after"))return false;
    for(auto key:n.inputs[0].refs.producers())if(key.first>=wave.front())return false;
    auto ops=n.function.getOps<fc::tensor::ProjectionTaskOp>();
    if(!llvm::hasSingleElement(ops))return false;
    auto task=*ops.begin();
    auto cfg=task.getConfig();
    auto k=cfg.getAs<mlir::IntegerAttr>("k");
    auto acc=cfg.getAs<mlir::DictionaryAttr>("acc_reduction");
    if(!acc || !k || k.getInt()<=0 || k.getInt()%width ||
       (!narrow && (!supportsPairedSweep(p,cfg) || cfg.contains("graph_live_output_columns"))) ||
       cfg.contains("graph_pair_order_reversed") ||
       cfg.contains("yield_before_final_compute"))return false;
    if(mixed) {
      // Reconstruct the original contiguous N bands from their SSA
      // identities, including the displaced full K0/K1 pair. Both
      // halves of the narrow band must be the same single E0 tile.
      const I band=last?contexts-1:narrow?contexts:i%contexts;
      const I cols=(narrow?2:4)*width;
      auto m=cfg.getAs<mlir::IntegerAttr>("m"),columns=cfg.getAs<mlir::IntegerAttr>("n");
      auto live=cfg.getAs<mlir::IntegerAttr>("graph_live_output_columns");
      if(n.kernelTileIndex!=p.nodes[wave.front()].kernelTileIndex+2*band+I(closing) ||
         !m || m.getInt()!=width || !columns || columns.getInt()!=cols ||
         n.inputs[0].shape!=V{width,k.getInt()} || n.inputs[1].shape!=V{k.getInt(),cols} ||
         n.outputs.size()!=1 || n.outputs[0].shape!=V{width,cols} || n.outputs[0].dtype!="f32" ||
         (narrow && (!live || live.getInt()<=0 || live.getInt()>width ||
                     cfg.contains("paired_w8_stripes"))) ||
         (restoring && (!cfg.contains("split_mxm_results") ||
                        cfg.contains("paired_w8_stripes")==narrow ||
                        cfg.contains("paired_planar_drain"))))return false;
      const I ref=closing?contexts:0;
      if(i!=ref && !fc::plan::sameFlashKvView(n.inputs[0].refs,
                                             p.nodes[wave[ref]].inputs[0].refs))return false;
    }
    auto chain=acc.getAs<mlir::StringAttr>("chain");
    auto first=acc.getAs<mlir::IntegerAttr>("first_k");
    auto extent=acc.getAs<mlir::IntegerAttr>("total_k");
    if(!chain || !first || !extent)return false;
    if(!i){split=k.getInt();total=extent.getInt();}
    if(split>=total || extent.getInt()!=total ||
       first.getInt()!=(closing?split:0) ||
       k.getInt()!=(closing?total-split:split))return false;
    if(!closing) {
      if(!names.insert(chain.getValue().str()).second)return false;
    } else {
      auto prior=tasks[last?i-1:i-contexts].getConfig();
      auto src=prior.getAs<mlir::DictionaryAttr>("acc_reduction");
      if(src.get("chain")!=chain ||
         (narrow && prior.get("graph_live_output_columns")!=cfg.get("graph_live_output_columns")) ||
         n.outputs.size()!=1 ||
         n.outputs.front().dtype!="f32")return false;
    }
    tasks.push_back(task);
  }
  if(bind)for(I i=0;i<I(tasks.size());++i) {
    // A single-unit page already uses the last tile of ACC by construction.
    // Keep its ordinary W8 load and result path. Only the full-width
    // successor reopens slot zero, after all four contexts have retired.
    if(mixed && i<2*contexts && i%contexts==contexts-1)continue;
    mlir::NamedAttrList cfg(tasks[i].getConfig());
    cfg.set("grouped_acc_context",mlir::IntegerAttr::get(
        mlir::IntegerType::get(&p.context,64),i>=2*contexts?0:i%contexts));
    tasks[i]->setAttr("config",cfg.getDictionary(&p.context));
  }
  return true;
}

// Each ACC handoff is local to a physical MXM. A different projection (or
// even another M burst of the same projection) could overwrite its rows.
// Keep the wave contiguous and check both the exported and replayed order.
static void verifyAccReductions(Planner &p,bool restoring=false) {
  mlir::StringAttr active;
  I nextK=0, totalK=0, rows=0, columns=0, page=-1, owner=-1;
  const I waveSize=2*p.target.throughput().mxm_accumulator_blocks;
  I groupedEnd=0;
  for (auto [index,n]:llvm::enumerate(p.nodes)) {
    if(I(index)<groupedEnd)continue;
    if(!active && (p.groupedHeadPipeline || p.groupedOutputPipeline) && n.function && n.inputs.size()==2 &&
       n.inputs[1].dtype=="i8" && !n.inputs[0].external() &&
       waveSize>2 && I(index)+waveSize<=I(p.nodes.size())) {
      V wave;
      for(I i=0;i<waveSize;++i)wave.push_back(I(index)+i);
      if(p.groupedOutputPipeline && I(index)+waveSize+2==I(p.nodes.size())) {
        auto mixed=wave;
        mixed.push_back(I(index)+waveSize);
        mixed.push_back(I(index)+waveSize+1);
        if(groupedOutputChains(p,mixed,true,restoring)) {
          groupedEnd=I(index)+waveSize+2;
          continue;
        }
      }
      if(groupedOutputChains(p,wave,true)) {
        groupedEnd=I(index)+waveSize;
        continue;
      }
    }
    mlir::DictionaryAttr cfg;
    if (n.function) {
      auto tasks=n.function.getOps<fc::tensor::ProjectionTaskOp>();
      if (llvm::hasSingleElement(tasks)) cfg=(*tasks.begin()).getConfig();
    }
    auto reduction=cfg ? cfg.getAs<mlir::DictionaryAttr>("acc_reduction") : mlir::DictionaryAttr{};
    auto fail=[&] {throw std::runtime_error("non-contiguous MXM accumulator handoff at "+n.name);};
    if (!reduction) {
      if (active) {
        const bool prep=!n.function && !n.recurrent && !n.deviceTaskDrain &&
            !n.drainedFifoTile && (n.gatheredFifo || n.mirroredJoin);
        const bool columnMember=p.columnQK && p.splitMxmResults && page>=0 &&
            n.activationWindow==page && p.nodes[page].opensActivationWindow &&
            n.function && n.function->hasAttrOfType<mlir::UnitAttr>("ftlpu.column_rows") &&
            !n.deviceTaskDrain && n.parallel<0 && !n.recurrent && !n.nativeChunkwiseState &&
            !n.function->hasAttr("ftlpu.imem_drain_after") &&
            n.function.getOps<fc::tensor::ProjectionTaskOp>().empty();
        if (page<0 || !residentPageRoute(p.nodes[page]) ||
            (!prep && !columnMember && !independentResidentMember(n,I(index)))) fail();
        // Neither the current nor an earlier partial sum is a MEM value.
        for(const auto &t:n.inputs)for(auto source:t.refs.producers())
          if(source.first>=owner && source.first<=page && residentPageRoute(p.nodes[source.first]))
            fail();
      }
      continue;
    }
    auto chain=reduction.getAs<mlir::StringAttr>("chain");
    auto first=reduction.getAs<mlir::IntegerAttr>("first_k");
    auto total=reduction.getAs<mlir::IntegerAttr>("total_k");
    auto m=cfg.getAs<mlir::IntegerAttr>("m"), k=cfg.getAs<mlir::IntegerAttr>("k"), cols=cfg.getAs<mlir::IntegerAttr>("n");
    if (!chain || !first || !total || !m || !k || !cols || k.getInt()<=0 ||
        n.parallel>=0 || n.projectionSolvePeer>=0 ||
        (n.opensActivationWindow && first.getInt()+k.getInt()!=total.getInt() &&
         !residentPageRoute(n))) fail();
    if (!active) {owner=index;active=chain; nextK=0; totalK=total.getInt(); rows=m.getInt(); columns=cols.getInt();}
    page=index;
    if (chain!=active || first.getInt()!=nextK || total.getInt()!=totalK || k.getInt()>totalK-nextK ||
        m.getInt()!=rows || cols.getInt()!=columns) fail();
    nextK+=k.getInt();
    if (nextK==totalK) active={};
  }
  if (active) throw std::runtime_error("incomplete MXM accumulator handoff");
}

// Only the private FP32 SiLU -> narrow product edge may be split. Public
// activations and isolated SiLU keep their full replicated ABI. Each side
// writes the opposite fabric, so the two launches use inverse row phases.
static I residentHalfRows(Planner &p,Node &n) {
  if (!n.residentActivationTileCommands || n.inputs.size()!=2 ||
      !n.function || !n.function->hasAttr("ftlpu.resident_narrow_product") ||
      p.target.memory().hemispheres!=2 || p.target.streams().streams_per_direction<22)
    return 0;
  const auto &a=n.inputs[0];
  if (a.dtype!="f32" || a.shape.size()!=2 || a.shape!=n.inputs[1].shape ||
      a.shape[1]>p.target.memory().bytes_per_word || a.shape[0]%2 ||
      a.shape[0]<=2*p.target.throughput().tile_rows || a.refs.empty()) return 0;
  const auto producer=a.refs.front().node;
  if (producer<0 || !p.nodes.at(producer).function) return 0;
  auto ops=p.nodes[producer].function.getOps<fc::kernel::VectorAluOp>();
  if (!llvm::hasSingleElement(ops) || (*ops.begin()).getKind()!="silu") return 0;
  return a.shape[0]/2;
}

// Four independently routed sigmoid heads share a LUT. Reserve two
// mirrored FP32 results and a separate BF16 gate port before allocation.
// Small stripes cannot amortize the additional resident configurations.
static bool fourSigmoidHeads(Planner &p, Node &n) {
  const I half=residentHalfRows(p,n);
  return half>=128 && half%2==0 && half<=1023 &&
      p.target.memory().slices_per_hemisphere>=32 &&
      p.target.streams().streams_per_direction>=32;
}

// Extra result planes must be reachable by a passive same-side copy.
// The second multiply pair shares SR with the projection; keep two heads
// when the product is admitted to a live weight epoch.
static bool fourMultiplyHeads(Planner &p, Node &n) {
  return fourSigmoidHeads(p,n) && p.target.memory().slices_per_hemisphere>=40 &&
      p.target.streams().streams_per_direction==32 &&
      p.target.streams().mem_slices_per_register_group<=4;
}

// Trace the two operands of a packed SwiGLU through its channel views.
// A plain Matmul, or a projection with unrelated activation consumers,
// must keep the normal maximum-capacity K pages.
static bool feedsPackedActivation(fc::kernel::MatmulOp projection) {
  auto origin=[](mlir::Value v) {
    while (auto *op=v.getDefiningOp()) {
      if (auto alu=llvm::dyn_cast<fc::kernel::VectorAluOp>(op)) {
        if(alu.getKind()!="cast")break;
        v=alu.getLhs();
      } else if (llvm::isa<fc::kernel::ReshapeOp,fc::kernel::TransposeOp,
                           fc::kernel::SliceRowsOp>(op)) v=op->getOperand(0);
      else break;
    }
    return v;
  };
  if(!projection || projection.getResult().use_empty())return false;
  auto *firstUser=*projection.getResult().getUsers().begin();
  if(!llvm::all_of(projection.getResult().getUsers(),[&](auto *op){return op==firstUser;}))return false;
  for(auto silu:projection->getParentOfType<mlir::func::FuncOp>().getOps<fc::kernel::VectorAluOp>()) {
    if(silu.getKind()!="silu" || !silu.getResult().hasOneUse() ||
       !silu.getResult().getType().getElementType().isBF16() ||
       origin(silu.getLhs())!=projection.getResult())continue;
    auto mul=llvm::dyn_cast<fc::kernel::VectorAluOp>(*silu.getResult().getUsers().begin());
    if(!mul || mul.getKind()!="multiply" || mul.getUseImmediate() || mul.getReduce())continue;
    auto up=mul.getLhs()==silu.getResult()?mul.getRhs():mul.getLhs();
    auto shape=silu.getResult().getType();
    if(up!=silu.getLhs() && up.getType()==shape && shape.getRank()==2 &&
       shape.getDimSize(0)==projection.getM() && 2*shape.getDimSize(1)==projection.getN() &&
       origin(up)==projection.getResult())return true;
  }
  return false;
}

// Match ready vector work to future projection pages in K order. Deadlines
// are first uses of their completed output. Bound lookahead to two bands
// to avoid accumulating live projection outputs in SRAM. Prefer the longer
// SiLU region to a narrow product when there are fewer pages than slots.
static bool matchActivationPages(Planner &p,I begin,I last,
    const std::vector<std::pair<I,V>> &demand,V &order,std::vector<Key> &windows) {
  // Resident SwiGLU carries its own output_each contract on the tile.
  // It does not require the separate graph-wide resident vector policy.
  if (!fc::target::GraphWeightPaging::resolve(p.target,p.policies).overlap ||
      p.target.streams().c2c_streams_per_direction>8 ||
      p.target.throughput().vxm_alus!=16) return false;
  std::map<I,I> slots;
  for(I i=begin;i<=last;++i) {
    auto &n=p.nodes[i];
    if (!fourMultiplyHeads(p,n))continue;
    const auto gate=n.inputs[0].refs.front().node;
    if (gate<begin || gate>=i || !independentResidentMember(p.nodes[gate],gate) ||
        !independentResidentMember(n,i))return false;
    slots[gate]=2;
    slots[i]=1;
  }
  if(slots.empty())return false;
  // Work backwards so an activation can only be paired with a page
  // whose first consumer is strictly later. Within each bounded window
  // choose the latest ready activations at equal preference.
  std::map<I,V> before;
  std::set<I> matched;
  I boundary=last+1;
  if(p.packActivationScales) {
    // The long/short sequence consumes a full pair at a time. Find the
    // earliest prefix with all possible matches. Leaving the rest at the
    // tail lets the downstream reduction cover it, instead of inserting a
    // standalone activation in front of the final projection band.
    auto next=slots.begin();
    I prefixEnd=begin;
    for(I b=0;b<I(demand.size());++b) {
      const auto &[deadline,band]=demand[b];
      const I lo=b>=2?demand[b-2].first:begin;
      while(next!=slots.end() && next->first<lo)++next;
      for(size_t j=0;j+1<band.size() && next!=slots.end();j+=2) {
        auto product=std::next(next);
        if(product==slots.end() || product->first>=deadline ||
           next->second!=2 || product->second!=1)break;
        prefixEnd=product->first+1;
        next=std::next(product);
      }
    }
    if(prefixEnd>begin)boundary=prefixEnd;
  }
  for(I b=I(demand.size())-1;b>=0;--b) {
    const auto &[deadline,band]=demand[b];
    const I stop=std::min(boundary,deadline);
    const I lo=b>=2?demand[b-2].first:begin;
    V eligible;
    for(auto it=slots.lower_bound(stop);it!=slots.begin();) {
      --it;
      if(it->first<lo)break;
      eligible.push_back(it->first);
    }
    // Leave enough earlier slots for the immediately preceding band.
    const I prior=b?I(demand[b-1].second.size()):0;
    I spare=std::max<I>(0,I(eligible.size())-I(band.size())-prior);
    V chosen;
    for(I i:eligible) {
      if(chosen.size()==band.size())break;
      if(spare && slots.at(i)==1) {--spare;continue;}
      chosen.push_back(i);
    }
    std::reverse(chosen.begin(),chosen.end());
    boundary=chosen.empty()?stop:chosen.front();
    const I prefix=I(band.size()-chosen.size());
    for(I j=I(band.size())-1;j>=0;--j) {
      const I at=j<prefix?boundary:chosen[j-prefix];
      auto &pending=before[at];
      pending.insert(pending.begin(),band[j]);
      if(j>=prefix)matched.insert(at);
    }
  }
  if(matched.size()<=windows.size())return false;
  V result;
  std::vector<Key> pairs;
  for(I i=begin;i<=last;++i) {
    if(auto found=before.find(i);found!=before.end()) {
      result.insert(result.end(),found->second.begin(),found->second.end());
      if(matched.count(i))pairs.emplace_back(result.size()-1,result.size());
    }
    result.push_back(i);
  }
  if(I(result.size())!=last+1)return false;
  order.swap(result);
  windows.swap(pairs);
  return true;
}

// Prefix pages of the next contraction need only the early K words. Keep
// the final reduction (and hence output) after the tail. Before binding MEM,
// give each remaining product group a distinct, independent ACC page. The
// physical calendar still orders the FIFO, VXM, and page's native transfers.
static std::vector<Key> overlapReductionPrefix(Planner &p,V &order,I last,I firstFree) {
  auto &nodes=p.nodes;
  const I count=order.size();
  I cursor=last+1;
  auto preparation=[](const Node &n) {
    return !n.function && !n.recurrent && !n.drainedFifoTile && !n.deviceTaskDrain &&
        (n.gatheredFifo || n.mirroredJoin);
  };
  while(cursor<count && preparation(nodes[order[cursor]]))++cursor;
  if(cursor==count || firstFree>last)return {};
  const I firstPage=cursor;
  V ends;
  for(I i=firstFree;i<=last;++i) {
    auto &n=nodes[order[i]];
    if(preparation(n))continue;
    if(!independentResidentMember(n,order[i]))return {};
    if(fourMultiplyHeads(p,n))ends.push_back(i);
  }
  if(ends.empty() || ends.back()!=last)return {};
  V position(count);
  for(I i=0;i<count;++i)position[order[i]]=i;
  I nextK=0,begin=firstFree;
  V result(order.begin(),order.begin()+begin);
  std::vector<Key> windows;
  for(I end:ends) {
    if(cursor==count)break;
    auto &page=nodes[order[cursor]];
    if(!page.function || page.inputs.size()!=2 || page.inputs[0].external() ||
       !page.inputs[1].external() || page.inputs[1].dtype!="i8" ||
       page.deviceTaskDrain || page.function->hasAttr("ftlpu.imem_drain_after"))break;
    auto tasks=page.function.getOps<fc::tensor::ProjectionTaskOp>();
    if(!llvm::hasSingleElement(tasks))break;
    auto cfg=(*tasks.begin()).getConfig();
    auto chain=cfg.getAs<mlir::DictionaryAttr>("acc_reduction");
    if(!chain || chain.getAs<mlir::IntegerAttr>("first_k").getInt()!=nextK)break;
    const I k=cfg.getAs<mlir::IntegerAttr>("k").getInt();
    if(nextK+k>=chain.getAs<mlir::IntegerAttr>("total_k").getInt())break;
    bool ready=true;
    for(auto &t:page.inputs)for(auto src:t.refs.producers())
      if(src.first>=0 && position[src.first]>=begin)ready=false;
    if(!ready || page.materializedView)break;
    nextK+=k;
    const I anchor=result.size();
    result.push_back(order[cursor++]);
    // Prepare independent input mirrors and FIFO gathers in the preceding
    // window rather than blocking the next SiLU behind its own inputs.
    I limit=end+1;
    while(limit<=last && preparation(nodes[order[limit]]))++limit;
    result.insert(result.end(),order.begin()+begin,order.begin()+limit);
    windows.emplace_back(anchor,I(result.size()));
    begin=limit;
  }
  if(!windows.empty()) {
    result.insert(result.end(),order.begin()+begin,order.begin()+last+1);
    result.insert(result.end(),order.begin()+last+1,order.begin()+firstPage);
    result.insert(result.end(),order.begin()+cursor,order.end());
    order.swap(result);
  }
  return windows;
}

// On narrower targets, keep each reduction contiguous and only overlap
// an independent product or FIFO gather with its final page.
static void orderResidentProducts(Planner &p,std::vector<Tensor> &outputs) {
  const auto schedule=p.policies.getAs<mlir::BoolAttr>("ftlpu.graph_schedule_overlap");
  const auto consumers=p.policies.getAs<mlir::BoolAttr>("ftlpu.projection_consumer_overlap");
  if ((schedule && !schedule.getValue()) || (consumers && !consumers.getValue()) ||
      !p.mxmBufferOverlap || p.target.streams().streams_per_direction!=32 ||
      p.target.throughput().mxms_per_hemisphere!=2) return;
  auto &nodes=p.nodes;
  const I count=nodes.size();
  I end=0;
  std::map<I,V> bands;
  V pending;
  for (;end<count;++end) {
    auto &n=nodes[end];
    if (!n.function || n.inputs.size()!=2 || !n.inputs[0].external() ||
        !n.inputs[1].external() || n.inputs[1].dtype!="i8") break;
    auto tasks=n.function.getOps<fc::tensor::ProjectionTaskOp>();
    if (!llvm::hasSingleElement(tasks)) break;
    auto cfg=(*tasks.begin()).getConfig();
    auto acc=cfg.getAs<mlir::DictionaryAttr>("acc_reduction");
    if (!acc) break;
    pending.push_back(end);
    if (acc.getAs<mlir::IntegerAttr>("first_k").getInt()+
        cfg.getAs<mlir::IntegerAttr>("k").getInt()==acc.getAs<mlir::IntegerAttr>("total_k").getInt()) {
      bands.emplace(end,pending);
      pending.clear();
    }
  }
  if (bands.size()<2 || !pending.empty()) return;
  I last=-1;
  for (I i=end;i<count;++i)
    if (fourSigmoidHeads(p,nodes[i])) last=i;
  if(last<0)return;
  for(auto &n:nodes)
    if(n.parallel>=0 || n.projectionSolvePeer>=0 || n.projectionConvGroup>=0 ||
       n.activationWindow>=0 || n.opensActivationWindow || n.activationBias>=0 ||
       n.recurrent || n.nativeChunkwiseState) return;
  V order;
  std::set<I> issued;
  std::vector<std::pair<I,I>> windows;
  std::vector<std::pair<I,V>> demand;
  for (I i=end;i<=last;++i) {
    V deps;
    auto collect=[&](const Tensor &t) {
      for(auto source:t.refs.producers()) {
        I id=source.first;
        if(id>=0 && id<end && issued.insert(id).second) deps.push_back(id);
      }
    };
    for(auto &t:nodes[i].inputs)collect(t);
    if(nodes[i].materializedView)collect(*nodes[i].materializedView);
    for(I id:deps) {
      if(!bands.count(id))return;
      auto &band=bands.at(id);
      demand.emplace_back(i,band);
      // A completed gate gather is independent of the next external
      // projection too. Its sources were issued before this band.
      const bool ready=!order.empty() && (fourSigmoidHeads(p,nodes[order.back()]) ||
          (nodes[order.back()].gatheredFifo && nodes[order.back()].mirroredJoin &&
           !nodes[order.back()].drainedFifoTile));
      const I product=ready?order.back():-1;
      if(ready)order.pop_back();
      order.insert(order.end(),band.begin(),band.end());
      if(ready) {
        windows.emplace_back(order.size()-1,order.size());
        order.push_back(product);
      }
    }
    order.push_back(i);
  }
  if (issued.size()!=bands.size())return;
  const bool streamActivation=matchActivationPages(p,end,last,demand,order,windows);
  if(windows.empty())return;
  // Up is not a SiLU input. Delay its independent mirror until the
  // SiLU epoch, so the copy does not consume a standalone MEM window.
  // If the product has no page, also prepare the next gate here instead
  // of serializing its FIFO behind the product. Check every source
  // before a move. Keep W1 pages and all vector launches in order.
  if(streamActivation)for(auto &[anchor,member]:windows) {
    if(fourSigmoidHeads(p,nodes[order[member]]))continue;
    if(anchor>0) {
      const auto view=order[anchor-1];
      auto &up=nodes[view];
      bool ready=up.mirroredJoin && !up.function && !up.gatheredFifo &&
          !up.deviceTaskDrain && !up.drainedFifoTile && up.inputs.size()==1;
      for(const auto &a:nodes[order[member]].inputs)
        for(auto key:a.refs.producers())if(key.first==view)ready=false;
      if(ready) {
        std::rotate(order.begin()+anchor-1,order.begin()+anchor,order.begin()+member+1);
        --anchor;--member;
      }
    }
    I next=member+1;
    while(next<I(order.size()) && nodes[order[next]].mirroredJoin &&
          !nodes[order[next]].function && !nodes[order[next]].gatheredFifo)++next;
    if(next>=I(order.size()) || !fourSigmoidHeads(p,nodes[order[next]]))continue;
    I limit=next+1;
    while(limit<I(order.size())) {
      auto &n=nodes[order[limit]];
      if(!n.gatheredFifo || n.drainedFifoTile || n.deviceTaskDrain)break;
      bool ready=true;
      for(const auto &a:n.inputs)for(auto key:a.refs.producers())
        if(key.first==order[next])ready=false;
      if(!ready)break;
      ++limit;
    }
    std::rotate(order.begin()+next,order.begin()+next+1,order.begin()+limit);
  }
  for(I i=last+1;i<count;++i)order.push_back(i);
  const auto tail=streamActivation ?
      overlapReductionPrefix(p,order,last,windows.back().second+1) : std::vector<Key>{};
  applyGraphOrder(p,outputs,order);
  // Native stream bindings are invocation-wide, including the downstream
  // projection. Reserve the disjoint routing on every projection page.
  for (auto &node:nodes) if(node.function)
    for(auto op:node.function.getOps<fc::tensor::ProjectionTaskOp>()) {
      mlir::NamedAttrList config(op.getConfig());
      config.set("resident_product_overlap",mlir::BoolAttr::get(&p.context,true));
      if (streamActivation)
        config.set("resident_activation_overlap",mlir::BoolAttr::get(&p.context,true));
      op->setAttr("config",config.getDictionary(&p.context));
    }
  for(auto [anchor,limit]:tail) {
    nodes[anchor].opensActivationWindow=true;
    for(I j=anchor+1;j<limit;++j)nodes[j].activationWindow=anchor;
  }
  for(auto [anchor,product]:windows) {
    auto &page=nodes[anchor];
    page.opensActivationWindow=true;
    nodes[product].activationWindow=anchor;
    // The next FIFO pack may consume already completed columns while
    // this product runs. Do not reach across any producer in this page.
    if(streamActivation) {
      for(I j=product+1;j<I(nodes.size());++j) {
        auto &op=nodes[j];
        const bool mirror=op.mirroredJoin && !op.function && !op.gatheredFifo &&
            !fourSigmoidHeads(p,nodes[product]) && j==product+1;
        if((!op.gatheredFifo && !mirror) || op.drainedFifoTile || op.deviceTaskDrain)break;
        bool independent=true;
        for(const auto &a:op.inputs)for(auto key:a.refs.producers())
          if(key.first>=anchor && key.first<=product)independent=false;
        if(!independent)break;
        op.activationWindow=anchor;
      }
    }
  }
}

// Pack complete pages into equal-capacity weight slots. Slot numbers are
// symbolic here. Only Plan -> Tensor chooses their physical slices and banks.
struct KPageSlot { I index,offset; };
static std::vector<KPageSlot> packKPages(const V &sizes,I slots,I depth) {
  std::vector<KPageSlot> result(sizes.size());
  V order,used(slots,0);
  for(I i=0;i<I(sizes.size());++i)order.push_back(i);
  std::stable_sort(order.begin(),order.end(),[&](I a,I b){return sizes[a]>sizes[b];});
  for(I i:order) {
    I chosen=-1;
    for(I slot=0;slot<slots;++slot)
      if(sizes[i]>0 && sizes[i]<=depth-used[slot] &&
         (chosen<0 || (slots==2 && used[slot]<used[chosen]))) chosen=slot;
    if(chosen<0)return {};
    result[i]={chosen,used[chosen]};
    used[chosen]+=sizes[i];
  }
  return result;
}

// A second group below the ordinary slot leaves the low activation and
// scale planes free. Physical reservation still has to exclude all live
// buffers and actual queue conflicts.
static I residentPlaneGroups(const fc::target::GraphWeightPaging &paging) {
  return paging.slice_base>=2*paging.slice_count ? 2 : 1;
}

// The same capability check applies to new and replayed plans. A
// serialized tile order may select a legal single-unit schedule, but a
// paired sweep needs both weight ports for the entire native program.
static bool supportsPairedSweep(Planner &p,mlir::DictionaryAttr cfg) {
  const auto &hw=p.target.throughput();
  const auto m=cfg.getAs<mlir::IntegerAttr>("m"), n=cfg.getAs<mlir::IntegerAttr>("n");
  // A three-word tail still has a fully padded four-word W8 page.
  // Only E1 consumes the second group. W1 stays idle.
  const auto live=cfg.getAs<mlir::IntegerAttr>("graph_live_output_columns");
  const bool triple=p.columnQK && p.splitMxmResults && live &&
      live.getInt()>2*hw.mxm_rows && live.getInt()<=3*hw.mxm_rows;
  return cfg.contains("acc_reduction") && hw.mxms_per_hemisphere==2 &&
      (hw.mxm_prefill_weight_streams>=2 || p.nativeW8SiblingPorts()) &&
      hw.mxm_weight_buffers==2 && p.target.supports_mxm_weight_activation_overlap() &&
      m && n && m.getInt()==hw.mxm_rows && n.getInt()==4*hw.mxm_rows &&
      (!cfg.contains("graph_live_output_columns") || triple) &&
      fc::target::GraphWeightPaging::resolve(p.target,p.policies).overlap;
}

// Split-row VXM tiles may share the closing page of a reduction, never
// an intermediate ACC value. Check the saved order as well as new plans.
static bool rowWindowMember(PhysicalGraph &p,Node &n) {
  const I anchor=n.activationWindow;
  if(anchor<0)return true;
  auto enabled=p.policies.getAs<mlir::BoolAttr>("ftlpu.projection_consumer_overlap");
  auto schedule=p.policies.getAs<mlir::BoolAttr>("ftlpu.graph_schedule_overlap");
  const I index=&n-p.nodes.data();
  if(!enabled || !enabled.getValue() || (schedule && !schedule.getValue()) ||
     anchor>=index || !p.mxmBufferOverlap || !n.function || n.parallel>=0 ||
     n.projectionPageSum || n.recurrent || n.nativeChunkwiseState ||
     n.deviceTaskDrain || n.function->hasAttr("ftlpu.imem_drain_after"))return false;
  auto &page=p.nodes[anchor];
  if(!page.opensActivationWindow || !residentPageRoute(page))return false;
  auto tasks=page.function.getOps<fc::tensor::ProjectionTaskOp>();
  if(!llvm::hasSingleElement(tasks))return false;
  auto cfg=(*tasks.begin()).getConfig();
  auto acc=cfg.getAs<mlir::DictionaryAttr>("acc_reduction");
  if(!acc || !cfg.contains("resident_product_overlap") ||
     acc.getAs<mlir::IntegerAttr>("first_k").getInt()+
     cfg.getAs<mlir::IntegerAttr>("k").getInt()!=acc.getAs<mlir::IntegerAttr>("total_k").getInt())
    return false;
  for(I j=anchor+1;j<index;++j)
    if(p.nodes[j].activationWindow!=anchor)return false;
  auto ready=[&](const Tensor &t) {
    for(auto key:t.refs.producers())
      if(key.first==anchor || key.first>=index)return false;
    return true;
  };
  return llvm::all_of(n.inputs,ready) && (!n.materializedView || ready(*n.materializedView));
}

// Stripe both columns at the same row boundary. Plan reserves separate
// symmetric input and result queues for the second pair of VXM chains.
// Every lane still sees the same operands and stage order.
static V residentRowChainPlanes(PhysicalGraph &p,Node &n,bool allowFour=true) {
  const I word=p.target.memory().bytes_per_word;
  if(!n.function || n.pairedColumnReader<0 || n.outputs.size()!=1 ||
     n.inputs.empty() || n.inputs.size()>2 || !rowWindowMember(p,n) ||
     !n.function->hasAttr("ftlpu.vector_independent_ports") ||
     n.function->hasAttr("window_reads") || n.function->hasAttr("native_scale_taps") ||
     p.target.memory().hemispheres!=2 || p.target.memory().slices_per_hemisphere<40 ||
     p.target.streams().streams_per_direction!=32)return {};
  if(!n.projectionPageSum && (!p.policies.get("ftlpu.native_output_pieces") ||
     !p.policies.get("ftlpu.vxm_rne_boundaries") || !p.policies.get("ftlpu.vxm_output_each")))return {};
  const auto &out=n.outputs.front();
  if(out.shape.size()!=2 || out.shape[0]%2 || out.shape[0]<word/2 ||
     out.shape[0]>1023 || out.shape[1]!=2*word || (out.dtype!="f32" && out.dtype!="bf16"))return {};
  V planes;
  for (const auto &t:n.inputs) {
    if(t.shape!=out.shape || (t.dtype!="f32" && t.dtype!="bf16"))return {};
    planes.push_back(t.dtype=="f32"?4:2);
  }
  planes.push_back(out.dtype=="f32"?4:2);
  // A two-stage chain fits in a single Q pair. Exponent, reciprocal,
  // and four-stage operations can only use two independent chains.
  // Each bank owns a distinct ICU queue. A binary FP32 pair needs
  // twelve byte planes per head, including its full precision result.
  // Count the available queues here. The allocator must still prove
  // distinct queues, live rows, SR groups and both read homes.
  const bool wideBinary=planes.size()==3 && planes[0]==4 && planes[1]==4 &&
      planes[2]==4 && out.shape[0]<=word && n.activationWindow<0 &&
      p.target.memory().banks_per_slice>=2 &&
      4*(planes[0]+planes[1]+planes[2])<=p.target.memory().slices_per_hemisphere*
          p.target.memory().banks_per_slice;
  bool simple=allowFour && out.shape[0]%4==0 && (wideBinary || !n.projectionPageSum);
  unsigned stages=0;
  n.function.walk([&](fc::kernel::VectorAluOp op) {
    auto k=op.getKind();
    simple &= k!="exp" && k!="rsqrt" && k!="reciprocal" && !op.getReduce();
    ++stages;
  });
  if(simple && stages && stages<=2 &&
     (planes.size()==2 || wideBinary || (planes[0]==2 && 4*(planes[0]+planes[1]+planes[2])
                            <=p.target.memory().slices_per_hemisphere))) {
    // The narrow left stream and the two-beat right stream use
    // disjoint ports. Count all planes, including the FP32 result.
    // The allocator still independently proves each bank and SR route.
    const auto extra=planes;
    for (I h=2;h<4;++h)planes.insert(planes.end(),extra.begin(),extra.end());
  }
  return planes;
}

// A third unary frame may use the two previous halves in four
// independent row chains. Its only source must be the preceding frame,
// never the projection whose weight and result routes are reserved.
static bool splitUnaryTail(PhysicalGraph &p,I anchor) {
  if(anchor<1 || anchor+3>=I(p.nodes.size()))return false;
  auto &source=p.nodes[anchor+2], &tail=p.nodes[anchor+3];
  if(source.inputs.size()!=1 || source.outputs.size()!=1 ||
     source.activationWindow!=anchor || source.replicateColumns ||
     tail.inputs.size()!=1 || tail.outputs.size()!=1 || !tail.function ||
     tail.materializedView || !tail.residentComputeRegion || tail.projectionPageSum ||
     tail.pairedPageSum || tail.activationBias>=0 || tail.projectionVectorMember ||
     tail.opensActivationWindow || tail.parallel>=0 || tail.deviceTaskDrain ||
     tail.function->hasAttr("ftlpu.imem_drain_after") ||
     source.pairedColumnReader<0 || tail.pairedColumnReader!=(source.pairedColumnReader^1))
    return false;
  const auto &x=tail.inputs.front();
  if(x.external() || x.refs.empty() || x.dtype!="f32" ||
     x.shape!=source.outputs.front().shape || x.shape!=tail.outputs.front().shape)
    return false;
  const auto ref=x.refs.front();
  return ref.node==anchor+2 && !ref.output && !ref.index &&
         x.refs.isWholeProducer(ref,x.size()) &&
         residentRowChainPlanes(p,source)==V{4,4} &&
         residentRowChainPlanes(p,tail)==V(6,4);
}

// Prepare a completed band while the following independent weight
// pages are still outstanding. Only move its FIFO prefix. The entire
// final ACC chain and all VXM launches keep their original order.
// Physical region placement still owns SR leases, refill and SRAM hazards.
static void orderSplitRowPrefix(Planner &p,std::vector<Tensor> &outputs) {
  auto enabled=p.policies.getAs<mlir::BoolAttr>("ftlpu.projection_consumer_overlap");
  auto schedule=p.policies.getAs<mlir::BoolAttr>("ftlpu.graph_schedule_overlap");
  const auto &hw=p.target.throughput();
  if(!enabled || !enabled.getValue() || (schedule && !schedule.getValue()) ||
     !p.mxmBufferOverlap || hw.native_vxm_activations || hw.vxm_alus!=16 ||
     hw.mxms_per_hemisphere!=2 || !p.nativeW8SiblingPorts() ||
     !p.target.supports_mxm_weight_activation_overlap() ||
     !fc::target::GraphWeightPaging::resolve(p.target,p.policies).overlap)return;
  auto &nodes=p.nodes;
  for(const auto &n:nodes)
    if(n.parallel>=0 || n.projectionSolvePeer>=0 || n.projectionConvGroup>=0 ||
       n.activationWindow>=0 || n.opensActivationWindow || n.activationBias>=0 ||
       n.recurrent || n.nativeChunkwiseState || n.deviceTaskDrain || n.projectionVectorMember)return;
  const I count=nodes.size();
  I end=0;
  V starts;
  for(;end<count;++end) {
    auto &n=nodes[end];
    if(!n.function)break;
    auto tasks=n.function.getOps<fc::tensor::ProjectionTaskOp>();
    if(!llvm::hasSingleElement(tasks) || n.inputs.size()!=2 ||
       !n.inputs[0].external() || !n.inputs[1].external() || n.inputs[1].dtype!="i8" ||
       n.function->hasAttr("ftlpu.imem_drain_after"))return;
    auto cfg=(*tasks.begin()).getConfig();
    auto acc=cfg.getAs<mlir::DictionaryAttr>("acc_reduction");
    if(!acc || cfg.getAs<mlir::IntegerAttr>("m").getInt()!=hw.mxm_rows)return;
    if(!acc.getAs<mlir::IntegerAttr>("first_k").getInt())starts.push_back(end);
  }
  if(starts.size()<2 || starts.front()!=0)return;
  starts.push_back(end);
  // Preserve K order and all the users of the shared ACC. A prefix
  // whose inputs are all external can still have a late first use:
  // e.g. the first FIFO reads a band from the second half of N.
  // Try rotating complete bands, never individual K pages. A rotation
  // is only profitable if it exposes more independent closed windows.
  I firstUse=end;
  for(I i=end;i<count && nodes[i].gatheredFifo && !nodes[i].function;++i) {
    auto countSource=[&](const Tensor &x) {
      for(auto k:x.refs.producers())
        if(k.first>=0 && k.first<end)firstUse=std::min(firstUse,k.first);
    };
    for(const auto &x:nodes[i].inputs)countSource(x);
    if(nodes[i].materializedView)countSource(*nodes[i].materializedView);
  }
  const I rotation=firstUse<end ? I(std::upper_bound(starts.begin(),starts.end(),firstUse)-starts.begin())-1 : 0;
  V issued(end,0);
  // Keep activation order. For each complete band, select the oldest
  // ready activation group. Its FIFO inputs must already be durable and
  // its entire local chain through BF16 writeback must be independent.
  auto closed=[&](I begin,I &next,I &stop) {
    auto ready=[&](I i) {
      auto &n=nodes[i];
      auto valid=[&](const Tensor &t) {
        for(auto key:t.refs.producers())
          if(key.first>=i || (key.first>=0 && key.first<end && !issued[key.first]))return false;
        return true;
      };
      return !n.drainedFifoTile && llvm::all_of(n.inputs,valid) &&
          (!n.materializedView || valid(*n.materializedView));
    };
    next=begin;
    while(next<count && nodes[next].gatheredFifo && !nodes[next].function) {
      if(!ready(next))return false;
      ++next;
    }
    if(next==begin || next+1>=count)return false;
    for(I i=next;i<count;++i) {
      auto &n=nodes[i];
      if(!n.function || !n.residentComputeRegion || n.projectionPageSum ||
         n.function->hasAttr("ftlpu.imem_drain_after") || n.inputs.empty() ||
         n.materializedView || n.pairedColumnReader<0 || n.outputs.size()!=1 ||
         !ready(i))return false;
      if(i-next<2) {
        if(n.inputs.size()!=1 || residentRowChainPlanes(p,n).empty())return false;
        const auto refs=n.inputs.front().refs.producers();
        if(refs.size()!=1 || refs.begin()->first!=i-1)return false;
      }
      if(n.outputs.front().dtype=="bf16") {
        stop=i+1;
        return i>next+1 && n.replicateColumns;
      }
    }
    return false;
  };
  V order,anchors;
  auto candidate=[&](I start) {
    std::fill(issued.begin(),issued.end(),0);
    V trial,windows;
    I cursor=end;
    auto append=[&](I a,I b) {for(I i=a;i<b;++i)trial.push_back(i);};
    const I bands=I(starts.size())-1;
    for(I step=0;step<bands;++step) {
      const I band=(start+step)%bands;
      const I first=starts[band],limit=starts[band+1];
      I next=-1,stop=-1;
      if(step && first+1<limit && closed(cursor,next,stop)) {
        append(cursor,next);
        append(first,limit);
        windows.push_back(I(trial.size())-1);
        append(next,stop);
        cursor=stop;
      } else append(first,limit);
      for(I i=first;i<limit;++i)issued[i]=1;
    }
    if(windows.size()>anchors.size()) {
      append(cursor,count);
      order=std::move(trial);
      anchors=std::move(windows);
    }
  };
  candidate(0);
  if(rotation)candidate(rotation);
  if(anchors.empty())return;
  applyGraphOrder(p,outputs,order);
  for(auto &n:nodes)if(n.function)
    for(auto op:n.function.getOps<fc::tensor::ProjectionTaskOp>()) {
      mlir::NamedAttrList cfg(op.getConfig());
      cfg.set("resident_product_overlap",mlir::BoolAttr::get(&p.context,true));
      cfg.set("resident_activation_overlap",mlir::BoolAttr::get(&p.context,true));
      op->setAttr("config",cfg.getDictionary(&p.context));
    }
  for(I a:anchors) {
    nodes[a].opensActivationWindow=true;
    for(I i=a+1;i<=a+2;++i)nodes[i].activationWindow=a;
    if(splitUnaryTail(p,a))nodes[a+3].activationWindow=a;
  }
}

// Replay must be able to reconstruct both independent launches and the
// common MXM port assignment without rerunning the ordering heuristic.
static bool splitPrefixSlot(const Node &n) {
  return n.activationWindow>=0 && n.pairedColumnReader>=0 &&
      !n.projectionPageSum && !n.pairedPageSum && n.activationBias<0;
}

static void verifySplitRowWindows(Planner &p,bool replay) {
  if(!llvm::any_of(p.nodes,splitPrefixSlot))return;
  auto fail=[](const Node &n) {
    throw std::runtime_error("inconsistent split-row projection window at "+n.name+
                             "; return to planning");
  };
  const I count=p.nodes.size();
  for(I i=0;i<count;++i) {
    auto &n=p.nodes[i];
    if(n.function)for(auto op:n.function.getOps<fc::tensor::ProjectionTaskOp>()) {
      for(auto flag:{"resident_product_overlap","resident_activation_overlap"}) {
        auto value=op.getConfig().getAs<mlir::BoolAttr>(flag);
        if(!value || !value.getValue())fail(n);
      }
    }
    if(!splitPrefixSlot(n))continue;
    const I a=n.activationWindow;
    if(a<1 || a>=count-2 || i<=a || i>a+3 || !rowWindowMember(p,n) ||
       !splitPrefixSlot(p.nodes[a+1]) || !splitPrefixSlot(p.nodes[a+2]) ||
       p.nodes[a+1].activationWindow!=a || p.nodes[a+2].activationWindow!=a ||
       (a+3<count && p.nodes[a+3].activationWindow==a &&
        (!splitPrefixSlot(p.nodes[a+3]) || !splitUnaryTail(p,a))) ||
       (a+4<count && p.nodes[a+4].activationWindow==a) ||
       n.materializedView || n.inputs.size()!=1 || p.nodes[a].deviceTaskDrain ||
       (replay && !n.function->hasAttr("ftlpu.row_chain_planes")) ||
       residentRowChainPlanes(p,n).empty())fail(n);
    // A two-head tail may be legal on its own. The optional third
    // window member needs the four-head layout proved by splitUnaryTail.
    // The saved Plan must describe that layout, not just admit it.
    if(replay && i==a+3) {
      auto saved=n.function->getAttrOfType<mlir::DenseI64ArrayAttr>("ftlpu.row_chain_planes");
      const auto expected=residentRowChainPlanes(p,n);
      if(!saved || saved.asArrayRef()!=llvm::ArrayRef<I>(expected))fail(n);
    }
    I producer=i-1;
    if(i==a+1) {
      auto &anchor=p.nodes[a];
      auto cfg=(*anchor.function.getOps<fc::tensor::ProjectionTaskOp>().begin()).getConfig();
      auto reduction=cfg.getAs<mlir::DictionaryAttr>("acc_reduction");
      auto chain=reduction.get("chain");
      if(!chain || reduction.getAs<mlir::IntegerAttr>("first_k").getInt()==0)fail(n);
      while(producer>=0) {
        auto &page=p.nodes[producer];
        if(!page.function)break;
        auto ops=page.function.getOps<fc::tensor::ProjectionTaskOp>();
        if(!llvm::hasSingleElement(ops))break;
        auto acc=(*ops.begin()).getConfig().getAs<mlir::DictionaryAttr>("acc_reduction");
        if(!acc || acc.get("chain")!=chain)break;
        if(page.deviceTaskDrain || page.function->hasAttr("ftlpu.imem_drain_after"))fail(page);
        --producer;
      }
      if(producer<0 || !p.nodes[producer].gatheredFifo ||
         p.nodes[producer].drainedFifoTile || p.nodes[producer].deviceTaskDrain)fail(n);
    }
    for(const auto &x:n.inputs) {
      auto refs=x.refs.producers();
      if(refs.size()!=1 || refs.begin()->first!=producer)fail(n);
    }
  }
}

// A final page sum has a dedicated FP32 to BF16 conversion. Preserve
// every independent row head through this private, same-shape read. The
// reduction itself, all intermediate groups and the RNE remain separate.
static bool convertsPairedPageSum(Node &src, Node &dst, I producer, bool allowBias=false) {
  if ((!src.projectionPageSum && !(allowBias && src.pairedBiasSum)) || src.pairedPageSum || src.replicateColumns ||
      src.outputs.size()!=1 || src.outputs.front().dtype!="f32" ||
      src.pairedColumnReader<0 || dst.pairedColumnReader!=(src.pairedColumnReader^1) ||
      !dst.function || dst.projectionPageSum || dst.pairedPageSum ||
      dst.inputs.size()!=1 || dst.outputs.size()!=1 ||
      dst.outputs.front().dtype!="bf16" || dst.outputs.front().shape!=src.outputs.front().shape)
    return false;
  const auto &x=dst.inputs.front();
  if (x.external() || x.refs.empty() || x.dtype!="f32" || x.shape!=src.outputs.front().shape)
    return false;
  const auto ref=x.refs.front();
  if (ref.node!=producer || ref.index || ref.output || !x.refs.isWholeProducer(ref,x.size()))
    return false;
  auto ops=dst.function.getOps<fc::kernel::VectorAluOp>();
  if (!llvm::hasSingleElement(ops))return false;
  auto op=*ops.begin();
  return op.getKind()=="multiply" && op.getUseImmediate() && !op.getReduce() &&
      op.getImmediate().convertToFloat()==1.f;
}

// Plan private split-row handoffs before choosing MEM addresses. The
// first head stays in its usual home. The other heads can keep their
// individual homes when a sole adjacent reader consumes the whole result.
static V rowChainUseCounts(Planner &p,const std::vector<Tensor> &results,
                            V *lastReader=nullptr) {
  V uses(p.nodes.size());
  if(lastReader)lastReader->assign(p.nodes.size(),-1);
  auto count=[&](const Tensor &x,I reader) {
    for(auto k:x.refs.producers())if(k.first>=0) {
      ++uses.at(k.first);
      if(lastReader)lastReader->at(k.first)=reader;
    }
  };
  for(I i=0;i<I(p.nodes.size());++i) {
    auto &n=p.nodes[i];
    for(auto &x:n.inputs)count(x,i);
    if(n.materializedView)count(*n.materializedView,-1);
  }
  for(auto &x:results)count(x,-1);
  return uses;
}

// When the consumer doubles the unary FP32 chain count, each old
// half already supplies the first quarter of one pair. The other
// quarter can be read locally without joining the old halves.
static bool subdivideRowChains(const Node &src,const Node &dst,
                               llvm::ArrayRef<I> producer,llvm::ArrayRef<I> consumer) {
  return src.inputs.size()==1 && dst.inputs.size()==1 &&
         src.outputs.size()==1 && dst.outputs.size()==1 &&
         src.outputs[0].shape==dst.outputs[0].shape &&
         producer.size()==2 && consumer.size()==6 &&
         llvm::all_of(producer,[](I v){return v==4;}) &&
         llvm::all_of(consumer,[](I v){return v==4;});
}
// A unary reader can stream two consecutive quarters per head. Each
// half uses the actual two producer queues, in order, on the same SR.
static bool streamQuarterPairs(const Node &src,const Node &dst,
                               llvm::ArrayRef<I> producer,llvm::ArrayRef<I> consumer) {
  return src.inputs.size()==1 && dst.inputs.size()==1 &&
         src.outputs.size()==1 && dst.outputs.size()==1 &&
         src.outputs[0].dtype=="f32" && dst.inputs[0].dtype=="f32" &&
         src.outputs[0].shape==dst.outputs[0].shape &&
         producer.size()==6 && consumer.size()==2 &&
         producer[1]==4 && producer[3]==4 && producer[5]==4 &&
         consumer[0]==4 && consumer[1]==4;
}
// The following reader is outside the window. The physical calendar
// still closes the page and publishes the full producer before that read.
static bool closesSplitWindow(PhysicalGraph &p,I index) {
  if(index<0 || index+1>=I(p.nodes.size()))return false;
  auto &n=p.nodes[index];
  return splitPrefixSlot(n) && n.activationWindow==index-3 &&
         p.nodes[index+1].activationWindow<0 && splitUnaryTail(p,index-3);
}
// Preserve the adjacent reader's scratch even if a later whole operand
// needs the assembled tensor. No peer copy is removed on this path. The
// second consumer reads the ordinary output after its local assembly.
static bool sharedRowChainReader(Planner &p,I next,I last) {
  const auto &src=p.nodes[next-1], &first=p.nodes[next];
  if(src.inputs.size()!=1 || first.inputs.size()!=1 || src.projectionPageSum ||
     (src.activationWindow>=0 && !closesSplitWindow(p,next-1)) ||
     first.activationWindow>=0 ||
     src.outputs.size()!=1 || first.outputs.size()!=1 ||
     first.outputs[0].dtype!="f32" || first.outputs[0].shape!=src.outputs[0].shape)
    return false;
  if(last<=next)return false;
  const auto &later=p.nodes[last];
  if(later.inputs.size()!=2 || later.parallel>=0 || later.activationWindow>=0 ||
     later.pairedColumnReader!=first.pairedColumnReader ||
     later.projectionPageSum || later.materializedView)return false;
  const auto &rhs=later.inputs[1];
  if(rhs.external() || rhs.dtype!="f32" || rhs.shape!=src.outputs[0].shape ||
     rhs.refs.empty())return false;
  const auto ref=rhs.refs.front();
  return ref.node==next-1 && !ref.output && !ref.index &&
         rhs.refs.isWholeProducer(ref,rhs.size());
}

// Use the same logical word proof when selecting a chain and when
// resolving the paired projection's physical input.
static fc::plan::PageSumRegion checkedPageSumRegion(PhysicalGraph &planner,const Tensor &operand,
                                                 I word,I pairIndex,bool opposite) {
  if(opposite && (pairIndex || operand.shape!=V{word,2*word}))
    throw GraphPairedSumRetry("opposite local sum requires exactly one word pair");
  const auto element=[&](I index) {
    // Prove physical E/W order by visiting the logical high word first.
    if(opposite)index=((index/word)^1)*word+index%word;
    const auto r=operand.refs[index];
    return fc::plan::PageSumElement{{r.node,r.output},r.index};
  };
  const auto first=element(pairIndex*2*word);
  const auto &source=planner.nodes.at(first.source.first).outputs.at(first.source.second);
  if (source.dtype=="f32")
    if (auto region=fc::plan::planPageSumRegion(operand.shape,source.shape,word,pairIndex,first,element))
      return *region;
  throw GraphPairedSumRetry("partial sum crosses a producer or changes native FP32 word order");
}

// The second operand may be a subrange of an earlier projection. It
// must name exactly one native pair, in the reader's hemisphere order.
// Only the complete single-use accumulator on the left is carried.
static bool chainsLocalPageSum(Planner &p,I i) {
  const I word=p.target.memory().bytes_per_word;
  auto &src=p.nodes[i-1];
  auto &dst=p.nodes[i];
  if(!p.usedAlternateSumPages || p.pageSumPlacement==PageSumPlacement::Independent ||
     !src.projectionPageSum || !dst.projectionPageSum ||
     src.pairedPageSum || dst.pairedPageSum || src.replicateColumns ||
     src.inputs.size()!=2 || dst.inputs.size()!=2 ||
     src.outputs.size()!=1 || dst.outputs.size()!=1 ||
     dst.inactiveSumSide>=0 || src.inactiveSumSide>=0 ||
     src.activationWindow>=0 || dst.activationWindow>=0 ||
     src.parallel>=0 || dst.parallel>=0 || src.deviceTaskDrain || dst.deviceTaskDrain ||
     src.pairedColumnReader<0 || dst.pairedColumnReader!=(src.pairedColumnReader^1) ||
     src.materializedView || dst.materializedView)return false;
  const auto &lhs=dst.inputs[0], &rhs=dst.inputs[1];
  if(lhs.external() || rhs.external() || lhs.refs.empty() || rhs.refs.empty() ||
     lhs.shape!=V{word,2*word} || rhs.shape!=lhs.shape ||
     src.outputs[0].shape!=lhs.shape || dst.outputs[0].shape!=lhs.shape ||
     lhs.dtype!="f32" || rhs.dtype!="f32" || src.outputs[0].dtype!="f32" ||
     dst.outputs[0].dtype!="f32")return false;
  auto l=lhs.refs.front(),r=rhs.refs.front();
  if(l.node!=i-1 || l.output || l.index || !lhs.refs.isWholeProducer(l,lhs.size()) ||
     r.node<0 || r.node>=i-1 || r.output || r.index<0 || I(rhs.refs.size())!=rhs.size())
    return false;
  auto &owner=p.nodes.at(r.node);
  if(owner.projectionPageFamily<0 || owner.outputs.size()!=1 || !owner.function ||
     !llvm::hasSingleElement(owner.function.getOps<fc::tensor::ProjectionTaskOp>()))return false;
  try {
    const auto view=checkedPageSumRegion(p,rhs,word,0,dst.pairedColumnReader==1);
    return view.source==Key{r.node,r.output} && view.rows==word &&
        residentRowChainPlanes(p,src)==V(9,4) && residentRowChainPlanes(p,dst)==V(9,4);
  } catch(const GraphPairedSumRetry &) {return false;}
}

static std::map<I,I> rowChainReaders(Planner &p,const std::vector<Tensor> &results,
                                      std::set<I> *shared=nullptr) {
  std::map<I,I> readers;
  V last;
  const auto uses=rowChainUseCounts(p,results,&last);
  for(I i=1;i<I(p.nodes.size());++i) {
    auto &src=p.nodes[i-1];
    auto &dst=p.nodes[i];
    if(uses[i-1]==1 && chainsLocalPageSum(p,i)) {
      readers[i]=0;
      continue;
    }
    // Only retain a binary left input if the full right operand
    // already has a producer. Its queues can then be reserved before
    // allocating the left producer's additional output slices.
    if(dst.inputs.size()==2) {
      const auto &rhs=dst.inputs[1];
      if(rhs.external() || rhs.dtype!="f32" || rhs.refs.empty() ||
         dst.activationWindow>=0 || src.activationWindow>=0 ||
         dst.inputs[0].dtype!="f32" || rhs.shape!=dst.inputs[0].shape ||
         dst.outputs.size()!=1 || dst.outputs[0].dtype!="f32") continue;
      auto r=rhs.refs.front();
      if(r.node<0 || r.node>=i-1 || r.output || r.index ||
         !rhs.refs.isWholeProducer(r,rhs.size())) continue;
      const auto &other=p.nodes.at(r.node);
      if(other.outputs.size()!=1 || other.outputs.front().shape!=rhs.shape ||
         other.outputs.front().dtype!="f32" || other.projectionPageSum ||
         other.pairedColumnReader<0 || other.materializedView ||
         (!other.replicateColumns && other.pairedColumnReader!=src.pairedColumnReader)) continue;
    }
    if(dst.inputs.empty() || dst.inputs.size()>2 || src.pairedColumnReader<0 || src.replicateColumns ||
       (src.projectionPageSum && !convertsPairedPageSum(src,dst,i-1)) ||
       dst.projectionPageSum ||
       dst.pairedColumnReader!=(src.pairedColumnReader^1) ||
       src.parallel>=0 || dst.parallel>=0 || src.deviceTaskDrain ||
       src.outputs.size()!=1 || src.outputs[0].dtype!="f32") continue;
    const bool reuse=uses[i-1]==2 && sharedRowChainReader(p,i,last[i-1]);
    if(uses[i-1]!=1 && !reuse)continue;
    const auto a=residentRowChainPlanes(p,src),b=residentRowChainPlanes(p,dst);
    if(reuse && (a.size()!=6 || b.size()!=6 ||
       !llvm::all_of(a,[](I v){return v==4;}) ||
       !llvm::all_of(b,[](I v){return v==4;})))continue;
    if(a.empty() || b.empty() || (a.size()/(1+src.inputs.size())!=b.size()/(1+dst.inputs.size()) &&
       !subdivideRowChains(src,dst,a,b) && !streamQuarterPairs(src,dst,a,b)))continue;
    for(I j=0;j<I(dst.inputs.size());++j) {
      const auto &x=dst.inputs[j];
      if(x.external() || x.dtype!="f32" || x.shape!=src.outputs[0].shape || x.refs.empty())continue;
      auto r=x.refs.front();
      if(r.node==i-1 && !r.output && !r.index && x.refs.isWholeProducer(r,x.size())) {
        readers[i]=j;
        if(shared && reuse)shared->insert(i);
      }
    }
  }
  return readers;
}

// D -> unary seed -> binary(seed,D). The seed reads D locally and
// stages its second half. Only its adjacent opposite-side consumer may
// reuse that staging area. No public or independent reader may need D.
static std::set<I> splitPeerCandidates(Planner &p,const std::vector<Tensor> &outputs,
                                      const std::map<I,I> &previous) {
  if(p.target.streams().streams_per_direction!=32 || p.target.memory().hemispheres!=2)return {};
  const auto uses=rowChainUseCounts(p,outputs);
  std::set<I> result;
  for(auto [i,port]:previous) {
    if(i<2 || port || uses[i-2]!=2 || uses[i-1]!=1 || previous.count(i-1))continue;
    auto &d=p.nodes[i-2], &seed=p.nodes[i-1], &consumer=p.nodes[i];
    auto isolated=[](Node &n) {
      return n.function && !n.materializedView && !n.projectionPageSum &&
          !n.deviceTaskDrain && !n.function->hasAttr("ftlpu.imem_drain_after") &&
          n.activationWindow<0 && n.parallel<0 && !n.projectionVectorMember &&
          !n.recurrent && !n.nativeChunkwiseState && n.outputs.size()==1 &&
          n.outputs.front().dtype=="f32";
    };
    if(!isolated(d) || !isolated(seed) || !isolated(consumer) ||
       !d.replicateColumns || seed.replicateColumns || d.pairedColumnReader<0 ||
       seed.pairedColumnReader!=(d.pairedColumnReader^1) ||
       consumer.pairedColumnReader!=d.pairedColumnReader ||
       seed.inputs.size()!=1 || consumer.inputs.size()!=2 ||
       residentRowChainPlanes(p,seed)!=V{4,4} ||
       residentRowChainPlanes(p,consumer)!=V{4,4,4})continue;
    auto direct=[&](const Tensor &x,I from) {
      if(x.external() || x.refs.empty() || x.shape!=p.nodes[from].outputs[0].shape)return false;
      auto r=x.refs.front();
      return r.node==from && !r.index && !r.output && x.refs.isWholeProducer(r,x.size());
    };
    auto ops=seed.function.getOps<fc::kernel::VectorAluOp>();
    if(llvm::hasSingleElement(ops) && (*ops.begin()).getKind()=="reciprocal" &&
       direct(seed.inputs[0],i-2) && direct(consumer.inputs[0],i-1) &&
       direct(consumer.inputs[1],i-2))result.insert(i);
  }
  return result;
}

// Only a preference: there is no address authorization until Tensor binding.
// Called only for a verified pair of direct readers from splitPeerCandidates.
static bool splitSeedAssemblyCandidate(Planner &p,I i) {
  auto &d=p.nodes[i-2];
  const I word=p.target.memory().bytes_per_word;
  if(word<=0 || word%8 || d.inputs.size()!=1 || d.inputs[0].dtype!="f32" ||
     d.outputs[0].shape!=V{word/2,2*word} || d.inputs[0].shape!=d.outputs[0].shape ||
     residentRowChainPlanes(p,d)!=V{4,4,4,4,4,4})return false;
  auto ops=d.function.getOps<fc::kernel::VectorAluOp>();
  return llvm::hasSingleElement(ops) && (*ops.begin()).getKind()=="add";
}

static void saveTileOrder(Planner &p, mlir::ModuleOp plan,const std::vector<Tensor> &results) {
  verifyAccReductions(p);
  verifySplitRowWindows(p,false);
  mlir::Builder b(&p.context);
  constexpr I nativeImageCapacity=ftlpu::kVxmProgramMaxRuns;
  I commandCount=0;
  Node *lastCompleteTile=nullptr;
  llvm::SmallVector<mlir::Attribute> imageSizes;
  for (auto &node:p.nodes) {
    const I cost=fourMultiplyHeads(p,node)?3:
        fourSigmoidHeads(p,node)?4:node.residentActivationTileCommands;
    if (!cost) continue;
    if (cost>nativeImageCapacity)
      throw std::runtime_error("one resident activation tile exceeds native VXM program capacity");
    if (commandCount+cost>nativeImageCapacity) {
      if (!lastCompleteTile || lastCompleteTile->parallel>=0 || lastCompleteTile->projectionVectorMember)
        throw std::runtime_error("resident activation needs a drained device-task boundary");
      lastCompleteTile->deviceTaskDrain=true;
      imageSizes.push_back(b.getI64IntegerAttr(commandCount));
      commandCount=0;
    }
    commandCount+=cost;
    lastCompleteTile=&node;
  }
  if (!imageSizes.empty()) {
    imageSizes.push_back(b.getI64IntegerAttr(commandCount));
    plan->setAttr("ftlpu.plan.activation_commands_per_task",b.getArrayAttr(imageSizes));
  }
  // Only a complete, publicly returned BF16 projection may rely on
  // diagnostic row pieces. Intermediate consumers need a different contract.
  const auto pieces=p.policies.getAs<mlir::BoolAttr>("ftlpu.native_output_pieces");
  const auto resident=p.policies.getAs<mlir::BoolAttr>("ftlpu.resident_projection_chain");
  const auto &hw=p.target.throughput();
  const I width=hw.mxm_rows;
  const auto paging=fc::target::GraphWeightPaging::resolve(p.target,p.policies);
  const bool requested=resident && resident.getValue();
  bool pairedDrain=pieces && pieces.getValue() && !p.nodes.empty() &&
      p.target.memory().banks_per_slice==2 && p.target.streams().streams_per_direction==32 &&
      hw.mxms_per_hemisphere==2 && hw.mxm_prefill_weight_streams>=2 &&
      hw.mxm_weight_buffers==2 && p.target.supports_mxm_weight_activation_overlap() &&
      paging.overlap && paging.slice_count==8 && results.size()==1 &&
      results[0].dtype=="bf16" && results[0].shape.size()==2 && results[0].shape[0]==width;
  bool keepPages=requested && p.nodes.size()>1;
  I nextKOffset=0;
  mlir::Attribute chainId;
  V pageRows,ends;
  std::set<I> oddEnds;
  std::set<I> waveHeads;
  for (I i=0;i<I(p.nodes.size()) && pairedDrain;++i) {
    auto &page=p.nodes[i];
    if (!page.function) { pairedDrain=false; break; }
    auto tasks=page.function.getOps<fc::tensor::ProjectionTaskOp>();
    if (!llvm::hasSingleElement(tasks)) { pairedDrain=false; break; }
    const auto cfg=(*tasks.begin()).getConfig();
    const auto reduction=cfg.getAs<mlir::DictionaryAttr>("acc_reduction");
    const I cols=cfg.getAs<mlir::IntegerAttr>("n").getInt();
    const bool single=cols==2*width && requested;
    if (!reduction || !reduction.get("chain") ||
        cfg.getAs<mlir::IntegerAttr>("m").getInt()!=width ||
        (!single && (cols!=4*width || cfg.contains("graph_live_output_columns"))) ||
        cfg.contains("resident_product_overlap") || cfg.contains("resident_activation_overlap") ||
        (chainId && chainId!=reduction.get("chain")) || (!requested && !ends.empty())) {
      pairedDrain=false; break;
    }
    chainId=reduction.get("chain");
    const auto k=cfg.getAs<mlir::IntegerAttr>("k").getInt();
    keepPages &= k>0 && k%width==0 && nextKOffset%(2*width)==0 &&
        nextKOffset==reduction.getAs<mlir::IntegerAttr>("first_k").getInt();
    pageRows.push_back((cols/(2*width))*(k/paging.slice_count));
    nextKOffset+=k;
    if(nextKOffset==reduction.getAs<mlir::IntegerAttr>("total_k").getInt()) {
      if(page.outputs.size()!=1 || page.outputs[0].dtype!="bf16")pairedDrain=false;
      ends.push_back(i+1);
      if(k%(2*width))oddEnds.insert(i+1);
      chainId=mlir::Attribute();
      nextKOffset=0;
    }
  }
  pairedDrain &= !chainId && !ends.empty();
  if(pairedDrain)for(const auto &ref:results.front().refs)
    if(ref.output!=0 || !std::binary_search(ends.begin(),ends.end(),ref.node+1)) {
      pairedDrain=false;break;
    }
  keepPages &= pairedDrain;
  if(keepPages) {
    // Keep each ACC reduction indivisible. Join successive output bands
    // while all their live weights fit. Never issue into a live WS phase.
    const I slots=2*(ends.size()>1 ? residentPlaneGroups(paging) : 1);
    I first=0,prev=0;
    waveHeads.insert(0);
    for(I end:ends) {
      auto fits=[&](I start) {
        V sizes(pageRows.begin()+start,pageRows.begin()+end);
        return !packKPages(sizes,slots,paging.rows).empty();
      };
      if(!fits(first) || (prev>first && oddEnds.count(prev))) {
        first=prev;
        if(!fits(first)) {keepPages=false;break;}
        waveHeads.insert(first);
      }
      prev=end;
    }
  }
  if(ends.size()>1 && !keepPages)pairedDrain=false;
  // The program binds a single weight stream per unit, including the
  // final odd group and subsequent projections with a narrower page.
  const bool privatePorts=p.nativeW8SiblingPorts();
  bool reserveSibling=false;
  if(privatePorts)for(auto &node:p.nodes)if(node.function)
    node.function.walk([&](fc::tensor::ProjectionTaskOp t){reserveSibling|=supportsPairedSweep(p,t.getConfig());});
  std::set<I> sharedSeedInputs;
  const auto rowInputs=rowChainReaders(p,results,&sharedSeedInputs);
  const auto exchanges=splitPeerCandidates(p,results,rowInputs);
  llvm::SmallVector<mlir::Attribute> ordered;
  for (auto &n:p.nodes) {
    mlir::NamedAttrList info;
    if(exchanges.count(ordered.size()))
      info.set("prefer_split_peer_rhs",b.getI64IntegerAttr(I(ordered.size())-2));
    if(exchanges.count(ordered.size()) && splitSeedAssemblyCandidate(p,I(ordered.size())))
      info.set("prefer_split_seed_assembly",b.getI64IntegerAttr(I(ordered.size())-2));
    const I current=I(ordered.size());
    if(current>=6 && exchanges.count(current) && splitSeedAssemblyCandidate(p,current) &&
       sharedSeedInputs.count(current-2) && closesSplitWindow(p,current-3))
      info.set("prefer_paired_seed_window",b.getI64IntegerAttr(current-6));
    if(auto it=rowInputs.find(ordered.size());it!=rowInputs.end())
      info.set("previous_row_chain_input",b.getI64IntegerAttr(it->second));
    if(auto planes=residentRowChainPlanes(p,n);!planes.empty())
      info.set("row_chain_planes",b.getDenseI64ArrayAttr(planes));
    info.set("tile",b.getStringAttr(n.name));
    if (auto half=residentHalfRows(p,n))
      info.set("resident_rows_per_head",b.getI64IntegerAttr(half));
    if (fourSigmoidHeads(p,n)) {
      info.set("sigmoid_heads",b.getI64IntegerAttr(4));
      if (fourMultiplyHeads(p,n)) {
        info.set("sigmoid_scratch_planes",b.getDenseI64ArrayAttr({2,4,4,4}));
        info.set("gate_mul_heads",b.getI64IntegerAttr(4));
        // A packed activation page dedicates the high forward SRs to
        // projection ingress. Its products can use both native heads per
        // hemisphere when the concurrent routes have independent planes.
        const bool fullProduct=n.activationWindow<0 || (p.packActivationScales &&
            residentPageRoute(p.nodes.at(n.activationWindow)));
        info.set("product_heads",b.getI64IntegerAttr(fullProduct?4:2));
        if (fullProduct)
          info.set("product_scratch_planes",b.getDenseI64ArrayAttr({4,2,2}));
      } else info.set("sigmoid_scratch_planes",b.getDenseI64ArrayAttr({2,4,4}));
    }
    if (n.deviceTaskDrain) info.set("device_task_drain",b.getUnitAttr());
    info.set("source_index",b.getI64IntegerAttr(n.kernelTileIndex));
    info.set("groups",b.getDenseI64ArrayAttr({n.parallel,n.pointwiseGroup,n.projectionPageFamily,
        n.projectionSolvePeer,n.projectionConvGroup,n.activationBias,n.activationWindow}));
    info.set("vector_member",b.getBoolAttr(n.projectionVectorMember));
    info.set("opens_window",b.getBoolAttr(n.opensActivationWindow));
    if (n.module) {
      info.set("drain",b.getBoolAttr(n.function->hasAttr("ftlpu.imem_drain_after")));
      llvm::SmallVector<mlir::Attribute> policies;
      n.function.walk([&](fc::tensor::ProjectionTaskOp task) {
        mlir::NamedAttrList flags;
        if (auto r=task.getConfig().get("acc_reduction")) flags.set("acc_reduction",r);
        for (auto key:projectionOverlapFlags) if (auto a=task.getConfig().get(key)) flags.set(key,a);
        // Two N groups share the BF16 input. Split the existing eight weight
        // planes into two independent four-plane sweeps, at equal total size.
        const auto &hw=p.target.throughput();
        const auto cfg=task.getConfig();
        if (supportsPairedSweep(p,cfg))
          flags.set("paired_w8_stripes",b.getBoolAttr(true));
        else if (reserveSibling && n.inputs.size()>=2 && n.inputs[1].dtype=="i8")
          flags.set("reserved_sibling_weight",b.getBoolAttr(true));
        // A packed projection has internal BF16 consumers. The two local
        // groups can share one activation read on the last K block when
        // all consumers can select the owning bank of each N word.
        // Result bases are per MXM, fixed across W1 BF16 and W2 FP32.
        // A bank split is a separate decision: only BF16 readers proven
        // below can consume both simultaneous writes directly.
        const bool split=p.splitMxmResults && flags.get("resident_activation_overlap") &&
            flags.get("resident_product_overlap");
        if(split)flags.set("split_mxm_results",b.getBoolAttr(true));
        bool localDrain=(p.packActivationScales || split) && n.inputs[0].external() &&
            flags.get("resident_activation_overlap") && flags.get("paired_w8_stripes") &&
            n.outputs.size()==1 && n.outputs[0].dtype=="bf16" &&
            p.target.memory().banks_per_slice==2;
        if(localDrain) {
          const I id=&n-p.nodes.data();
          bool used=false;
          for(const auto &v:results)for(auto src:v.refs.producers())
            if(src.first==id)localDrain=false;
          for(const auto &reader:p.nodes)for(const auto &v:reader.inputs)
            for(auto src:v.refs.producers())if(src.first==id) {
              used=true;
              if(split && reader.function && reader.function->hasAttr("ftlpu.column_swiglu") &&
                 reader.inputs.size()==2 && p.localColumnPair(reader.inputs[0],reader.inputs[1]))
                continue;
              if(!reader.gatheredFifo && !(reader.mirroredJoin && !reader.module &&
                 v.shape.size()==2 && v.shape[1]<=width))localDrain=false;
            }
          // A terminal projected V uses the existing split-bank output
          // pieces. No internal consumer may assume a contiguous home.
          if(p.exposeValueProjection && split && !used && results.size()==3) {
            for(auto src:results[2].refs.producers())if(src.first==id && !src.second)
              localDrain=used=true;
          }
          localDrain &= used;
        }
        // Result stream IDs are bound for the whole invocation, including
        // the early ACC-only pages and downstream reduction.
        if(p.packActivationScales && flags.get("resident_activation_overlap"))
          flags.set("paired_activation_ports",b.getBoolAttr(true));
        if ((pairedDrain || localDrain) && flags.get("paired_w8_stripes"))
          flags.set("paired_planar_drain",b.getBoolAttr(true));
        if (keepPages) {
          const I page=&n-p.nodes.data();
          flags.set("resident_k_chain",b.getBoolAttr(true));
          if(waveHeads.count(page))flags.set("resident_wave_start",b.getBoolAttr(true));
          if(std::binary_search(ends.begin(),ends.end(),page+1) &&
             page+1<I(p.nodes.size()) && !waveHeads.count(page+1))
            flags.set("resident_join_next",b.getBoolAttr(true));
        }
        policies.push_back(flags.getDictionary(&p.context));
      });
      info.set("projections",b.getArrayAttr(policies));
      llvm::SmallVector<int64_t> solve;
      n.function.walk([&](fc::kernel::VectorAluOp op) {
        solve.push_back(op->hasAttr("solve.projection_overlap"));
      });
      info.set("solve_ports",b.getDenseI64ArrayAttr(solve));
    }
    ordered.push_back(info.getDictionary(&p.context));
  }
  plan->setAttr("ftlpu.plan.tile_order",b.getArrayAttr(ordered));
}

static void restoreTileOrder(Planner &p,std::vector<Tensor> &outputs,mlir::ModuleOp plan) {
  auto order=plan->getAttrOfType<mlir::ArrayAttr>("ftlpu.plan.tile_order");
  const I count=p.nodes.size();
  if (!order || I(order.size())!=count) throw std::runtime_error("incomplete saved tile order");
  std::set<I> seen; V permutation;
  for (auto item:order) {
    auto cfg=llvm::dyn_cast<mlir::DictionaryAttr>(item);
    auto index=cfg ? cfg.getAs<mlir::IntegerAttr>("source_index") : mlir::IntegerAttr{};
    const I id=index ? index.getInt() : -1;
    auto name=cfg ? cfg.getAs<mlir::StringAttr>("tile") : mlir::StringAttr{};
    if (id<0 || id>=count || !seen.insert(id).second || !name || name.getValue()!=p.nodes[id].name)
      throw std::runtime_error("invalid tile identity in saved Plan");
    permutation.push_back(id);
  }
  applyGraphOrder(p,outputs,permutation);
  mlir::Builder b(&p.context);
  bool hasPaired=false, hasReservation=false, missingReservation=false;
  const bool privatePorts=p.nativeW8SiblingPorts();
  for (auto [i,n]:llvm::enumerate(p.nodes)) {
    auto cfg=llvm::cast<mlir::DictionaryAttr>(order[i]);
    auto fail=[&] { throw std::runtime_error("invalid saved overlap constraints at "+n.name); };
    auto flag=[&](llvm::StringRef key) {
      auto value=cfg.getAs<mlir::BoolAttr>(key); if (!value) fail(); return value.getValue();
    };
    auto groups=cfg.getAs<mlir::DenseI64ArrayAttr>("groups");
    if (!groups || groups.size()!=7) fail();
    unsigned field=0;
    for (auto *slot:{&n.parallel,&n.pointwiseGroup,&n.projectionPageFamily,&n.projectionSolvePeer,
                     &n.projectionConvGroup,&n.activationBias,&n.activationWindow}) {
      auto id=groups[field++]; if (id < -1 || id>=count) fail(); *slot=id;
    }
    n.projectionVectorMember=flag("vector_member");
    n.opensActivationWindow=flag("opens_window");
    for (const auto &input:n.inputs) for (auto key:input.refs.producers())
      if (key.first>=I(i)) fail();
    if (!n.module) continue;
    if(cfg.contains("row_chain_planes")) {
      auto attr=cfg.getAs<mlir::DenseI64ArrayAttr>("row_chain_planes");
      const auto expected=residentRowChainPlanes(p,n,attr && attr.size()>3);
      if(!attr || expected.empty() || attr.asArrayRef()!=llvm::ArrayRef<I>(expected))fail();
      n.function->setAttr("ftlpu.row_chain_planes",attr);
    }
    n.deviceTaskDrain=cfg.contains("device_task_drain");
    if (cfg.contains("resident_rows_per_head")) {
      auto half=cfg.getAs<mlir::IntegerAttr>("resident_rows_per_head");
      if (!half || half.getInt()<=0 || half.getInt()!=residentHalfRows(p,n)) fail();
      auto &gate=p.nodes.at(n.inputs[0].refs.front().node);
      if (cfg.contains("sigmoid_heads")) {
        auto heads=cfg.getAs<mlir::IntegerAttr>("sigmoid_heads");
        auto ports=cfg.getAs<mlir::DenseI64ArrayAttr>("sigmoid_scratch_planes");
        if (!heads || heads.getInt()!=4 || !fourSigmoidHeads(p,n) || !ports) fail();
        gate.function->setAttr("ftlpu.sigmoid_heads",heads);
        if (cfg.contains("gate_mul_heads")) {
          auto mul=cfg.getAs<mlir::IntegerAttr>("gate_mul_heads");
          auto product=cfg.getAs<mlir::IntegerAttr>("product_heads");
          auto scratch=cfg.getAs<mlir::DenseI64ArrayAttr>("product_scratch_planes");
          if (!fourMultiplyHeads(p,n) || !mul || mul.getInt()!=4 ||
              ports.asArrayRef()!=llvm::ArrayRef<int64_t>({2,4,4,4}) ||
              !product || (product.getInt()!=(n.activationWindow<0?4:2) &&
              !(product.getInt()==4 && n.activationWindow>=0 && p.packActivationScales &&
                residentPageRoute(p.nodes.at(n.activationWindow))))) fail();
          gate.function->setAttr("ftlpu.gate_mul_heads",mul);
          if (product.getInt()==4) {
            if (!scratch || scratch.asArrayRef()!=llvm::ArrayRef<int64_t>({4,2,2})) fail();
            n.function->setAttr("ftlpu.product_heads",product);
          } else if (scratch) fail();
          n.residentActivationTileCommands=3;
        } else {
          if (ports.asArrayRef()!=llvm::ArrayRef<int64_t>({2,4,4}) ||
              cfg.contains("product_heads") || cfg.contains("product_scratch_planes")) fail();
          n.residentActivationTileCommands=4;
        }
      }
      gate.function->setAttr("ftlpu.resident_rows_per_head",half);
      n.function->setAttr("ftlpu.resident_rows_per_head",half);
    }
    if (n.deviceTaskDrain && (!n.residentActivationTileCommands || n.parallel>=0 || n.projectionVectorMember))
      fail();
    if (flag("drain")) n.function->setAttr("ftlpu.imem_drain_after",b.getUnitAttr());
    else n.function->removeAttr("ftlpu.imem_drain_after");
    auto projections=cfg.getAs<mlir::ArrayAttr>("projections");
    auto solve=cfg.getAs<mlir::DenseI64ArrayAttr>("solve_ports");
    if (!projections || !solve) fail();
    size_t index=0;
    n.function.walk([&](fc::tensor::ProjectionTaskOp task){
      if (index>=projections.size()) fail();
      auto saved=llvm::dyn_cast<mlir::DictionaryAttr>(projections[index++]); if (!saved) fail();
      mlir::NamedAttrList attrs(task.getConfig());
      if (!saved || saved.get("acc_reduction")!=attrs.get("acc_reduction")) fail();
      const auto paired=saved.getAs<mlir::BoolAttr>("paired_w8_stripes");
      const auto reserved=saved.getAs<mlir::BoolAttr>("reserved_sibling_weight");
      const bool w8=n.inputs.size()>=2 && n.inputs[1].dtype=="i8";
      if (paired && (!paired.getValue() || reserved || !supportsPairedSweep(p,task.getConfig())))
        fail();
      if (reserved && (!reserved.getValue() || !privatePorts || !w8)) fail();
      const auto split=saved.getAs<mlir::BoolAttr>("split_mxm_results");
      if(bool(split)!=p.splitMxmResults || (split && (!split.getValue() ||
         !w8 || !saved.contains("resident_product_overlap") ||
         !saved.contains("resident_activation_overlap") || saved.contains("paired_activation_ports"))))
        throw std::runtime_error("inconsistent disjoint MXM result ports in saved Plan");
      hasPaired|=bool(paired);
      hasReservation|=bool(reserved);
      missingReservation|=w8 && !paired && !reserved;
      for (auto key:projectionOverlapFlags) attrs.erase(key);
      for (auto a:saved) {
        if (a.getName().getValue()=="acc_reduction") continue;
        if (!llvm::is_contained(projectionOverlapFlags,a.getName().getValue()) || !llvm::isa<mlir::BoolAttr>(a.getValue())) fail();
        attrs.set(a.getName(),a.getValue());
      }
      task->setAttr("config",attrs.getDictionary(&p.context));
    });
    if (index!=projections.size()) fail();
    index=0;
    n.function.walk([&](fc::kernel::VectorAluOp op){
      if (index>=size_t(solve.size())) fail();
      auto active=solve[index++]; if (active!=0 && active!=1) fail();
      if (active) op->setAttr("solve.projection_overlap",b.getBoolAttr(true));
      else op->removeAttr("solve.projection_overlap");
    });
    if (index!=size_t(solve.size())) fail();
  }
  if ((hasReservation && !hasPaired) || (privatePorts && hasPaired && missingReservation))
    throw std::runtime_error("inconsistent sibling weight ports in saved Plan; return to planning");
  if (auto sizes=plan->getAttrOfType<mlir::ArrayAttr>("ftlpu.plan.activation_commands_per_task")) {
    llvm::SmallVector<I> observed;
    I commands=0;
    for (const auto& n:p.nodes) {
      commands+=n.residentActivationTileCommands;
      if (n.deviceTaskDrain) {observed.push_back(commands); commands=0;}
    }
    observed.push_back(commands);
    if (sizes.size()!=observed.size()) throw std::runtime_error("inconsistent saved task count");
    for (auto [size,cost]:llvm::zip(sizes,observed)) {
      auto n=llvm::dyn_cast<mlir::IntegerAttr>(size);
      if (!n || n.getInt()!=cost || cost<=0 || uint64_t(cost)>ftlpu::kVxmProgramMaxRuns)
        throw std::runtime_error("saved device task exceeds or disagrees with its native VXM budget");
    }
  }
  verifyAccReductions(p,true);
  // Only check requested handoffs, after restoring all parallel groups,
  // activation windows and drains. Older Plans can omit this optimization.
  std::set<I> shared;
  const auto rowInputs=rowChainReaders(p,outputs,&shared);
  // Absent on older Plans. Recompute after restoring all task boundaries.
  const auto exchanges=splitPeerCandidates(p,outputs,rowInputs);
  for(I i=0;i<count;++i) {
    auto cfg=llvm::cast<mlir::DictionaryAttr>(order[i]);
    auto &n=p.nodes[i];
    if(cfg.contains("previous_row_chain_input")) {
      auto prev=cfg.getAs<mlir::IntegerAttr>("previous_row_chain_input");
      auto it=rowInputs.find(i);
      // Validate the type before extracting a signed 64-bit index.
      if(n.projectionPageSum && (!prev || !prev.getType().isSignlessInteger(64)))
        throw std::runtime_error("invalid saved page sum operand at "+n.name);
      if(!n.module || !prev || it==rowInputs.end() || it->second!=prev.getInt() || !i)
        throw std::runtime_error("invalid saved overlap constraints at "+n.name);
      auto &src=p.nodes[i-1];
      auto a=src.function->getAttrOfType<mlir::DenseI64ArrayAttr>("ftlpu.row_chain_planes");
      auto z=n.function->getAttrOfType<mlir::DenseI64ArrayAttr>("ftlpu.row_chain_planes");
      if(!a || !z || src.deviceTaskDrain)throw std::runtime_error("invalid saved overlap constraints at "+n.name);
      // Paired sums retain all three auxiliary FP32 quarters. A shared
      // unary seed likewise needs four heads on both ends of the edge.
      if(n.projectionPageSum && (a.size()!=9 || z.size()!=9))
        throw std::runtime_error("invalid saved page sum row chains at "+n.name);
      if(shared.count(i) && (a.size()!=6 || z.size()!=6))
        throw std::runtime_error("invalid saved overlap constraints at "+n.name);
      if(a.size()/(src.inputs.size()+1)!=z.size()/(n.inputs.size()+1)) {
        if(subdivideRowChains(src,n,a.asArrayRef(),z.asArrayRef()))
          n.function->setAttr("ftlpu.subdivide_row_chains",b.getUnitAttr());
        else if(streamQuarterPairs(src,n,a.asArrayRef(),z.asArrayRef()))
          n.function->setAttr("ftlpu.stream_quarter_pairs",b.getUnitAttr());
        else throw std::runtime_error("invalid saved overlap constraints at "+n.name);
      }
      n.function->setAttr("ftlpu.previous_row_chain_input",prev);
      src.function->setAttr(shared.count(i) ? "ftlpu.share_row_chain_output" :
                            "ftlpu.keep_row_chain_output",b.getUnitAttr());
    }
    n.preferSplitPeerRhs=false;
    n.preferSplitSeedAssembly=false;
    if(cfg.contains("prefer_split_seed_assembly")) {
      auto source=cfg.getAs<mlir::IntegerAttr>("prefer_split_seed_assembly");
      if(!source || source.getInt()!=i-2 || !cfg.contains("prefer_split_peer_rhs") ||
         !exchanges.count(i) || !splitSeedAssemblyCandidate(p,i))
        throw std::runtime_error("invalid saved split seed assembly at "+n.name);
      auto shapes=p.nodes[i-2].function->getAttrOfType<mlir::DenseI64ArrayAttr>("ftlpu.row_chain_planes");
      if(!shapes || shapes.size()!=6 || !llvm::all_of(shapes.asArrayRef(),[](I x){return x==4;}))
        throw std::runtime_error("invalid saved split seed quarters at "+n.name);
      n.preferSplitSeedAssembly=true;
    }
    n.preferPairedSeedWindow=false;
    if(cfg.contains("prefer_paired_seed_window")) {
      auto page=cfg.getAs<mlir::IntegerAttr>("prefer_paired_seed_window");
      if(!page || !page.getType().isSignlessInteger(64) || i<6 ||
         page.getInt()!=i-6 || !n.preferSplitSeedAssembly ||
         !shared.count(i-2) || !closesSplitWindow(p,i-3) ||
         !p.nodes[i-2].function->hasAttr("ftlpu.previous_row_chain_input"))
        throw std::runtime_error("invalid saved paired seed window at "+n.name);
      n.preferPairedSeedWindow=true;
    }
    if(!cfg.contains("prefer_split_peer_rhs"))continue;
    auto from=cfg.getAs<mlir::IntegerAttr>("prefer_split_peer_rhs");
    auto prev=cfg.getAs<mlir::IntegerAttr>("previous_row_chain_input");
    if(!from || from.getInt()!=i-2 || !prev || prev.getInt()!=0 || !exchanges.count(i))
      throw std::runtime_error("invalid saved split peer RHS at "+n.name);
    auto &seed=p.nodes[i-1];
    auto planes=seed.function->getAttrOfType<mlir::DenseI64ArrayAttr>("ftlpu.row_chain_planes");
    auto inputs=n.function->getAttrOfType<mlir::DenseI64ArrayAttr>("ftlpu.row_chain_planes");
    if(!planes || planes.size()!=2 || !inputs || inputs.size()!=3 ||
       !seed.function->hasAttr("ftlpu.keep_row_chain_output"))
      throw std::runtime_error("invalid saved split peer heads at "+n.name);
    n.preferSplitPeerRhs=true;
  }
  verifySplitRowWindows(p,true);
}

// Keep independent accumulator waves together before reducing their outputs.
// The order within each wave and within each FP32 sum must stay unchanged.
static void orderTerminalPageSums(Planner &p,std::vector<Tensor> &results) {
  if(!p.usedAlternateSumPages || !p.usedRemainderRows || results.size()!=1 ||
     results[0].external() || results[0].dtype!="bf16")return;
  const I count=p.nodes.size();
  const auto uses=rowChainUseCounts(p,results);
  std::vector<V> groups;
  V assigned(count);
  I first=count;
  for(I i=1;i<count;++i) {
    auto &cast=p.nodes[i];
    if(!convertsPairedPageSum(p.nodes[i-1],cast,i-1))continue;
    V chain{i};
    assigned[i]=1;
    for(I j=i-1;j>=0;) {
      auto &sum=p.nodes[j];
      if(!sum.projectionPageSum)break;
      if(assigned[j] || uses[j]!=1 || !sum.function || sum.pairedPageSum ||
         sum.replicateColumns || sum.pairedColumnReader<0 || sum.inputs.size()!=2 ||
         sum.outputs.size()!=1 || sum.outputs.front().dtype!="f32" ||
         sum.outputs.front().shape!=cast.outputs.front().shape)return;
      auto &x=sum.inputs.front();
      if(x.external() || x.refs.empty() || x.dtype!="f32" ||
         x.shape!=sum.outputs.front().shape)return;
      assigned[j]=1;
      first=std::min(first,j);
      chain.push_back(j);
      const auto ref=x.refs.front();
      if(ref.node<0 || ref.node>=j)return;
      if(!p.nodes[ref.node].projectionPageSum)break;
      if(ref.output || ref.index || !x.refs.isWholeProducer(ref,x.size()))return;
      j=ref.node;
    }
    if(chain.size()<3)return;
    std::reverse(chain.begin(),chain.end());
    groups.push_back(std::move(chain));
  }
  if(groups.size()<2)return;
  V order;
  for(I i=0;i<first;++i)order.push_back(i);
  I waves=0;
  V independentSuffix;
  for(I i=first;i<count;++i) {
    auto &n=p.nodes[i];
    if(!n.function || n.recurrent || n.deviceTaskDrain || n.drainedFifoTile ||
       n.parallel>=0 || n.activationWindow>=0 || n.opensActivationWindow ||
       n.projectionVectorMember || n.projectionConvGroup>=0 || n.projectionSolvePeer>=0 ||
       n.function->hasAttr("ftlpu.imem_drain_after"))return;
    if(assigned[i])continue;
    auto tasks=n.function.getOps<fc::tensor::ProjectionTaskOp>();
    if(!llvm::hasSingleElement(tasks) || n.inputs.size()!=2 ||
       n.inputs[0].external() || !n.inputs[1].external() || n.inputs[1].dtype!="i8")return;
    auto reduction=(*tasks.begin()).getConfig().getAs<mlir::DictionaryAttr>("acc_reduction");
    if(!reduction)return;
    ++waves;
    // Both K groups in this last N word must have their activation
    // words before either half starts. Leave the earlier reductions
    // unblocked, and keep the complete shared ACC chain together.
    if(p.usedUnequalTails && n.independentActivationSides)
      independentSuffix.push_back(i);
    else order.push_back(i);
  }
  if(!waves)return;
  order.insert(order.end(),independentSuffix.begin(),independentSuffix.end());
  for(const auto &group:groups)order.insert(order.end(),group.begin(),group.end());
  if(I(order.size())!=count)return;
  V position(count,-1);
  for(I i=0;i<count;++i) {
    if(position[order[i]]>=0)return;
    position[order[i]]=i;
  }
  for(I i=first;i<count;++i) {
    const auto available=[&](const Tensor &x) {
      for(auto k:x.refs.producers())
        if(k.first>=0 && position.at(k.first)>=position[i])return false;
      return true;
    };
    auto &n=p.nodes[i];
    if(!llvm::all_of(n.inputs,available) ||
       (n.materializedView && !available(*n.materializedView)))return;
  }
  applyGraphOrder(p,results,order);
}
