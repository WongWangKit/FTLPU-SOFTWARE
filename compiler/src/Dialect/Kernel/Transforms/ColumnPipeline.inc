// Tall W1 operands are split into mirrored K words before placement. Keep
// those argument bindings ahead of every projection and distinguish them
// from the similarly shaped, but internally produced, inputs to W2.
static bool columnArgumentWord(const Planner &p,const Node &n) {
  return p.directColumnRows && !n.module && n.mirroredJoin && n.outputs.size()==1 &&
      n.inputs.size()==1 && n.inputs.front().external() && n.inputs.front().dtype=="bf16" &&
      n.inputs.front().shape==V{p.columnRows(),p.target.memory().bytes_per_word} &&
      n.outputs.front().shape==n.inputs.front().shape && n.outputs.front().dtype=="bf16";
}
static bool columnArgumentInput(const Planner &p,const Tensor &input) {
  if(input.external())return true;
  if(!p.directColumnRows || input.refs.empty())return false;
  for(auto src:input.refs.producers())
    if(src.first<0 || src.second || !columnArgumentWord(p,p.nodes.at(src.first)))return false;
  return true;
}
// Check both the argument words and the uses of a split BF16 return. A
// saved order must not turn an internal W2 input into a local W1 drain.
static bool localColumnDrain(const Planner &p,const Node &n,
                             const std::vector<Tensor> &results,bool split) {
  if(!(p.packActivationScales || split) || n.inputs.empty() ||
     n.outputs.size()!=1 || n.outputs[0].dtype!="bf16" ||
     p.target.memory().banks_per_slice!=2 || !columnArgumentInput(p,n.inputs[0]))return false;
  const I id=&n-p.nodes.data(),width=p.target.throughput().mxm_rows;
  bool local=true,used=false;
  for(const auto &v:results)for(auto src:v.refs.producers())
    if(src.first==id)local=false;
  for(const auto &reader:p.nodes)for(const auto &v:reader.inputs)
    for(auto src:v.refs.producers())if(src.first==id) {
      used=true;
      if(split && reader.function && reader.function->hasAttr("ftlpu.column_swiglu") &&
         reader.inputs.size()==2 && p.localColumnPair(reader.inputs[0],reader.inputs[1]))
        continue;
      if(!reader.gatheredFifo && !(reader.mirroredJoin && !reader.module &&
         v.shape.size()==2 && v.shape[1]<=width))local=false;
    }
  // A terminal projected V uses the existing split-bank output pieces.
  // No internal consumer may assume a contiguous home.
  if(p.exposeValueProjection && split && !used && results.size()==3)
    for(auto src:results[2].refs.producers())if(src.first==id && !src.second)return true;
  return local && used;
}
static I columnChainEnd(Planner &p,I begin,bool inputExternal) {
    auto &nodes=p.nodes;
    const I count=nodes.size();
    mlir::StringAttr name;
    I next=0,total=0;
    for(I i=begin;i<count;++i) {
      auto &n=nodes[i];
      if(!n.function || n.inputs.size()!=2 || columnArgumentInput(p,n.inputs[0])!=inputExternal ||
         n.inputs[0].dtype!="bf16" || !n.inputs[1].external() || n.inputs[1].dtype!="i8")return -1;
      auto tasks=n.function.getOps<fc::tensor::ProjectionTaskOp>();
      if(!llvm::hasSingleElement(tasks))return -1;
      auto cfg=(*tasks.begin()).getConfig();
      auto acc=cfg.getAs<mlir::DictionaryAttr>("acc_reduction");
      if(!acc)return -1;
      auto c=acc.getAs<mlir::StringAttr>("chain");
      auto k=cfg.getAs<mlir::IntegerAttr>("k");
      auto m=cfg.getAs<mlir::IntegerAttr>("m");
      auto start=acc.getAs<mlir::IntegerAttr>("first_k");
      auto extent=acc.getAs<mlir::IntegerAttr>("total_k");
      if(!c || !k || !m || !start || !extent || m.getInt()!=p.columnRows() || k.getInt()<=0)return -1;
      if(!name){name=c;total=extent.getInt();}
      if(name!=c || start.getInt()!=next || extent.getInt()!=total || k.getInt()>total-next)return -1;
      next+=k.getInt();
      if(next==total)return i;
    }
    return -1;
  }

// Two independent resident invocations can share a page epoch. The graph
// order only offers candidates. The physical calendar serializes their
// actual MEM, VXM and SR usage and retains all page fences.
static bool localColumnCandidate(Planner &p,I i) {
  auto &n=p.nodes.at(i);
  const I word=p.target.memory().bytes_per_word;
  return p.pipelinedColumns && p.localColumnInputs && n.function &&
         n.function->hasAttr("ftlpu.column_swiglu") && n.inputs.size()==2 &&
         p.localColumnPair(n.inputs[0],n.inputs[1]) &&
         n.outputs.size()==1 && n.outputs.front().shape==V{p.columnRows(),word};
}

// A complete ACC reduction is indivisible. Move whole independent chains,
// never a partial, and keep all scoreboarding in the physical calendar.
// Pick W1 producers by first use of their actual slices, including carry
// words spanning the packed boundary. A ready W2 group can own a window
// as soon as both its activation words and its predecessor are available.
static void orderColumnPipeline(Planner &p,std::vector<Tensor> &results) {
  if (!p.columnPipeline || !p.columnStreams || !p.mxmBufferOverlap ||
      p.target.streams().streams_per_direction!=32 ||
      p.target.throughput().mxms_per_hemisphere!=2) return;
  auto &nodes=p.nodes;
  const I count=nodes.size(),word=p.target.memory().bytes_per_word;
  std::map<I,I> starts;
  I ingress=0;
  while(ingress<count && columnArgumentWord(p,nodes[ingress]))++ingress;
  I first=ingress;
  while(first<count) {
    I end=columnChainEnd(p,first,true);
    if(end<0)break;
    starts[end]=first;
    first=end+1;
  }
  if(starts.size()<2)return;
  V products;
  for(I i=0;i<count;++i) {
    auto &n=nodes[i];
    if(n.parallel>=0 || n.pointwiseGroup>=0 || n.activationWindow>=0 || n.opensActivationWindow ||
       n.recurrent || n.nativeChunkwiseState || n.deviceTaskDrain || n.drainedFifoTile ||
       n.projectionVectorMember || n.projectionConvGroup>=0 || n.projectionSolvePeer>=0 ||
       (n.function && n.function->hasAttr("ftlpu.imem_drain_after")))return;
    if(n.function && n.function->hasAttr("ftlpu.column_swiglu")) {
      if(n.residentActivationTileCommands!=p.gateFrames() || n.inputs.size()!=2 ||
         n.outputs.size()!=1 || n.outputs.front().shape.size()!=2 ||
         n.outputs.front().shape[0]!=p.columnRows() || n.outputs.front().shape[1]<=0 ||
         n.outputs.front().shape[1]>word)return;
      products.push_back(i);
    }
  }
  if(products.size()<2 || products.front()<first)return;
  I down=products.back()+1;
  while(down<count && !nodes[down].function)++down;
  if(columnChainEnd(p,down,false)<0)return;
  auto refs=[&](I id,auto visit) {
    auto each=[&](const Tensor &t){
      for(auto source:t.refs.producers())if(source.first>=0)visit(source.first);
    };
    for(auto &t:nodes[id].inputs)each(t);
    if(nodes[id].materializedView)each(*nodes[id].materializedView);
  };
  V demand;
  std::set<I> unique;
  for(I i=first;i<down;++i) {
    auto &n=nodes[i];
    if(n.function && !n.function->hasAttr("ftlpu.column_swiglu"))return;
    if(!n.function && !(n.gatheredFifo || n.mirroredJoin || n.materializedView || n.fifoTileTrain))return;
    refs(i,[&](I src){if(src<first && unique.insert(src).second)demand.push_back(src);});
  }
  if(demand.size()!=starts.size() ||
      !llvm::all_of(demand,[&](I end){return starts.count(end);}))return;
  V order,position(count,-1);
  std::vector<Key> windows;
  auto append=[&](I id){
    if(position[id]>=0)return;
    position[id]=order.size();order.push_back(id);
  };
  auto chain=[&](I end){for(I i=starts.at(end);i<=end;++i)append(i);};
  for(I i=0;i<ingress;++i)append(i);
  for(I i=first;i<products.back()+1;++i) {
    refs(i,[&](I src){if(src<first && position[src]<0)chain(src);});
    if(nodes[i].function && nodes[i].outputs.front().shape[1]==word) {
      const I end=columnChainEnd(p,down,false);
      bool ready=end>=down;
      for(I j=down;ready && j<=end;++j)
        refs(j,[&](I src){if(position[src]<0)ready=false;});
      I anchor=-1;
      if(ready) {
        while(down<=end)append(down++);
        anchor=end;
      } else {
        for(I e:demand)if(position[e]<0){chain(e);anchor=e;break;}
      }
      if(anchor>=0) {
        const I a=position[anchor];
        windows.emplace_back(a,I(order.size()));
        if(starts.count(anchor) && i<products.back() && localColumnCandidate(p,i) && localColumnCandidate(p,i+1)) {
          bool independent=true;
          refs(i+1,[&](I src){if(position[src]<0 || position[src]>=a)independent=false;});
          if(independent) {
            append(i++);
            windows.emplace_back(a,I(order.size()));
          }
        }
      }
    }
    append(i);
  }
  if(windows.empty())return;
  for(I i=0;i<count;++i)append(i);
  if(I(order.size())!=count)return;
  for(I i=0;i<count;++i) {
    bool legal=true;
    refs(i,[&](I src){if(position[src]>=position[i])legal=false;});
    if(!legal)return;
  }
  for(auto [a,b]:windows) {
    bool independent=true;
    refs(order[b],[&](I src){if(position[src]>=a)independent=false;});
    if(!independent)return;
  }
  applyGraphOrder(p,results,order);
  for(auto &n:nodes)if(n.function)
    for(auto task:n.function.getOps<fc::tensor::ProjectionTaskOp>()) {
      mlir::NamedAttrList cfg(task.getConfig());
      cfg.set("resident_product_overlap",mlir::BoolAttr::get(&p.context,true));
      cfg.set("resident_activation_overlap",mlir::BoolAttr::get(&p.context,true));
      task->setAttr("config",cfg.getDictionary(&p.context));
    }
  for(auto [page,product]:windows) {
    nodes[page].opensActivationWindow=true;
    nodes[product].activationWindow=page;
  }
}

// Revalidate window ownership after restoring a supplied tile order. A
// policy alone does not require a match on a smaller graph.
static void verifyColumnWindows(Planner &p) {
  if(!p.columnPipeline)return;
  auto &nodes=p.nodes;
  const I count=nodes.size(),word=p.target.memory().bytes_per_word;
  const auto column=[](auto &n) {
    return n.function && n.function->hasAttr("ftlpu.column_swiglu");
  };
  bool selected=false;
  for(I i=0;i<count;++i)
    if(column(nodes[i]) && (nodes[i].activationWindow>=0 ||
                            (i>0 && nodes[i-1].opensActivationWindow)))selected=true;
  if(!selected)return;
  const auto fail=[] { throw std::runtime_error("invalid VXM column projection window"); };
  for(I i=0;i<count;++i) {
    auto &n=nodes[i];
    if(n.opensActivationWindow &&
       (i+1==count || nodes[i+1].activationWindow!=i || !column(nodes[i+1])))fail();
    const I anchor=n.activationWindow;
    if(anchor<0)continue;
    if(anchor>=i || !column(n) || !nodes[anchor].opensActivationWindow ||
       (anchor+1!=i && !(anchor+2==i && nodes[i-1].activationWindow==anchor &&
                          localColumnCandidate(p,i-1) && localColumnCandidate(p,i))) ||
       n.function->hasAttr("ftlpu.imem_drain_after") ||
       n.residentActivationTileCommands!=p.gateFrames() || n.deviceTaskDrain || n.parallel>=0 ||
       n.inputs.size()!=2 || n.outputs.size()!=1 || n.outputs.front().shape!=V{p.columnRows(),word})fail();
    auto check=[&](const Tensor &value) {
      for(auto k:value.refs.producers())if(k.first>=anchor)fail();
    };
    for(auto &value:n.inputs)check(value);
    if(n.materializedView)check(*n.materializedView);
    for(I j=anchor;j>=0;--j) {
      auto &page=nodes[j];
      if(!page.function || page.deviceTaskDrain || page.parallel>=0 || page.inputs.size()!=2 ||
         page.function->hasAttr("ftlpu.imem_drain_after"))fail();
      auto ops=page.function.getOps<fc::tensor::ProjectionTaskOp>();
      if(!llvm::hasSingleElement(ops))fail();
      auto cfg=(*ops.begin()).getConfig();
      for(auto flag:{"resident_product_overlap","resident_activation_overlap"}) {
        auto attr=cfg.getAs<mlir::BoolAttr>(flag);
        if(!attr || !attr.getValue())fail();
      }
      auto acc=cfg.getAs<mlir::DictionaryAttr>("acc_reduction");
      if(!acc || !acc.getAs<mlir::IntegerAttr>("first_k"))fail();
      if(!acc.getAs<mlir::IntegerAttr>("first_k").getInt()) {
        if(columnChainEnd(p,j,columnArgumentInput(p,page.inputs.front()))!=anchor)fail();
        break;
      }
      if(j==0)fail();
    }
  }
}
