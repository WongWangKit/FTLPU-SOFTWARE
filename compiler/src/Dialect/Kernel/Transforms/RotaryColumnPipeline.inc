// Keep W8 reduction chains indivisible. For each completed set of N
// columns, form a topological list of its head consumers, including the
// real FIFO captures for heads straddling a packed word. The split-return
// policy may issue independent rows alongside nonterminal K pages too.
static bool qkRows(Node &n) {
  return n.function && n.function->hasAttrOfType<mlir::UnitAttr>("ftlpu.column_rows") &&
         !n.function->hasAttr("ftlpu.imem_drain_after") && !n.deviceTaskDrain &&
         n.parallel<0 && !n.recurrent && !n.nativeChunkwiseState;
}
static void orderRotaryColumns(Planner &p,std::vector<Tensor> &results) {
  if(!p.columnQK || !p.mxmBufferOverlap)return;
  auto &nodes=p.nodes;
  const I count=nodes.size();
  V order,position(count,-1);
  std::vector<Key> windows;
  auto sources=[&](I i,auto visit) {
    auto each=[&](const Tensor &t){
      for(auto src:t.refs.producers())if(src.first>=0)visit(src.first);
    };
    for(auto &t:nodes[i].inputs)each(t);
    if(nodes[i].materializedView)each(*nodes[i].materializedView);
  };
  auto append=[&](I i){
    if(position[i]>=0)return;
    position[i]=order.size();order.push_back(i);
  };
  for(auto &n:nodes)
    if(n.parallel>=0 || n.pointwiseGroup>=0 || n.activationWindow>=0 ||
       n.opensActivationWindow || n.recurrent || n.nativeChunkwiseState ||
       n.deviceTaskDrain || n.drainedFifoTile || n.projectionVectorMember ||
       n.projectionConvGroup>=0 || n.projectionSolvePeer>=0)return;
  // Pool complete independent external ACC chains in projection order.
  // The same ready-list below now reaches across the Q/K/V boundaries.
  if(p.streamValueProjection) {
    V pages,post;
    for(I j=0;j<count;) {
      I last=columnChainEnd(p,j,true);
      if(last>=j) {
        for(;j<=last;++j) {
          if(nodes[j].function->hasAttr("ftlpu.imem_drain_after"))return;
          pages.push_back(j);
        }
      } else {
        auto &n=nodes[j];
        if(!qkRows(n) && (n.function || !(n.gatheredFifo || n.mirroredJoin)))return;
        post.push_back(j++);
      }
    }
    if(pages.empty() || post.empty())return;
    pages.insert(pages.end(),post.begin(),post.end());
    applyGraphOrder(p,results,pages);
  }
  for(I i=0;i<count;) {
    V ends;
    I first=i;
    while(i<count) {
      I end=columnChainEnd(p,i,true);
      if(end<0)break;
      ends.push_back(end);
      i=end+1;
    }
    if(ends.size()<2) {append(first);i=first+1;continue;}
    // A drain or a foreign kernel ends this permutation domain.
    I limit=i;
    V ready(count,-1);
    for(I j=first;j<i;++j)ready[j]=j;
    for(;limit<count;++limit) {
      auto &n=nodes[limit];
      if(!qkRows(n) && (n.function || !(n.gatheredFifo || n.mirroredJoin)))break;
      sources(limit,[&](I j){ready[limit]=std::max(ready[limit],ready[j]);});
    }
    for(I j=first;j<=ends.front();++j)append(j);
    for(size_t page=1;page<ends.size();++page) {
      I begin=order.size();
      auto visit=[&](auto &self,I j)->void {
        if(j<i || position[j]>=0)return;
        sources(j,[&](I src){self(self,src);});
        append(j);
      };
      // The final BF16 add joins both RoPE products. Schedule its parents
      // first, so the normalized head need not live until all heads finish.
      for(I j=i;j<limit;++j)if(ready[j]<=ends[page-1] && qkRows(nodes[j])) {
        auto ops=nodes[j].function.getOps<fc::kernel::VectorAluOp>();
        if(llvm::any_of(ops,[](auto stage){return stage.getKind()=="add" && stage.getResult().getType().getElementType().isBF16();}))
          visit(visit,j);
      }
      if(p.splitMxmResults) {
        // Materialize the word captures before the independent ACC chain.
        // Retire completed token-major outputs before the next page.
        // They may only consume pre-existing heads, never the pending rows.
        if(p.streamValueProjection) {
          for(I j=i;j<limit;++j)if(nodes[j].gatheredFifo && position[j]<0) {
            bool done=true;
            sources(j,[&](I k){done &= position[k]>=0 && position[k]<begin;});
            if(done)append(j);
          }
        }
        V pending,gathered;
        // Defer an entire dependent train when one of its operands must
        // be gathered. Such copies would serialize the next projection.
        bool gather=false;
        I cursor=begin;
        for(I j=begin;j<I(order.size());++j) {
          I id=order[j];
          if(qkRows(nodes[id])) {
            auto &row=nodes[id];
            gather |= llvm::any_of(row.inputs,[](const Tensor &t) {
              return !t.external() && t.refs.producers().size()>1;
            });
            (gather?gathered:pending).push_back(id);
            auto ops=row.function.getOps<fc::kernel::VectorAluOp>();
            if(llvm::any_of(ops,[](auto stage){return stage.getKind()=="add" && stage.getResult().getType().getElementType().isBF16();}))gather=false;
          }
          else order[cursor++]=id;
        }
        order.resize(cursor);
        pending.insert(pending.end(),gathered.begin(),gathered.end());
        // Each lane sees the rows of the head. Budget a complete row train
        // by input height, leaving actual resource admission to the calendar.
        size_t row=0;
        for(I proj=ends[page-1]+1;proj<=ends[page];++proj) {
          auto cfg=(*nodes[proj].function.getOps<fc::tensor::ProjectionTaskOp>().begin()).getConfig();
          I remaining=cfg.getAs<mlir::IntegerAttr>("k").getInt();
          const I anchor=order.size();
          append(proj);
          while(row<pending.size() && (proj==ends[page] || remaining>0)) {
            const I id=pending[row++];
            order.push_back(id);
            remaining-=nodes[id].inputs.front().shape[0]+
                p.target.streams().system_register_columns+p.target.throughput().tile_rows*2;
          }
          if(I(order.size())>anchor+1)windows.emplace_back(anchor,order.size());
        }
        continue;
      }
      I cut=order.size();
      while(cut>begin && qkRows(nodes[order[cut-1]])) {
        // A straddling head requires an extra gather. Complete it before
        // starting the MXM epoch so that its copies cannot occupy the page.
        auto &row=nodes[order[cut-1]];
        if(llvm::any_of(row.inputs,[](const Tensor &t){
            return !t.external() && t.refs.producers().size()>1;
        }))break;
        --cut;
      }
      const I pending=order.size();
      for(I j=ends[page-1]+1;j<=ends[page];++j)append(j);
      if(cut<pending) {
        std::rotate(order.begin()+cut,order.end()-(ends[page]-ends[page-1]),order.end());
        windows.emplace_back(cut+ends[page]-ends[page-1]-1,order.size());
      }
    }
    for(;i<limit;++i)append(i);
  }
  if(windows.empty() || I(order.size())!=count)return;
  for(I i=0;i<count;++i)position[order[i]]=i;
  for(I i=0;i<count;++i) {
    bool ok=true;
    sources(i,[&](I j){if(position[j]>=position[i])ok=false;});
    if(!ok)return;
  }
  applyGraphOrder(p,results,order);
  for(auto &n:nodes)if(n.function)
    for(auto task:n.function.getOps<fc::tensor::ProjectionTaskOp>()) {
      mlir::NamedAttrList cfg(task.getConfig());
      cfg.set("resident_product_overlap",mlir::BoolAttr::get(&p.context,true));
      cfg.set("resident_activation_overlap",mlir::BoolAttr::get(&p.context,true));
      task->setAttr("config",cfg.getDictionary(&p.context));
    }
  for(auto [a,end]:windows) {
    nodes[a].opensActivationWindow=true;
    for(I i=a+1;i<end;++i)nodes[i].activationWindow=a;
  }
}

static void verifyRotaryColumns(Planner &p) {
  if(!p.columnQK)return;
  auto &nodes=p.nodes;
  auto fail=[](){throw std::runtime_error("invalid projected rotary column window");};
  for(I i=0;i<I(nodes.size());++i) {
    auto &n=nodes[i];
    if(n.opensActivationWindow) {
      if(i+1>=I(nodes.size()) || nodes[i+1].activationWindow!=i ||
         !residentPageRoute(n) || n.deviceTaskDrain || n.parallel>=0 ||
         n.function->hasAttr("ftlpu.imem_drain_after"))fail();
      auto cfg=(*n.function.getOps<fc::tensor::ProjectionTaskOp>().begin()).getConfig();
      auto acc=cfg.getAs<mlir::DictionaryAttr>("acc_reduction");
      if(!acc || !cfg.contains("resident_product_overlap") || (!p.splitMxmResults &&
         acc.getAs<mlir::IntegerAttr>("first_k").getInt()+cfg.getAs<mlir::IntegerAttr>("k").getInt()!=
         acc.getAs<mlir::IntegerAttr>("total_k").getInt()))fail();
    }
    I a=n.activationWindow;
    if(a<0)continue;
    if(!qkRows(n) || a>=i || !nodes[a].opensActivationWindow ||
       (i!=a+1 && nodes[i-1].activationWindow!=a))fail();
    for(auto &t:n.inputs)for(auto src:t.refs.producers())
      if(src.first==a || src.first>=i)fail();
  }
}
