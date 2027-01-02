// Keep W8 reduction chains indivisible. For each completed set of N
// columns, form a topological list of its head consumers, including the
// real FIFO captures for heads straddling a packed word. The split-return
// policy may issue independent rows alongside nonterminal K pages too.
static bool qkRows(Node &n) {
  return n.function && n.function->hasAttrOfType<mlir::UnitAttr>("ftlpu.column_rows") &&
         !n.function->hasAttr("ftlpu.imem_drain_after") && !n.deviceTaskDrain &&
         n.parallel<0 && !n.recurrent && !n.nativeChunkwiseState;
}
// A second input is legal only for a mirrored exit FIFO with a
// constant zero row. Its producer must pass the same readiness test.
static bool rotaryCapture(Planner &p, const Node &n) {
  if(n.inputs.size()==1)return true;
  if(!p.columnFlash || n.inputs.size()!=2 || !n.mirroredJoin ||
     n.inputs[1].refs.empty() || n.inputs[1].dtype!="bf16" ||
     n.inputs[1].shape!=V{1,p.target.memory().bytes_per_word})return false;
  const auto ref=n.inputs[1].refs.front();
  if(ref.node<0 || ref.index || !n.inputs[1].refs.isWholeProducer(ref,n.inputs[1].size()))return false;
  const auto &src=p.nodes[ref.node];
  return src.mirroredJoin && src.inputs.size()==1 && src.inputs[0].external() &&
         !src.inputs[0].data.empty() &&
         llvm::all_of(src.inputs[0].data,[](auto byte){return byte==0;});
}
// Values can have several planar homes, one per local MXM. A single
// physical FIFO still produces the whole ordered word. Only move the
// complete capture and never detach a slice from its producer.
static bool rotaryWindowCapture(Planner &p, const Node &n) {
  if(n.function || !n.gatheredFifo || n.fifoPanelRows || n.drainedFifoTile ||
     n.deviceTaskDrain || n.parallel>=0 || n.recurrent || n.nativeChunkwiseState ||
     n.outputs.empty() || !rotaryCapture(p,n))return false;
  if(n.fifoOutputLocalMxm.empty())return n.outputs.size()==1;
  const I word=p.target.memory().bytes_per_word;
  if(!p.columnFlash || !n.mirroredJoin || n.inputs.size()!=1 ||
     n.inputs.front().dtype!="bf16" || n.inputs.front().shape.size()!=2 ||
     n.inputs.front().shape[0]!=word ||
     n.fifoOutputLocalMxm.size()!=n.outputs.size())return false;
  I rows=0;
  for(const auto &out:n.outputs) {
    if(out.dtype!="bf16" || out.shape.size()!=2 || out.shape[1]!=word ||
       out.shape[0]<=0 || out.shape[0]>word-rows)return false;
    rows+=out.shape[0];
  }
  return rows==n.inputs.front().shape[1];
}

// The two operands of QK can use independent transpose units. The
// physical source must still be mirrored, including the padding row.
// Role is determined by the actual BF16 product, not by a tensor name.
static bool preferWestKeyCapture(const Planner &p,I producer) {
  const auto &n=p.nodes[producer];
  if(!p.columnFlash || !p.columnQK || !p.splitMxmResults || !n.gatheredFifo ||
     !n.mirroredJoin || n.inputs.size()!=2 || n.outputs.size()!=1)return false;
  for(I i=producer+1;i<I(p.nodes.size());++i) {
    const auto &op=p.nodes[i];
    if(!op.planarBf16Product || op.inputs.size()!=2 || op.outputs.size()!=1 ||
       op.outputs[0].dtype!="f32")continue;
    if(!op.inputs[0].refs.empty() && op.inputs[0].refs.front().node==producer &&
       op.inputs[0].refs.isWholeProducer(op.inputs[0].refs.front(),op.inputs[0].size()))
      return true;
  }
  return false;
}

static void orderRotaryColumns(Planner &p,std::vector<Tensor> &results) {
  if(!p.columnQK || !p.mxmBufferOverlap)return;
  auto &nodes=p.nodes;
  // Include the value captures in the producer frontier. Their heads can
  // consume them on a later page without waiting for all Q/K rotations.
  const I total=nodes.size();
  const I prefix=p.columnFlash && p.streamValueProjection?p.projectedAttentionBegin:total;
  if(prefix<=0 || prefix>total)throw std::runtime_error("missing projected attention prefix");
  I count=prefix;
  if(p.splitMxmResults)
    while(count<total && nodes[count].mirroredJoin &&
          rotaryWindowCapture(p,nodes[count]))++count;
  V order,position(total,-1);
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
  for(auto &n:llvm::ArrayRef<Node>(nodes).take_front(count))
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
    // Stripe the three external weight families by output band. Move
    // complete accumulator chains only. Keep each weight, its block
    // scales and its padding in the same projection task.
    if(p.columnFlash && p.splitMxmResults) {
      auto interleave=[&]() {
        std::vector<std::vector<Key>> groups;
        V weights;
        for(I pos=0;pos<I(pages.size());) {
          const I begin=pages[pos],end=columnChainEnd(p,begin,true);
          if(end<begin)return;
          const I w=nodes[begin].inputs[1].constant;
          if(weights.empty() || w!=weights.back()) {
            if(llvm::is_contained(weights,w))return;
            weights.push_back(w);groups.emplace_back();
          }
          groups.back().emplace_back(begin,end);
          for(I i=begin;i<=end;++i)
            if(pos>=I(pages.size()) || pages[pos++]!=i ||
               nodes[i].inputs[1].constant!=w)return;
        }
        if(groups.size()!=3 || groups.front().size()<2)return;
        const auto &queries=groups.front();
        const size_t bands=queries.size();
        for(const auto &family:groups) {
          if(family.size()!=bands)return;
          for(size_t band=0;band<bands;++band) {
            auto [a,b]=queries[band];
            auto [begin,end]=family[band];
            if(end-begin!=b-a)return;
            for(I l=0;l<=b-a;++l) {
              auto &piece=nodes[begin+l],&base=nodes[a+l];
              const auto &x=piece.inputs[0],&ref=base.inputs[0];
              if(x.constant!=ref.constant || x.sourceOffset!=ref.sourceOffset ||
                 x.shape!=ref.shape || x.sourceView!=ref.sourceView ||
                 piece.inputs[1].shape!=base.inputs[1].shape)return;
            }
          }
        }
        // Expose unused WS engines after complete V bands become ready.
        // Keep the final chains together for a single resident wave.
        const I word=p.target.memory().bytes_per_word;
        const bool narrow=bands>=4 && llvm::all_of(groups,[&](const std::vector<Key> &family) {
          auto &n=nodes[family.back().second];
          auto task=*n.function.template getOps<fc::tensor::ProjectionTaskOp>().begin();
          auto live=task.getConfig().template getAs<mlir::IntegerAttr>("graph_live_output_columns");
          auto width=task.getConfig().template getAs<mlir::IntegerAttr>("n");
          return live && width && width.getInt()==4*word &&
                 live.getInt()>2*word && live.getInt()<=3*word;
        });
        const bool spread=narrow && p.groupedHeadPipeline;
        const bool stagger=narrow && p.groupedOutputPipeline && p.scoreLookahead && bands>=6;
        V striped;
        auto put=[&](Key span) {
          for(I id=span.first;id<=span.second;++id)striped.push_back(id);
        };
        // The normalizer and rotation each need a successor epoch.
        const size_t lag=std::min<size_t>(2,bands-1);
        for(size_t step=0;step<bands+lag;++step) {
          if(step<bands-size_t(spread || stagger)) {
            put(queries[step]);
            put(groups[1][step]);
          }
          if(step<lag)continue;
          const size_t ready=step-lag;
          put(groups[2][ready]);
          if(stagger && ready<2)put(groups[ready].back());
          if(spread && !ready)put(queries.back());
          if(spread && ready==(bands-1)/2)put(groups[1].back());
        }
        if(striped.size()==pages.size())pages.swap(striped);
      };
      interleave();
    }
    pages.insert(pages.end(),post.begin(),post.end());
    for(I id=count;id<total;++id)pages.push_back(id);
    applyGraphOrder(p,results,pages);
  }
  if(p.streamValueProjection && p.splitMxmResults) {
    // Fill independent SXM and VXM queues from the ready set at each
    // weight rendezvous. A FIFO written in this epoch is not a ready
    // operand until the next epoch. Keep ACC chains in projection order.
    I firstPost=0;
    std::set<I> drains;
    while(firstPost<count) {
      I end=columnChainEnd(p,firstPost,true);
      if(end<0)break;
      drains.insert(end);
      firstPost=end+1;
    }
    if(drains.empty())return;
    const I word=p.target.memory().bytes_per_word;
    const I skew=p.target.throughput().tile_rows;
    // Pure external views (e.g. rotary tables) have no device producer.
    auto readyBefore=[&](I id,I limit) {
      bool ok=true;
      sources(id,[&](I j){ok &= position[j]>=0 && position[j]<limit;});
      return ok;
    };
    enum class RowKind { Intermediate, Normalization, Rotation };
    std::vector<RowKind> rowKind(count,RowKind::Intermediate);
    I normalizations=0;
    for(I j=firstPost;j<count;++j)if(qkRows(nodes[j])) {
      auto ops=nodes[j].function.getOps<fc::kernel::VectorAluOp>();
      if(ops.empty())continue;
      auto last=*ops.begin();
      for(auto op:ops)last=op;
      if(!last.getResult().getType().getElementType().isBF16())continue;
      rowKind[j]=last.getKind()=="add"?RowKind::Rotation:RowKind::Normalization;
      normalizations+=rowKind[j]==RowKind::Normalization;
    }
    // A score needs both Q and K before it can produce a probability.
    // Visit captures in dependency order. A value cannot unblock a score,
    // even if its reader happens to precede another head's QK in SSA order.
    V captureOrder,firstUse(count,2*total);
    for(I j=firstPost;j<count;++j)
      if(rotaryWindowCapture(p,nodes[j]))captureOrder.push_back(j);
    if(p.columnFlash) {
      for(I i=count;i<total;++i)if(nodes[i].planarBf16Product) {
        const I rank=i+(nodes[i].outputs.front().dtype=="bf16"?total:0);
        sources(i,[&](I id){if(id<count)firstUse[id]=std::min(firstUse[id],rank);});
      }
    }
    for(I i=firstPost;i<count;++i)if(qkRows(nodes[i]))
      sources(i,[&](I id){if(id<count)firstUse[id]=-1;});
    std::stable_sort(captureOrder.begin(),captureOrder.end(),[&](I a,I b){
      return firstUse[a]<firstUse[b];
    });
    for(I proj=0;proj<firstPost;++proj) {
      // Place constants after the first complete projection. Its input
      // ports are then known when selecting the rotary table homes.
      if(proj==*drains.begin()+1)
        for(I j=firstPost;j<count;++j)
          if(!nodes[j].function && !nodes[j].gatheredFifo && readyBefore(j,0))
            append(j);
      const I anchor=order.size();
      append(proj);
      auto cfg=(*nodes[proj].function.getOps<fc::tensor::ProjectionTaskOp>().begin()).getConfig();
      const I k=cfg.getAs<mlir::IntegerAttr>("k").getInt();
      // Norm uses FP32 pairs, including a reduction broadcast. RoPE
      // uses only BF16 input pairs, so it can share the final ACC
      // page with both reverse result buses. Ready rotations survive
      // page boundaries in their allocated SRAM homes.
      auto reduction=cfg.getAs<mlir::DictionaryAttr>("acc_reduction");
      const bool fresh=!reduction || !reduction.getAs<mlir::IntegerAttr>("first_k").getInt();
      // The first panel of a fresh chain still needs a complete WS load.
      // Reserve that interval when budgeting independent reduction trains.
      I budget=k+word;
      I heads=0;
      I firstGatherEnd=-1;
      // At the end of the row queue, issue ready rotations on the
      // earliest available page. Reserve the next epoch for their FIFO.
      const bool rotate=drains.count(proj) || !normalizations;
      const auto wanted=rotate?RowKind::Rotation:RowKind::Normalization;
      for(I j=firstPost;j<count;++j) {
        if(position[j]>=0 || rowKind[j]!=wanted)continue;
        auto &row=nodes[j];
        V train;
        bool ready=true;
        I cost=0;
        auto collect=[&](auto &self,I id)->void {
          if(position[id]>=0 || llvm::is_contained(train,id))return;
          auto &stage=nodes[id];
          if(rotate || !qkRows(stage)){ready=false;return;}
          sources(id,[&](I src){self(self,src);});
          train.push_back(id);
          cost+=stage.inputs.front().shape[0]+
              p.target.streams().system_register_columns+2*skew;
          for(const auto &input:stage.inputs)
            if(!input.external() && input.refs.producers().size()>1)
              cost+=2*input.shape[0];
        };
        if(rotate) {
          ready=readyBefore(j,anchor);
          train.push_back(j);
          cost=row.inputs.front().shape[0]+p.target.streams().system_register_columns+2*skew;
        } else collect(collect,j);
        if(!ready)continue;
        if(!rotate && fresh && heads && (heads+1)*2*word>k)break;
        if(cost>budget && I(order.size())>anchor+1)break;
        ++heads;
        const I before=order.size();
        for(I id:train) {
          if(rowKind[id]==RowKind::Normalization)--normalizations;
          append(id);
        }
        // Let an independent head cover a first split-head gather.
        // Only interchange complete trains with no edges between them.
        if(!rotate && before==anchor+1 && llvm::any_of(train,[&](I id){
          return llvm::any_of(nodes[id].inputs,[](const Tensor &t){
            return !t.external() && t.refs.producers().size()>1;
          });
        }))firstGatherEnd=order.size();
        else if(firstGatherEnd==before) {
          bool independent=true;
          for(I id:train)sources(id,[&](I src){
            if(position[src]>anchor && position[src]<before)independent=false;
          });
          if(independent)
            std::rotate(order.begin()+anchor+1,order.begin()+before,order.end());
        }
        budget-=cost;
        if(budget<=0)break;
      }
      // Use the real FIFO width, including padded output rows. Prefer
      // captures feeding the next reduction over public output packing.
      // Both transpose units write to both MEM fabrics. Charge each
      // complete word to the shared drain budget, including the skew.
      I remaining=k;
      for(I j:captureOrder) {
        if(remaining<2*word+skew)break;
        if(position[j]>=0 || !readyBefore(j,anchor))continue;
        append(j);
        remaining-=2*word+skew;
      }
      if(I(order.size())>anchor+1)windows.emplace_back(anchor,order.size());
    }
    for(I j=firstPost;j<count;++j)append(j);
  } else for(I i=0;i<count;) {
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
  for(I i=count;i<total;++i)append(i);
  #include "GroupedOutputChains.inc"
  // Validate the final permutation, including every head and O chain,
  // before recording any physical window indices.
  for(I i=0;i<total;++i)position[order[i]]=i;
  for(I i=0;i<total;++i) {
    bool ok=true;
    sources(i,[&](I j){if(position[j]>=position[i])ok=false;});
    if(!ok)throw std::runtime_error("invalid projected attention producer order");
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
    const bool fifo=p.streamValueProjection && p.splitMxmResults &&
        rotaryWindowCapture(p,n);
    if((!qkRows(n) && !fifo) || a>=i || !nodes[a].opensActivationWindow ||
       (i!=a+1 && nodes[i-1].activationWindow!=a))fail();
    for(auto &t:n.inputs)for(auto src:t.refs.producers())
      if(src.first==a || src.first>=(fifo?a:i))fail();
  }
}
