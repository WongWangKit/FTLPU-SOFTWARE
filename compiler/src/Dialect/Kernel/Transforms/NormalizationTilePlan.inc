// Encode the actual logical source words for each tile owner. Each run is
// (consumer word, source word, count, source stride). SRAM rows are not known.
mlir::DictionaryAttr normalizationWordView(mlir::OpBuilder &b,const Tensor &input,Key source) {
  V runs;
  for(I at=0;at<input.size();at+=32) {
    auto r=input.refs[at];
    if(Key{r.node,r.output}!=source)continue;
    if(r.index%32)throw NormalizationHandoffRetry("unaligned normalization input word");
    for(I lane=1;lane<32;++lane) {
      auto n=input.refs[at+lane];
      if(n.node!=r.node || n.output!=r.output || n.index!=r.index+lane)
        throw NormalizationHandoffRetry("normalization input word has mixed producers");
    }
    I word=at/32,relative=r.index/32;
    if(!runs.empty()) {
      const I i=runs.size()-4,n=runs[i+2];
      if(runs[i]+n==word && (n==1 || relative==runs[i+1]+n*runs[i+3])) {
        if(n==1)runs[i+3]=relative-runs[i+1];
        ++runs[i+2];continue;
      }
    }
    runs.insert(runs.end(),{word,relative,1,0});
  }
  return b.getDictionaryAttr({b.getNamedAttr("kind",b.getStringAttr("source_word_runs")),
      b.getNamedAttr("logical_words",b.getI64IntegerAttr(input.size()/32)),
      b.getNamedAttr("runs",b.getDenseI64ArrayAttr(runs))});
}

void decodeNormalizationTileEdge(fc::plan::PlanHandoffOp edge,std::map<Key,std::vector<Ref>> &ports) {
  auto owner=edge.getBuffer().getDefiningOp<fc::plan::PlanBufferOp>();
  Key src{integer(owner,"producer_index"),owner.getOutputAttr().getInt()};
  Key port{integer(edge,"consumer_index"),edge.getInputAttr().getInt()};
  if(src.first<0 || src.first>=I(planner.nodes.size()) || port.first<=src.first ||
     port.first>=I(planner.nodes.size()) || port.second!=0 ||
     src.second<0 || src.second>=I(planner.nodes[src.first].outputs.size()))
    throw std::runtime_error("invalid normalization tile plan endpoint");
  const auto &n=planner.nodes[port.first];
  const auto &t=n.inputs.at(0);
  if(n.inputSlots.empty() || n.inputSlots[0].size()!=1 ||
     !llvm::isa<fc::tensor::L2NormTaskOp,fc::kernel::L2NormOp>(n.inputSlots[0][0].op) ||
     edge.getConsumer()!=n.name || owner.getProducer()!=planner.nodes[src.first].name ||
     field(edge.getView(),"logical_words")!=t.size()/32 || t.size()%32)
    throw std::runtime_error("mismatched normalization tile plan consumer");
  auto &words=ports[port];
  if(words.empty())words.resize(t.size()/32);
  auto runs=edge.getView().getAs<mlir::DenseI64ArrayAttr>("runs");
  for(I j=0;j<I(runs.size());j+=4)
    for(I i=0;i<runs[j+2];++i) {
      auto &word=words.at(runs[j]+i);
      if(word.node>=0)throw std::runtime_error("duplicate normalization tile plan word");
      word={src.first,src.second,(runs[j+1]+i*runs[j+3])*32};
    }
}

void bindNormalizationTileWords(const std::map<Key,std::vector<Ref>> &ports) {
  for(const auto &[port,words]:ports) {
    auto &n=planner.nodes[port.first];auto &v=n.inputs[port.second];
    TensorRefs refs;
    for(const auto &word:words) {
      if(word.node<0)throw std::runtime_error("incomplete normalization tile plan");
      for(I lane=0;lane<32;++lane) {
        const auto old=v.refs[refs.size()];
        if(old.node!=word.node || old.output!=word.output || old.index!=word.index+lane)
          throw std::runtime_error("normalization tile plan word disagrees with the kernel view");
        refs.push_back({word.node,word.output,word.index+lane});
      }
    }
    v.refs=std::move(refs);
    n.localNormalizationRows=true;
  }
}

// A same-side MEM-to-MEM copy within one SR column needs a relay. Choose a
// legal producer preference using all known planar readers, before allocate()
// assigns addresses. The allocator can still reject this preference for
// lifetime/capacity/queue conflicts.
void preferPassiveNormOutput(I ni,I oi,llvm::ArrayRef<I> consumers) {
  auto &n=planner.nodes[ni];
  auto prototype=n.out[oi];
  auto owners=prototype.getAs<mlir::ArrayAttr>("partition_row_sides");
  if(!owners || slices(prototype).size()!=2)return;
  const I width=n.outputs[oi].shape.back();
  std::map<I,I> extra;
  for(I ci:consumers) {
    const auto &c=planner.nodes[ci];
    if(!c.module)continue;
    for(I i=0;i<I(c.inputs.size());++i) {
      auto dest=c.in[i];
      const auto &input=c.inputs[i];
      if(input.external() || input.dtype!="bf16" || text(dest,"kind")!="fp16_pair_planar" ||
         slices(dest).size()!=2 || slices(dest)[0]/s.group!=slices(dest)[1]/s.group)continue;
      for(I at=0;at+32<=input.size();at+=32) {
        const auto r=input.refs[at];
        if(r.node!=ni || r.output!=oi || r.index%32)continue;
        const I side=llvm::cast<mlir::IntegerAttr>(owners[r.index/width]).getInt();
        auto ds=text(dest,"hemisphere");
        if(ds!="both" && ds!=(side?"west":"east"))continue;
        ++extra[slices(dest)[0]/s.group];
      }
    }
  }
  const auto original=slices(prototype);
  I best=original.front(),cost=extra[best/s.group];
  const I originalCost=cost;
  const auto storage=s.target.activation_storage_slices();
  for(size_t i=0;cost && i+1<storage.size();i+=2) {
    const I first=storage[i];
    if(storage[i+1]!=first+1 || first/s.group!=(first+1)/s.group)continue;
    if(extra[first/s.group]<cost) {best=first;cost=extra[first/s.group];}
  }
  if(best!=original.front()) {
    n.out[oi]=s.change(prototype,J{{"slices",s.array({best,best+1})}});
    n.accessPlans.push_back(J{{"output",oi},{"decision","prefer_direct_passive_consumer_route"},
        {"original_same_group_words",originalCost},{"preferred_same_group_words",cost}});
  }
}
