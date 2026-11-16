// Included in Linker. Preserve native attention/partial-RoPE words for the
// local MXM. Replicate only missing remote words, once per full-K page family.
// The two MXMs can then issue consecutive rows without competing for one MEM
// ICU. The native projection emitter retains its existing K32/N schedule.
struct ProjectionReplica { mlir::DictionaryAttr source,destination; I sourceRow,destinationRow,count;
  I blocks=1,sourceStep=0,destinationStep=0; };
std::map<I,std::vector<ProjectionReplica>> projectionReplicas;
std::map<I,mlir::DictionaryAttr> projectionNativeInputs;

bool planProjectionNativeAddresses(I ni,I operand) {
  auto &node=planner.nodes[ni];
  if(operand!=0 || node.inputSlots[operand].size()!=1 || node.projectionPageFamily<0 ||
      node.parallel>=0 || node.projectionSolvePeer>=0 || node.projectionConvGroup>=0)return false;
  auto op=llvm::dyn_cast<fc::tensor::ProjectionTaskOp>(node.inputSlots[operand][0].op);
  const auto &value=node.inputs[operand];
  if(!op || op.getKind()!="linear" || value.dtype!="bf16" || value.shape.size()!=2 ||
      value.shape[0]!=32 || value.shape[1]<=0 || value.shape[1]%64 || I(value.refs.size())!=value.size())return false;
  // A concatenation of planar producer outputs is already addressable block
  // by block. Keep those native local words just as for attention context;
  // only the missing hemisphere needs replication. Ordinary single-home
  // inputs continue to use their existing alias/layout path.
  const auto first=value.refs.front();
  const bool segmented=llvm::any_of(value.refs,[&](const Ref &ref) {
    return ref.node!=first.node || ref.output!=first.output;
  });
  if(!segmented && !llvm::any_of(value.refs,[&](const Ref &ref) {
      auto found=cache.find({ref.node,ref.output});
      return found!=cache.end() && found->second.get("dense_attention_role") &&
          text(found->second,"dense_attention_role")=="flash_context";
    }))return false;
  const I family=node.projectionPageFamily,blocks=value.shape[1]/32;
  if(auto found=projectionNativeInputs.find(family);found!=projectionNativeInputs.end()) {
    for(auto attr:found->second.getAs<mlir::ArrayAttr>("projection_source_segments")) {
      auto source=llvm::cast<mlir::DictionaryAttr>(attr);
      for(I other=1;other<I(node.in.size());++other)if(overlap(source,node.in[other]))return false;
      for(auto other:node.workspaces)if(overlap(source,other))return false;
    }
    const auto &original=planner.nodes[family].inputs[0];
    if(original.shape!=value.shape || original.refs.size()!=value.refs.size())return false;
    for(I i=0;i<value.size();++i) {
      const auto a=original.refs[i],b=value.refs[i];
      if(a.node!=b.node || a.output!=b.output || a.index!=b.index)return false;
    }
    node.in[operand]=found->second;node.inputSlots[operand][0].set(found->second);
    node.stagedInputs[operand]=true;
    node.accessPlans.push_back(J{{"operand",operand},{"strategy","projection_native_addresses"},
        {"replica_reused",true},{"copied_vectors",0},{"page_family",family}});
    return true;
  }
  struct Word {mlir::DictionaryAttr home;I address;};
  std::vector<Word> words;
  std::vector<mlir::DictionaryAttr> busy=node.workspaces;
  busy.insert(busy.end(),node.in.begin()+1,node.in.end());
  for(I block=0;block<blocks;++block) {
    Word word{};
    for(I row=0;row<32;++row) {
      const I at=row*value.shape[1]+block*32;const auto ref=value.refs[at];
      auto found=cache.find({ref.node,ref.output});
      if(ref.node<0 || found==cache.end())return false;
      auto home=found->second;const auto &producer=planner.nodes[ref.node].outputs[ref.output];
      if(producer.dtype!="bf16" || producer.shape.size()!=2 || producer.shape[1]%32 ||
          slices(home).size()!=2 || ref.index<0 || ref.index+32>producer.size() || ref.index%32 ||
          home.get("storage_shape") || home.get("storage_offset") || home.get("planar_read"))return false;
      for(I lane=0;lane<32;++lane) {
        const auto next=value.refs[at+lane];
        if(next.node!=ref.node || next.output!=ref.output || next.index!=ref.index+lane)return false;
      }
      I address=0;
      if(home.get("dense_attention_role")) {
        if(text(home,"dense_attention_role")!="flash_context")return false;
        const auto mapped=densePhysical(home,producer.shape,ref.index);
        if(mapped.index%32)return false;
        for(I lane=0;lane<32;++lane) {
          const auto element=densePhysical(home,producer.shape,ref.index+lane);
          if(element.home!=mapped.home || element.index!=mapped.index+lane)return false;
        }
        home=mapped.home;address=field(home,"base_row")+mapped.index/32;
      } else {
        const auto kind=text(home,"kind");const bool paired=kind=="fp16_hemisphere_pair_planar";
        if((kind!="fp16_pair_planar" && !paired) || field(home,"bank_tile_rows") ||
            field(home,"address_stride")!=1 || (paired && producer.shape[1]%64))return false;
        const I column=ref.index%producer.shape[1],token=ref.index/producer.shape[1];
        address=field(home,"base_row")+column/(paired?64:32)*producer.shape[0]+token;
        if(paired)home=s.change(home,J{{"kind","fp16_pair_planar"},{"hemisphere",column/32%2?"west":"east"}});
      }
      for(auto other:node.in)if(other!=node.in[0] && overlap(home,other))return false;
      for(auto other:node.workspaces)if(overlap(home,other))return false;
      if(row==0)word={home,address};
      else if(home!=word.home || address!=word.address+row)return false;
    }
    words.push_back(word);
    if(!llvm::is_contained(busy,word.home))busy.push_back(word.home);
  }
  I lastPage=ni;
  while(lastPage+1<I(planner.nodes.size()) && planner.nodes[lastPage+1].projectionPageFamily==family)++lastPage;
  const Key replicaKey{family,-60};last[replicaKey]=lastPage;
  auto replica=allocate(replicaKey,value,"both",1,node.in[0],busy);
  llvm::SmallVector<mlir::Attribute> descriptors;
  auto &copies=projectionReplicas[ni];
  I copied=0;
  for(I block=0;block<blocks;++block) {
    const auto word=words[block];const auto owner=text(word.home,"hemisphere");
    for(I side=0;side<2;++side) {
      const auto sideName=side?"west":"east";
      const bool local=owner=="both" || owner==sideName;
      auto source=s.change(local?word.home:replica,J{{"hemisphere",sideName}});
      const I address=local?word.address:field(replica,"base_row")+block*32;
      descriptors.push_back(s.change(source,J{{"base_row",address},{"logical_side",side},
          {"logical_block",block},{"instruction_count",32}}));
      if(!local) {
        // Consecutive source/destination words share one complete copy
        // domain; no unfinished MEM instruction is revisited later.
        bool merged=false;
        // Alternating hemispheres are independent copy queues. Coalesce each
        // affine sequence without requiring adjacency in logical K order.
        for(auto &previous:copies) {
          if(previous.source!=word.home || previous.destination!=source || previous.count!=32)continue;
          const I srcStep=word.address-previous.sourceRow;
          const I dstStep=address-previous.destinationRow;
          if(previous.blocks==1 && srcStep>=32 && dstStep>=32) {
            previous.sourceStep=srcStep;previous.destinationStep=dstStep;
          } else if(srcStep!=previous.blocks*previous.sourceStep ||
                    dstStep!=previous.blocks*previous.destinationStep)continue;
          ++previous.blocks;merged=true;break;
        }
        if(!merged)copies.push_back({word.home,source,word.address,address,32});
        copied+=32;
      }
    }
  }
  mlir::NamedAttrList attrs(replica);attrs.set("projection_source_segments",s.b.getArrayAttr(descriptors));
  auto input=attrs.getDictionary(&s.context);
  projectionNativeInputs[family]=input;
  node.in[operand]=input;node.inputSlots[operand][0].set(input);node.stagedInputs[operand]=true;
  node.accessPlans.push_back(J{{"operand",operand},{"strategy","projection_native_addresses"},
      {"replica_reused",false},{"copied_vectors",copied},{"direct_vectors",2*blocks*32-copied},
      {"page_family",family},{"segments",I(descriptors.size())}});
  return true;
}

void emitProjectionReplicas(I ni) {
  auto found=projectionReplicas.find(ni);if(found==projectionReplicas.end())return;
  s.transportReason="projection_remote_replication";
  for(const auto &copy:found->second)
    s.scalarDomain(copy.source,copy.destination,copy.sourceRow-field(copy.source,"base_row"),
        copy.destinationRow-field(copy.destination,"base_row"),
        Domain{{copy.count,copy.blocks,1},{1,copy.sourceStep,0},{1,copy.destinationStep,0}});
  s.transportReason="consumer_layout_conversion";
}
