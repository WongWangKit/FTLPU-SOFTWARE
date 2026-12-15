// A partitioned update consumes the original FP32 words on their owning
// hemisphere. A mirrored operand can use either copy on each beat.
struct PackedUpdateWord {
  mlir::DictionaryAttr home;
  I offset;
  I owner; // -1 for a word resident in both hemispheres
};

std::optional<PackedUpdateWord> packedUpdateWord(const Tensor &value, I index, bool scalarWord) {
  const auto ref=value.refs[index];
  const auto home=cache.at({ref.node,ref.output});
  const auto &producer=planner.nodes[ref.node].outputs[ref.output];
  if(producer.dtype!="f32" || ref.index<0 || ref.index>=producer.size() ||
     text(home,"hemisphere")!="both" || slices(home).size()!=4 ||
     home.get("storage_shape") || home.get("storage_offset") ||
     home.get("dense_attention_role") || field(home,"bank_tile_rows"))return std::nullopt;
  const auto kind=text(home,"kind");
  I offset=ref.index,owner=-1;
  if(scalarWord) {
    if(kind!="fp32_scalar_broadcast_planar" || home.get("planar_read"))return std::nullopt;
  } else {
    const auto &shape=producer.shape;
    if(shape.size()!=2 || shape[1]%32 || ref.index%32 || ref.index+32>producer.size())return std::nullopt;
    for(I lane=1;lane<32;++lane) {
      const auto r=value.refs[index+lane];
      if(r.node!=ref.node || r.output!=ref.output || r.index!=ref.index+lane)return std::nullopt;
    }
    const I row=ref.index/shape[1],column=ref.index%shape[1]/32;
    if(kind=="fp32_quad_planar") {
      const auto view=fc::analysis::decodePlanarRead(home);
      offset=view?view->address(row,column):column*shape[0]+row;
    } else if(kind=="token_partition_planar" || kind=="token_partition_east_first_planar") {
      if(home.get("planar_read") || shape[0]%2)return std::nullopt;
      if(auto owners=home.getAs<mlir::ArrayAttr>("partition_row_sides")) {
        const auto indices=home.getAs<mlir::ArrayAttr>("partition_row_indices");
        const I localHeight=field(home,"partition_storage_rows");
        if(I(owners.size())!=shape[0] || !indices || I(indices.size())!=shape[0] || localHeight<=0)
          return std::nullopt;
        owner=llvm::cast<mlir::IntegerAttr>(owners[row]).getInt();
        const I local=llvm::cast<mlir::IntegerAttr>(indices[row]).getInt();
        if(owner<0 || owner>1 || local<0 || local>=localHeight)return std::nullopt;
        offset=column*localHeight+local;
      } else {
        const I half=shape[0]/2;
        owner=(row<half)!=(kind=="token_partition_east_first_planar");
        offset=column*half+row%half;
      }
    } else return std::nullopt;
  }
  if(offset<0 || offset>=field(home,"instruction_count"))return std::nullopt;
  return PackedUpdateWord{home,offset,owner};
}

bool planNativePackedUpdate(Node &node) {
  if(!node.function->hasAttr("ftlpu.vector_packed_update") || node.inputs.size()!=2 ||
     node.outputs.size()!=1 || node.inputs[0].external() || node.inputs[1].external())return false;
  const auto fp32=(*node.module)->getAttrOfType<mlir::BoolAttr>("ftlpu.vector_fp32_ingress");
  if(!fp32 || !fp32.getValue())return false;
  const auto &x=node.inputs[0], &y=node.inputs[1], &result=node.outputs[0];
  if(x.shape.size()!=2 || x.shape[0]<=0 || x.shape[1]<=0 || x.shape[0]%2 || x.shape[1]%32 ||
     x.dtype!="f32" || y.dtype!="f32" || result.shape!=x.shape ||
     (result.dtype!="bf16" && result.dtype!="f32") ||
     I(x.refs.size())!=x.size() || I(y.refs.size())!=y.size() || node.inputSlots[0].size()!=1)return false;
  auto op=llvm::dyn_cast<fc::kernel::VectorAluOp>(node.inputSlots[0][0].op);
  if(!op || op.getReduce() || op.getUseImmediate() || op.getLhs()!=node.function.getArgument(0) ||
     op.getRhs()!=node.function.getArgument(1))return false;
  const bool scale=op.getKind()=="multiply" && y.shape==V{x.shape[0],1};
  if(!scale && (op.getKind()!="add" || y.shape!=x.shape))return false;
  const I rows=x.shape[0], blocks=x.shape[1]/32;
  llvm::SmallVector<mlir::Attribute> words[2];
  std::vector<mlir::DictionaryAttr> homes[2];
  V rowSides,rowIndices;
  I localRows[2]={0,0};
  for(I block=0;block<blocks;++block)for(I row=0;row<rows;++row) {
    const I index=row*x.shape[1]+block*32;
    auto lhs=packedUpdateWord(x,index,false);
    auto rhs=packedUpdateWord(y,scale?row:index,scale);
    if(!lhs || !rhs)return false;
    const I side=lhs->owner>=0?lhs->owner:rhs->owner;
    // Fully mirrored words keep the ordinary affine lowering. Opposite
    // owners cannot simultaneously feed this chain's fixed local ports.
    if(side<0 || (rhs->owner>=0 && rhs->owner!=side))return false;
    const I drain=result.dtype=="bf16" && planner.policies.get("ftlpu.vxm_rne_boundaries")?side:1-side;
    if(block==0) {rowSides.push_back(drain);rowIndices.push_back(localRows[side]++);}
    else if(rowSides[row]!=drain)return false;
    for(I input=0;input<2;++input) {
      const auto &source=input?*rhs:*lhs;
      auto physical=s.change(source.home,J{{"kind","fp32_quad_planar"},{"hemisphere",side?"west":"east"}});
      const I address=field(physical,"base_row")+source.offset;
      words[input].push_back(s.b.getDictionaryAttr({s.b.getNamedAttr("placement",physical),
          s.b.getNamedAttr("address",s.b.getI64IntegerAttr(address))}));
      if(std::find(homes[input].begin(),homes[input].end(),physical)==homes[input].end())
        homes[input].push_back(physical);
    }
  }
  if(localRows[0]!=rows/2 || localRows[1]!=rows/2)return false;
  // Separate fixed inputs stream at one word per cycle. Keep their MEM
  // queues disjoint over the whole domain, including tile transitions.
  for(auto a:homes[0])for(auto b:homes[1])if(overlap(a,b))return false;
  node.function->setAttr("native_packed_update_lhs",s.b.getArrayAttr(words[0]));
  node.function->setAttr("native_packed_update_rhs",s.b.getArrayAttr(words[1]));
  node.out[0]=s.change(node.out[0],J{{"kind","token_partition_planar"},{"hemisphere","both"},
      {"partition_row_sides",s.array(rowSides)},{"partition_row_indices",s.array(rowIndices)},
      {"partition_storage_rows",rows/2}});
  for(I input=0;input<2;++input) {
    node.stagedInputs[input]=true;
    node.accessPlans.push_back(J{{"input",input},{"decision",scale?"partitioned_row_scale_read":"partitioned_add_read"},
        {"logical_words",input && scale?rows:rows*blocks},{"physical_words_per_side",rows*blocks/2}});
    node.workspaces.insert(node.workspaces.end(),homes[input].begin(),homes[input].end());
  }
  return true;
}
