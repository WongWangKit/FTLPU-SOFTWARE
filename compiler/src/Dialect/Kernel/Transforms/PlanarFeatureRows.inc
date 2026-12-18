// A physical tile holds one feature per word, with independent logical rows
// in consecutive lanes. TensorRefs carries the coordinate mapping through
// reshapes and slices. Prove the whole tile before removing a layout join.
struct FeatureRowGroup {Tensor features; V logicalRows;};
std::vector<FeatureRowGroup> planFeatureRowGroups(const Tensor &x,I word) {
  if (x.external() || x.shape.size()!=2 || x.size()<=0 ||
      x.refs.size()!=size_t(x.size()) || word<=0) return {};
  const I width=x.shape[1];
  // The producer may tile the feature axis across several allocations.
  // Rows share a tile precisely when their feature words match and only
  // the lane changes. Keep the logical order of those physical spans.
  using Span=std::tuple<I,I,I,I>; // node, output, first word, word count
  std::map<std::vector<Span>,V> laneOwners;
  for (I row=0;row<x.shape[0];++row) {
    const Ref base=x.refs[row*width];
    if (base.index<0) return {};
    const I lane=base.index%word;
    std::vector<Span> spans;
    for (I d=0;d<width;++d) {
      const Ref ref=x.refs[row*width+d];
      if (ref.node<0 || ref.index<0 || ref.index%word!=lane) return {};
      const auto &source=nodes[ref.node].outputs[ref.output];
      if (source.shape.size()!=2 || source.shape[1]!=word ||
          source.dtype!=x.dtype || ref.index/word>=source.shape[0]) return {};
      if (!spans.empty()) {
        auto &[node,output,first,count]=spans.back();
        if (ref.node==node && ref.output==output && ref.index/word==first+count) {
          ++count;
          continue;
        }
      }
      spans.emplace_back(ref.node,ref.output,ref.index/word,1);
    }
    auto &lanes=laneOwners[std::move(spans)];
    if (I(lanes.size())<=lane) lanes.resize(lane+1,-1);
    if (lanes[lane]>=0) return {};
    lanes[lane]=row;
  }
  std::vector<FeatureRowGroup> result;
  for (auto &[spans,lanes]:laneOwners) {
    if (llvm::is_contained(lanes,-1)) return {};
    std::vector<Tensor> parts;
    for (const auto &[node,output,first,count]:spans) {
      const auto &source=nodes[node].outputs[output];
      parts.push_back(count==source.shape[0] ? source : sliceRows(source,first,count));
    }
    auto tile=parts.size()==1 ? std::move(parts.front()) : concat(parts);
    result.push_back({std::move(tile),std::move(lanes)});
  }
  return result;
}

// Recover packed token rows from a [token * head, feature] view. Distinct
// column allocations may include padding in their last word. Independent
// row tiles may instead change owner between tokens. Check the addresses of
// every live lane before feeding either layout to the gather FIFO.
std::optional<I> packedHeadRowWidth(const Tensor &x, I word, I projectedWidth=0) const {
  if (x.external() || x.shape.size()!=2 || x.dtype!="bf16" ||
      x.refs.empty() || x.refs.size()!=size_t(x.size())) return std::nullopt;
  const I channels=x.shape[1];
  const auto first=x.refs.front();
  if (channels<=0 || channels>=word || first.node<0) return std::nullopt;
  const auto &source=nodes[first.node].outputs[first.output];
  if (source.shape.size()!=2 || source.shape[0]<=0) return std::nullopt;
  const auto matches=[&](I width,bool columnTiles) {
    if (width<=channels || width%channels || x.size()%width) return false;
    const I tokens=x.size()/width;
    I firstRow=0,groupRows=tokens;
    for (I row=0;row<tokens;++row) {
      // Different token stripes may have different heights. All column
      // owners in one stripe must agree, including the final short page.
      if(projectedWidth && (row==0 || row-firstRow==groupRows)) {
        firstRow=row;
        const auto r=x.refs[row*width];
        if(r.node<0)return false;
        const auto &shape=nodes[r.node].outputs[r.output].shape;
        if(shape.size()!=2 || shape[0]<=0 || shape[0]>tokens-row)return false;
        groupRows=shape[0];
      }
      for (I col=0;col<width;) {
        const auto base=x.refs[row*width+col];
        if (base.node<0) return false;
        const auto &owner=nodes[base.node].outputs[base.output];
        if (owner.dtype!=x.dtype || owner.shape.size()!=2 || owner.shape[1]<=0) return false;
        const I stride=owner.shape[1], live=std::min(stride,width-col);
        if (base.index<0 || base.index%stride || base.index+live>owner.size()) return false;
        if (columnTiles) {
          const auto top=x.refs[firstRow*width+col];
          if (projectedWidth && (owner.shape[0]!=groupRows || (live<width-col && live%word)))
            return false;
          if (base.node!=top.node || base.output!=top.output || base.index!=(row-firstRow)*stride)
            return false;
        } else if (stride!=width) return false;
        for (I c=1;c<live;++c) {
          const auto ref=x.refs[row*width+col+c];
          if (ref.node!=base.node || ref.output!=base.output || ref.index!=base.index+c)
            return false;
        }
        col+=live;
      }
    }
    return true;
  };
  if (projectedWidth) {
    if (matches(projectedWidth,true)) return projectedWidth;
    return std::nullopt;
  }
  if (first.index==0 && x.size()%source.shape[0]==0) {
    const I packed=x.size()/source.shape[0];
    if (packed!=source.shape[1] && matches(packed,true)) return packed;
  }
  if (matches(source.shape[1],false)) return source.shape[1];
  return std::nullopt;
}
