#pragma once
#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <utility>
#include <vector>

namespace ftlpu::compiler::plan {
// Each score word holds a full query group. Pair the two halves for
// maximum only. The FP32 sum always consumes stripes in time order.
struct PairedWindow {
  using I=std::int64_t;
  using Key=std::pair<I,I>;
  std::vector<Key> scores;
  I scale, maximum, peak, shifted, sum, cast, transpose;
};

// Graph adapters supply the logical regions and all their users. Nothing
// here depends on a MEM address, the order of unrelated ops or a model name.
template<class Nodes, class Readers, class Outputs>
std::optional<PairedWindow> analyzePairedWindow(const Nodes &nodes,const Readers &readers,
    const Outputs &outputs,std::int64_t n,std::int64_t word) {
  using I=PairedWindow::I;
  using Key=PairedWindow::Key;
  PairedWindow p{};
  p.scale=n;
  const auto &scale=nodes[n];
  if(word!=32 || scale.pairedColumnReader!=0 || scale.replicateColumns ||
     scale.inputs.size()!=1 || scale.outputs.size()!=1)return {};
  const auto &x=scale.inputs[0];
  const auto width=2*word;
  if(x.shape.size()!=2 || x.shape[1]!=width || x.dtype!="bf16" ||
     x.refs.empty() || scale.outputs[0].shape!=x.shape || scale.outputs[0].dtype!="bf16")return {};
  const I stripes=x.shape[0]/word;
  if((stripes!=2 && stripes!=4) || stripes*word!=x.shape[0])return {};
  const auto users=[&](Key k)->std::vector<Key> {
    auto it=readers.find(k);
    if(outputs.count(k) || it==readers.end())return {};
    return it->second;
  };
  for(I stripe=0;stripe<stripes;++stripe) {
    const auto r=x.refs[stripe*word*width];
    Key key{r.node,r.output};
    if(r.node<0 || users(key)!=std::vector<Key>{{n,0}})return {};
    const auto &s=nodes[r.node].outputs[r.output];
    if(s.shape.size()!=2 || s.shape[0]!=width || s.shape[1]!=word || s.dtype!="bf16")return {};
    for(I row=0;row<word;++row)for(I col=0;col<width;++col) {
      const auto a=x.refs[(stripe*word+row)*width+col];
      if(a.node!=r.node || a.output!=r.output || a.index!=(col/word*word+row)*word+col%word)return {};
    }
    p.scores.push_back(key);
  }
  if(std::set<Key>(p.scores.begin(),p.scores.end()).size()!=p.scores.size())return {};
  // Check both forks, including their reduction readers. A public result
  // or a third user needs a complete conventional placement instead.
  const auto fork=[&](I producer,I side,I &reduction,I &other) {
    auto u=users({producer,0});
    if(u.size()!=2)return false;
    reduction=other=-1;
    for(auto [index,operand]:u) {
      const auto &r=nodes[index];
      if(operand || r.pairedColumnReader!=side || r.outputs.size()!=1 ||
         r.inputs[0].shape!=x.shape || r.inputs[0].refs.empty() ||
         !r.inputs[0].refs.isWholeProducer(r.inputs[0].refs.front(),x.size()))return false;
      auto &shape=r.outputs[0].shape;
      if(shape.size()!=2 || shape[1]!=width)return false;
      if(shape[0]==1)reduction=index;
      else if(shape==x.shape)other=index;
    }
    return reduction>=0 && other>=0;
  };
  if(!fork(n,1,p.maximum,p.shifted) || !fork(p.shifted,0,p.sum,p.cast))return {};
  const auto &shift=nodes[p.shifted];
  if(shift.inputs.size()!=2 || shift.outputs[0].dtype!="f32" ||
     shift.inputs[1].refs.empty() || shift.inputs[1].dtype!="f32")return {};
  const auto peak=shift.inputs[1].refs.front();
  if(peak.node<0 || peak.output || peak.index || nodes[peak.node].outputs.size()!=1 ||
     nodes[peak.node].outputs[0].size()!=width || nodes[peak.node].inputs.size()!=2 ||
     nodes[peak.node].inputs[0].refs.empty() || nodes[peak.node].inputs[0].refs.front().node!=p.maximum)return {};
  p.peak=peak.node;
  const auto &cast=nodes[p.cast];
  auto uses=users({p.cast,0});
  if(cast.outputs[0].dtype!="bf16" || uses.size()!=1 || uses.front().second!=0)return {};
  p.transpose=uses.front().first;
  const auto &join=nodes[p.transpose];
  if(!join.mirroredJoin || !join.matmulLhsJoin || join.inputs.size()!=1 ||
     join.inputs[0].size()!=x.size() || join.outputs.size()!=1 ||
     join.outputs[0].shape.size()!=2 || join.outputs[0].shape[0]!=width ||
     join.outputs[0].shape[1]!=x.shape[0])return {};
  for(I i=0;i<x.size();++i) {
    const auto r=join.inputs[0].refs[i];
    if(r.node!=p.cast || r.output || r.index!=i%x.shape[0]*width+i/x.shape[0])return {};
  }
  auto products=users({p.transpose,0});
  if(products.empty())return {};
  for(auto [reader,operand]:products) {
    const auto &op=nodes[reader];
    if(operand || op.inputs.size()!=2 || op.inputs[0].shape!=join.outputs[0].shape ||
       !op.inputs[0].refs.isWholeProducer(op.inputs[0].refs.front(),x.size()))return {};
  }
  return p;
}
} // namespace ftlpu::compiler::plan
