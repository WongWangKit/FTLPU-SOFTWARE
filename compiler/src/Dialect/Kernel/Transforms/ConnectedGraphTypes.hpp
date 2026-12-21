#pragma once

#include "ConnectedGraphPolicy.hpp"
#include "ftlpu/compiler/Dialect/Schedule/IR/native_matmul.hpp"
#include "ftlpu/compiler/Dialect/Kernel/Analysis/matmul_epilogue.hpp"
#include "llvm/Support/SaveAndRestore.h"
#include "ftlpu/core/bf16.hpp"
#include "ftlpu/compiler/Support/rsqrt_bands.hpp"
#include "ftlpu/compiler/Analysis/depthwise_conv_epoch.hpp"
#include "ftlpu/software/runtime/sxm_timing.hpp"
#include "ftlpu/compiler/Analysis/planar_access_attrs.hpp"
#include "ftlpu/core/instruction_codec.hpp"
#include "ftlpu/compiler/Analysis/memory_resource_attrs.hpp"
#include "ftlpu/compiler/Analysis/planar_graph_scratch.hpp"
#include "ftlpu/compiler/Analysis/native_gdn_workspace.hpp"
#include "ftlpu/compiler/Dialect/Tensor/Analysis/physical_memory_allocator.hpp"
#include "ftlpu/compiler/Transforms/logical_kernel_graph.hpp"
#include "ftlpu/compiler/Dialect/Plan/Analysis/kernel_regions.hpp"
#include "ftlpu/compiler/Dialect/Plan/Analysis/reader_layout.hpp"
#include "ftlpu/compiler/Dialect/Plan/Analysis/fp8_weight_pages.hpp"
#include "ftlpu/compiler/Target/projection_ws_timing.hpp"
#include "ftlpu/compiler/Native/matmul_plan.hpp"
#include "ftlpu/compiler/Dialect/Plan/Analysis/relative_word_view.hpp"
#include "ftlpu/compiler/Dialect/Plan/Analysis/flash_tile_resources.hpp"
#include "ftlpu/compiler/Dialect/Plan/Analysis/dense_attention_resources.hpp"
#include "ftlpu/compiler/Dialect/Plan/Analysis/vector_capture.hpp"
#include "ftlpu/compiler/Dialect/Plan/Analysis/ingress_layout.hpp"
#include "BlockFp8ActivationLowering.hpp"
// Logical tensor graphs are planned here, before any physical schedule exists.
// Python importers supply equations, tensor views and checkpoint bytes only.
#include "ftlpu/compiler/Dialect/Kernel/IR/kernel_dialect.hpp"
#include "ftlpu/compiler/Dialect/Plan/IR/plan_dialect.hpp"
#include "ftlpu/compiler/Dialect/Plan/Analysis/normalization_handoff.hpp"
#include "ftlpu/compiler/Dialect/Plan/Analysis/planar_peer_reuse.hpp"
#include "ftlpu/compiler/Dialect/Plan/Analysis/paired_window.hpp"
#include "ftlpu/compiler/Dialect/Plan/Analysis/projection_page_sum.hpp"
#include "ftlpu/compiler/Dialect/Kernel/Analysis/decoder_graph.hpp"
#include "ftlpu/compiler/Dialect/Schedule/IR/schedule_dialect.hpp"
#include "ftlpu/compiler/Dialect/Schedule/Transforms/resident_vector_domain.hpp"
#include "ftlpu/compiler/Dialect/Schedule/Transforms/stream_schedule_emitters.hpp"
#include "ftlpu/compiler/Dialect/Stream/IR/stream_dialect.hpp"
#include "ftlpu/compiler/Dialect/Tensor/IR/tensor_dialect.hpp"
#include "ftlpu/compiler/Target/lpu_target_model.hpp"
#include "ftlpu/compiler/Target/graph_weight_paging.hpp"
#include "ftlpu/compiler/Target/weight_page_plan.hpp"
#include "ftlpu/compiler/Target/mxm_execution_strategy.hpp"
#include "ftlpu/compiler/Transforms/passes.hpp"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/raw_ostream.h"
#include <algorithm>
#include "ftlpu/vxm/program_limits.hpp"
#include "ftlpu/mxm/program.hpp"
#include "ftlpu/core/hardware_config.hpp"
#include <array>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <cmath>
#include <iomanip>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace ftlpu::connected {
namespace fc = ftlpu::compiler;
using V = std::vector<I>;
using Key = std::pair<I, I>;
using J = llvm::json::Object;
inline I product(const V &v) {
  return std::accumulate(v.begin(), v.end(), I(1), std::multiplies<I>());
}
inline V range(I n, I first = 0) {
  V v(n);
  std::iota(v.begin(), v.end(), first);
  return v;
}
inline std::string read(const fs::path &p) {
  std::ifstream f(p, std::ios::binary);
  if (!f)
    throw std::runtime_error("cannot read " + p.string());
  return {std::istreambuf_iterator<char>(f), {}};
}
inline V ints(const llvm::json::Array &a) {
  V v;
  for (auto &x : a)
    v.push_back(*x.getAsInteger());
  return v;
}
inline I integer(mlir::Operation *op, llvm::StringRef name, I fallback = 0) {
  auto a = op->getAttrOfType<mlir::IntegerAttr>(name);
  return a ? a.getInt() : fallback;
}
inline I field(mlir::DictionaryAttr p, llvm::StringRef name, I fallback = 0) {
  auto a = p.getAs<mlir::IntegerAttr>(name);
  return a ? a.getInt() : fallback;
}
inline std::string text(mlir::DictionaryAttr p, llvm::StringRef name) {
  return p.getAs<mlir::StringAttr>(name).getValue().str();
}
inline V slices(mlir::DictionaryAttr p) {
  V v;
  auto ids=p.getAs<mlir::ArrayAttr>("slices");
  if (!ids) throw std::runtime_error("physical MEM slice lookup before binding "+text(p,"kind"));
  for (auto a : ids)
    v.push_back(llvm::cast<mlir::IntegerAttr>(a).getInt());
  return v;
}
inline I wordPlaneCount(mlir::DictionaryAttr p) {
  if (auto width=p.getAs<mlir::IntegerAttr>("word_planes")) return width.getInt();
  return slices(p).size();
}
inline bool scalar(mlir::DictionaryAttr p) {
  return text(p, "kind").find("scalar_broadcast") != std::string::npos ||
         text(p, "kind") == "fp16_vxm_gamma_broadcast";
}
inline bool contains(const V &v, I x) {
  return std::find(v.begin(), v.end(), x) != v.end();
}
inline bool overlap(mlir::DictionaryAttr a, mlir::DictionaryAttr b) {
  // A segmented matrix read aliases several producer queues. Reserve every
  // queue in ordinary allocation/conflict checks, not just its first home.
  for(auto name:{"mxm_rhs_segments","flash_source_segments","projection_source_segments"}) {
    if(auto segments=a.getAs<mlir::ArrayAttr>(name))
      return llvm::any_of(segments,[&](auto p){return overlap(llvm::cast<mlir::DictionaryAttr>(p),b);});
    if(auto segments=b.getAs<mlir::ArrayAttr>(name))
      return llvm::any_of(segments,[&](auto p){return overlap(a,llvm::cast<mlir::DictionaryAttr>(p));});
  }
  if (text(a, "hemisphere") != text(b, "hemisphere") &&
      text(a, "hemisphere") != "both" && text(b, "hemisphere") != "both")
    return false;
  if (!field(a,"bank_tile_rows") && !field(b,"bank_tile_rows") && field(a, "bank") != field(b, "bank"))
    return false;
  for (I s : slices(a))
    if (contains(slices(b), s))
      return true;
  return false;
}
struct Ref {
  I node = -1, output = 0, index = 0;
};
// Tiled projections and their transposes consist of many consecutive spans
// from different producers. Preserve those spans across views and concat.
// Fully irregular views still have constant-time lookup with a dense map.
class TensorRefs {
  struct Span {
    Ref first;
    size_t end;
  };
  Ref first{};
  size_t count = 0;
  std::shared_ptr<std::vector<Span>> spans;
  std::shared_ptr<std::vector<Ref>> elements;
  static Ref offset(Ref ref,size_t delta) {
    ref.index+=I(delta);
    return ref;
  }
  static bool same(Ref a,Ref b) {
    return a.node==b.node && a.output==b.output && a.index==b.index;
  }
  size_t spanAt(size_t index) const {
    return std::upper_bound(spans->begin(),spans->end(),index,
        [](size_t pos,const Span &span){return pos<span.end;})-spans->begin();
  }
  std::vector<Ref>& edit() {
    if (!elements) {
      elements = std::make_shared<std::vector<Ref>>();
      elements->reserve(count);
      if (spans) {
        size_t start=0;
        for (const auto &span:*spans) {
          for (size_t j=0;j<span.end-start;++j) elements->push_back(offset(span.first,j));
          start=span.end;
        }
        spans.reset();
      } else {
        for (size_t i=0; i<count; ++i) elements->push_back(offset(first,i));
      }
    } else if (elements.use_count()!=1) {
      elements = std::make_shared<std::vector<Ref>>(*elements);
    }
    return *elements;
  }
  void appendSpan(Ref ref,size_t length) {
    if (!length) return;
    if (elements) {
      auto &dest=edit();
      for (size_t i=0;i<length;++i) dest.push_back(offset(ref,i));
    } else if (!count) {
      first=ref;
    } else if (!spans) {
      if (!same(offset(first,count),ref)) {
        spans=std::make_shared<std::vector<Span>>();
        spans->push_back({first,count});
        spans->push_back({ref,count+length});
      }
    } else {
      if (spans.use_count()!=1) spans=std::make_shared<std::vector<Span>>(*spans);
      auto &tail=spans->back();
      const size_t start=spans->size()>1 ? (*spans)[spans->size()-2].end : 0;
      if (same(offset(tail.first,count-start),ref)) tail.end+=length;
      else spans->push_back({ref,count+length});
    }
    count+=length;
    if (spans && count>=1024 && spans->size()>count/2) edit();
  }
public:
  class Iterator : public llvm::indexed_accessor_iterator<Iterator,const TensorRefs*,Ref,void,Ref> {
    using Base=llvm::indexed_accessor_iterator<Iterator,const TensorRefs*,Ref,void,Ref>;
  public:
    Iterator(const TensorRefs *refs,ptrdiff_t index):Base(refs,index) {}
    Ref operator*() const { return (*base)[index]; }
  };
  static TensorRefs contiguous(Ref source,size_t length) {
    TensorRefs refs; refs.first=source; refs.count=length; return refs;
  }
  bool empty() const { return !count; }
  size_t size() const { return count; }
  Ref operator[](size_t i) const {
    if (elements) return (*elements)[i];
    if (!spans) return offset(first,i);
    const size_t span=spanAt(i);
    const size_t start=span ? (*spans)[span-1].end : 0;
    return offset((*spans)[span].first,i-start);
  }
  Ref at(size_t i) const {
    if (i>=count) throw std::out_of_range("tensor reference index");
    return (*this)[i];
  }
  Ref front() const { return at(0); }
  Ref back() const { return at(count-1); }
  bool isWholeProducer(Ref source,size_t length) const {
    if (count!=length || !count || source.index!=0) return false;
    if (!elements && !spans) return same(first,source);
    if (spans) {
      size_t start=0;
      for (const auto &span:*spans) {
        if (!same(span.first,offset(source,start))) return false;
        start=span.end;
      }
      return true;
    }
    for (size_t i=0; i<count; ++i) {
      const Ref &r=(*elements)[i];
      if (r.node!=source.node || r.output!=source.output || r.index!=I(i)) return false;
    }
    return true;
  }
  Iterator begin() const { return {this,0}; }
  Iterator end() const { return {this,ptrdiff_t(count)}; }
  void push_back(Ref r) {
    appendSpan(r,1);
  }
  void append(const TensorRefs &refs,size_t start,size_t length) {
    if (!length) return;
    if (start>refs.size() || length>refs.size()-start) throw std::out_of_range("tensor reference slice");
    if (!refs.elements && !refs.spans) {
      appendSpan(offset(refs.first,start),length);
      return;
    }
    if (refs.spans) {
      const size_t end=start+length;
      for (size_t i=refs.spanAt(start);start<end;++i) {
        const auto &span=(*refs.spans)[i];
        const size_t base=i ? (*refs.spans)[i-1].end : 0;
        const size_t next=std::min(end,span.end);
        appendSpan(offset(span.first,start-base),next-start);
        start=next;
      }
      return;
    }
    if (!elements) {
      for (size_t i=start;i<start+length;++i) push_back((*refs.elements)[i]);
    } else {
      auto &dest=edit();
      dest.insert(dest.end(),refs.elements->begin()+start,refs.elements->begin()+start+length);
      count+=length;
    }
  }
  void resize(size_t length) { edit().resize(length); count=length; }
  void set(size_t i,Ref r) { edit().at(i)=r; }
  template<class Fn> void remapNodes(Fn fn) {
    if (!count) return;
    if (spans) {
      if (spans.use_count()!=1) spans=std::make_shared<std::vector<Span>>(*spans);
      for (auto &span:*spans) span.first.node=fn(span.first.node);
      first=spans->front().first;
      return;
    }
    if (!elements) { first.node=fn(first.node); return; }
    for (auto &ref:edit()) ref.node=fn(ref.node);
  }
  std::vector<Key> producers() const {
    if (!count) return {};
    if (!elements && !spans) return {{first.node,first.output}};
    std::vector<Key> result;
    std::set<Key> seen;
    std::optional<Key> previous;
    auto visit=[&](const Ref &r) {
      const Key key{r.node,r.output};
      if (previous && *previous==key) return;
      previous=key;
      if (seen.insert(key).second) result.push_back(key);
    };
    if (spans) for (const auto &span:*spans) visit(span.first);
    else for (const auto &r:*elements) visit(r);
    return result;
  }
};
struct Tensor {
  V shape;
  std::string dtype;
  TensorRefs refs;
  std::vector<uint8_t> data;
  I constant = -1;
  I sourceOffset = 0;
  bool sourceContiguous = true;
  std::string sourceView;
  bool external() const { return constant >= 0; }
  bool hasUnboundPayload() const { return external() && data.empty() && size()>0; }
  I size() const { return product(shape); }
  bool byteWeight() const { return dtype == "i8" || dtype == "f8E4M3FN" || dtype == "f8E8M0FNU"; }
  I bytes() const { return dtype == "f32" ? 4 : byteWeight() ? 1 : 2; }
};
inline Tensor view(const Tensor &a, const V &indices, V shape) {
  Tensor b;
  b.shape = std::move(shape);
  b.dtype = a.dtype;
  b.constant = a.constant;
  b.sourceOffset = a.sourceOffset + (indices.empty() ? 0 : indices.front());
  b.sourceContiguous = a.sourceContiguous;
  for (I i=0; i<I(indices.size()); ++i)
    b.sourceContiguous &= indices[i] == indices.front() + i;
  if (a.external()) {
    if (!b.sourceContiguous) {
      // Keep an exact, compact description of the subscript sequence. Equal
      // views of one parameter can then share an upload across compute tiles.
      b.sourceView = a.sourceView + "/indices@" + std::to_string(a.sourceOffset);
      for (size_t i = 0; i < indices.size();) {
        const I stride = i+1 < indices.size() ? indices[i+1]-indices[i] : 0;
        size_t end = std::min(i+2, indices.size());
        while (end < indices.size() && indices[end]-indices[end-1] == stride) ++end;
        b.sourceView += ":" + std::to_string(indices[i]) + "," + std::to_string(stride)
            + "," + std::to_string(end-i);
        i = end;
      }
    }
    if (a.hasUnboundPayload()) return b;
    b.data.resize(indices.size() * a.bytes());
    for (size_t i = 0; i < indices.size(); ++i)
      std::memcpy(b.data.data() + i * a.bytes(),
                  a.data.data() + indices[i] * a.bytes(), a.bytes());
  } else
    for (I i : indices)
      b.refs.push_back(a.refs.at(i));
  return b;
}
inline Tensor sliceRows(const Tensor &a, I first, I count) {
  if (a.shape[0] == 1)
    return a;
  I width = a.size() / a.shape[0];
  V shape = a.shape;
  shape[0] = count;
  return view(a, range(count * width, first * width), shape);
}
using fc::plan::depthwiseChannelTile;
inline Tensor sliceColumns(const Tensor &a, I first, I count, bool pad = false) {
  Tensor b;
  b.shape = {a.shape[0], count};
  b.dtype = a.dtype;
  b.constant = a.constant;
  b.sourceOffset = a.sourceOffset + first;
  b.sourceContiguous = a.sourceContiguous && first == 0 && count == a.shape[1];
  if (a.external() && !b.sourceContiguous)
    b.sourceView = a.sourceView + "/columns@" + std::to_string(a.sourceOffset) + ":"
        + std::to_string(a.shape[1]) + "," + std::to_string(first) + "," + std::to_string(count);
  if (a.hasUnboundPayload()) {
    if (!pad && first+count>a.shape[1]) throw std::runtime_error("column view exceeds tensor");
    return b;
  }
  if (a.external())
    b.data.resize(b.size() * b.bytes());
  for (I r = 0; r < a.shape[0]; ++r)
    for (I c = 0; c < count; ++c) {
      if (first + c >= a.shape[1]) {
        if (!pad)
          throw std::runtime_error("column view exceeds tensor");
        continue;
      }
      I src = r * a.shape[1] + first + c, dst = r * count + c;
      if (a.external())
        std::memcpy(b.data.data() + dst * b.bytes(),
                    a.data.data() + src * b.bytes(), b.bytes());
      else
        b.refs.push_back(a.refs[src]);
    }
  return b;
}
inline Tensor concat(const std::vector<Tensor> &parts, I axis = 0) {
  if (parts.empty())
    throw std::runtime_error("empty tensor concatenation");
  Tensor t;
  t.dtype = parts[0].dtype;
  t.shape = parts[0].shape;
  t.shape[axis] = 0;
  for (auto &p : parts)
    t.shape[axis] += p.shape[axis];
  if (axis == 0)
    for (auto &p : parts)
      t.refs.append(p.refs,0,p.refs.size());
  else
    for (I row = 0; row < t.shape[0]; ++row)
      for (auto &p : parts)
        t.refs.append(p.refs,row*p.shape[1],p.shape[1]);
  return t;
}
// Transpose the two row indices within each tile by changing compiler views.
// Elements within a row retain their original producer and physical address.
inline Tensor transposeRowGroups(const Tensor &x,I outer,I inner) {
  const I cols=x.shape[1],tile=outer*inner;
  Tensor result;
  result.shape=x.shape; result.dtype=x.dtype;
  for (I start=0;start<x.shape[0];start+=tile)
    for (I j=0;j<inner;++j)
      for (I i=0;i<outer;++i)
        result.refs.append(x.refs,(start+i*inner+j)*cols,cols);
  return result;
}
inline Tensor transpose2dView(const Tensor &x) {
  V indices;
  indices.reserve(x.size());
  for (I c=0;c<x.shape[1];++c)
    for (I r=0;r<x.shape[0];++r) indices.push_back(r*x.shape[1]+c);
  return view(x,indices,{x.shape[1],x.shape[0]});
}
inline mlir::RankedTensorType type(mlir::MLIRContext *c, const Tensor &t) {
  auto e = t.dtype == "f32"    ? mlir::Type(mlir::Float32Type::get(c))
           : t.dtype == "bf16" ? mlir::Type(mlir::BFloat16Type::get(c))
           : t.dtype == "f8E4M3FN" ? mlir::Type(mlir::Float8E4M3FNType::get(c))
           : t.dtype == "f8E8M0FNU" ? mlir::Type(mlir::Float8E8M0FNUType::get(c))
                               : mlir::Type(mlir::IntegerType::get(c, 8));
  return mlir::RankedTensorType::get(t.shape, e);
}
// A physical-layout slot belongs to Tensor IR (or the VXM graph's native
// storage plan), never to a generated MEM/FU instruction. The containing graph
// assigns these slots before Stream/Schedule lowering runs.
struct PlacementSlot {
  mlir::Operation *op = nullptr;
  std::string attr, member;
  bool mirrored = false;
  mlir::DictionaryAttr get() const {
    auto a = op->getAttr(attr);
    mlir::DictionaryAttr p;
    if (!member.empty())
      p = llvm::cast<mlir::DictionaryAttr>(a).getAs<mlir::DictionaryAttr>(
          member);
    else if (auto array = llvm::dyn_cast<mlir::ArrayAttr>(a))
      p = llvm::cast<mlir::DictionaryAttr>(array[0])
              .getAs<mlir::DictionaryAttr>("placement");
    else
      p = llvm::cast<mlir::DictionaryAttr>(a);
    return reflect(p);
  }
  mlir::DictionaryAttr reflect(mlir::DictionaryAttr p) const {
    if (!mirrored || text(p, "hemisphere") == "both")
      return p;
    mlir::NamedAttrList a(p);
    a.set("hemisphere", mlir::StringAttr::get(
                            op->getContext(),
                            text(p, "hemisphere") == "east" ? "west" : "east"));
    return a.getDictionary(op->getContext());
  }
  void set(mlir::DictionaryAttr physical) const {
    auto p = reflect(physical);
    auto a = op->getAttr(attr);
    if (!member.empty()) {
      mlir::NamedAttrList fields(llvm::cast<mlir::DictionaryAttr>(a));
      fields.set(member, p);
      op->setAttr(attr, fields.getDictionary(op->getContext()));
    } else if (auto array = llvm::dyn_cast<mlir::ArrayAttr>(a)) {
      auto entries =
          llvm::SmallVector<mlir::Attribute>(array.begin(), array.end());
      mlir::NamedAttrList fields(llvm::cast<mlir::DictionaryAttr>(entries[0]));
      fields.set("placement", p);
      if (auto address = fields.get("address")) {
        mlir::NamedAttrList a(llvm::cast<mlir::DictionaryAttr>(address));
        mlir::Builder b(op->getContext());
        // A mirrored placement has two physical homes. The allocation's
        // scalar address names its original side; the placement carries both.
        if (text(p, "hemisphere") != "both")
          a.set("hemisphere", p.get("hemisphere"));
        a.set("slice", b.getI64IntegerAttr(slices(p).front()));
        a.set("bank", p.get("bank"));
        a.set("word", p.get("base_row"));
        fields.set("address", a.getDictionary(op->getContext()));
      }
      entries[0] = fields.getDictionary(op->getContext());
      op->setAttr(attr, mlir::ArrayAttr::get(op->getContext(), entries));
    } else {
      auto vector = llvm::dyn_cast<fc::kernel::VectorAluOp>(op);
      if (vector && attr == "ftlpu.vector_result_placement")
        for (auto &use : vector.getResult().getUses())
          if (auto user =
                  llvm::dyn_cast<fc::kernel::VectorAluOp>(use.getOwner()))
            user->setAttr(use.getOperandNumber() == 0
                              ? "ftlpu.vector_lhs_placement"
                              : "ftlpu.vector_rhs_placement",
                          p);
      op->setAttr(attr, p);
    }
  }
};
struct CausalGatherView {
  I chain, time, h, w, c, bandRows;
  I band = -1; // A full logical frame, or a window over one band.
  V pixels;
};
struct Node {
  I kernelTileIndex=-1;
  bool independentActivationSides=false;
  std::optional<CausalGatherView> videoGather;
  llvm::json::Array accessPlans;
  std::optional<Tensor> materializedView;
  std::string viewReason;
  bool addressOnlyView = false;
  // Adjacent-pair rotation on ordinary planar words. The native emitter
  // retains both products in the existing VXM accumulator.
  I planarRotaryDim = 0;
  bool projectionBias = false;
  bool projectionPageSum = false;
  bool pairedPageSum = false;
  I inactiveSumSide = -1;
  I biasWordOffset = 0;
  I activationBias = -1;
  I activationWindow = -1;
  bool opensActivationWindow = false;
  bool planarBf16Product = false;
  bool residentComputeRegion = false;
  bool residentAttention = false;
  I residentActivationTileCommands = 0;
  bool deviceTaskDrain = false;
  bool gatheredFifo = false;
  I fifoCaptureSide = -1;
  I fifoPanelRows = 0;
  bool drainedFifoTile = false;
  V fifoOutputLocalMxm;
  bool causalWindowProjection = false;
  I videoWeightPhase = -1;
  I rotaryEpilogueHeadDim=0;
  bool localNormalizationRows=false;
  bool normFeaturesInRows=false;
  float planarNormEpsilon=0;

  llvm::json::Array nativeProjectionReport;
  std::string name;
  std::vector<Tensor> inputs, outputs;
  mlir::OwningOpRef<mlir::ModuleOp> module;
  mlir::func::FuncOp function;
  std::vector<mlir::DictionaryAttr> in, out;
  std::vector<std::vector<PlacementSlot>> inputSlots;
  std::vector<PlacementSlot> outputSlots;
  std::vector<bool> stagedInputs;
  std::vector<mlir::DictionaryAttr> workspaces;
  I parallel = -1;
  // Independent MXM projection / FP32 solve. This is not the hemisphere
  // partition group above: each operation retains its complete native ABI.
  I projectionSolvePeer = -1;
  I projectionPageFamily = -1;
  bool bandwidthPlannedPage = false;
  // Same immutable N page, consumed by multiple M tiles of one projection.
  I projectionWeightGroup = -1;
  I residentStripeFirst = -1, residentStripeCount = 0;
  bool takesResidentWeightHandoff=false;
  I residentWaveHead=-1;
  I projectionConvGroup = -1;
  bool projectionConvReady = false;
  bool projectionVectorMember = false;
  bool residentProjectionInput = false;
  I pointwiseGroup = -1, pointwiseRow = 0;
  V pointwiseShape;
  bool recurrent = false;
  bool nativeChunkwiseState = false;
  I stateHeadIndex = -1;
  bool ffn = false;
  bool mirroredJoin = false;
  bool fifoTileTrain = false;
  bool fifoLocalRows = false;
  bool partitionQueryIngress = false;
  bool attentionCacheIngress = false;
  bool attentionKeyPrefix = false;
  I headIngressArgument = -1, headIngressOffset = 0, headIngressWest = 0;
  bool matmulLhsJoin = false;
  bool pairedMatrixRows = false;
  // First column's reader. Each chain drains to its opposite side.
  I pairedColumnReader = -1;
  bool replicateColumns = false;
  bool preferSplitPeerRhs = false;
  bool preferSplitSeedAssembly = false;
  bool preferPairedSeedWindow = false;
  bool streamedTransposeJoin = false;
};
} // namespace ftlpu::connected
