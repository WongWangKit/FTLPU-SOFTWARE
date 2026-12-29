#pragma once
#include "../../Kernel/Transforms/PhysicalResourceCalendar.hpp"
#include "ftlpu/compiler/Dialect/Stream/Transforms/physical_graph.hpp"
#include "ftlpu/compiler/Native/vxm_capabilities.hpp"
#include "ftlpu/compiler/Dialect/Schedule/IR/native_matmul.hpp"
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
#include "ftlpu/compiler/Dialect/Plan/Analysis/reader_layout.hpp"
#include "ftlpu/compiler/Dialect/Plan/Analysis/fp8_weight_pages.hpp"
#include "ftlpu/compiler/Target/projection_ws_timing.hpp"
#include "ftlpu/compiler/Native/matmul_plan.hpp"
#include "ftlpu/compiler/Dialect/Plan/Analysis/relative_word_view.hpp"
#include "ftlpu/compiler/Dialect/Plan/Analysis/flash_tile_resources.hpp"
#include "ftlpu/compiler/Dialect/Plan/Analysis/dense_attention_resources.hpp"
#include "ftlpu/compiler/Dialect/Plan/Analysis/vector_capture.hpp"
#include "ftlpu/compiler/Dialect/Plan/Analysis/ingress_layout.hpp"
#include "ftlpu/compiler/Dialect/Plan/Analysis/planar_peer_reuse.hpp"
#include "ftlpu/compiler/Dialect/Plan/Analysis/paired_window.hpp"
#include "ftlpu/compiler/Dialect/Plan/Analysis/projection_page_sum.hpp"
#include "ftlpu/compiler/Dialect/Schedule/IR/schedule_dialect.hpp"
#include "ftlpu/compiler/Dialect/Schedule/Transforms/resident_vector_domain.hpp"
#include "ftlpu/compiler/Dialect/Schedule/Transforms/stream_schedule_emitters.hpp"
#include "ftlpu/compiler/Dialect/Stream/IR/stream_dialect.hpp"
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

namespace {
namespace fs = std::filesystem;
namespace fc = ftlpu::compiler;
using I = int64_t;
using V = std::vector<I>;
using Key = std::pair<I, I>;
using J = llvm::json::Object;
I product(const V &v) { return std::accumulate(v.begin(), v.end(), I(1), std::multiplies<I>()); }
V range(I n, I first = 0) {
  V v(n);
  std::iota(v.begin(), v.end(), first);
  return v;
}
std::string read(const fs::path &p) {
  std::ifstream f(p, std::ios::binary);
  if (!f)
    throw std::runtime_error("cannot read " + p.string());
  return {std::istreambuf_iterator<char>(f), {}};
}
V ints(const llvm::json::Array &a) {
  V v;
  for (auto &x : a)
    v.push_back(*x.getAsInteger());
  return v;
}
I integer(mlir::Operation *op, llvm::StringRef name, I fallback = 0) {
  auto a = op->getAttrOfType<mlir::IntegerAttr>(name);
  return a ? a.getInt() : fallback;
}
I field(mlir::DictionaryAttr p, llvm::StringRef name, I fallback = 0) {
  auto a = p.getAs<mlir::IntegerAttr>(name);
  return a ? a.getInt() : fallback;
}
std::string text(mlir::DictionaryAttr p, llvm::StringRef name) {
  return p.getAs<mlir::StringAttr>(name).getValue().str();
}
V slices(mlir::DictionaryAttr p) {
  V v;
  auto ids = p.getAs<mlir::ArrayAttr>("slices");
  if (!ids)
    throw std::runtime_error("physical MEM slice lookup before binding " + text(p, "kind"));
  for (auto a : ids)
    v.push_back(llvm::cast<mlir::IntegerAttr>(a).getInt());
  return v;
}
I wordPlaneCount(mlir::DictionaryAttr p) {
  if (auto width = p.getAs<mlir::IntegerAttr>("word_planes"))
    return width.getInt();
  return slices(p).size();
}
bool scalar(mlir::DictionaryAttr p) {
  return text(p, "kind").find("scalar_broadcast") != std::string::npos ||
         text(p, "kind") == "fp16_vxm_gamma_broadcast";
}
bool contains(const V &v, I x) { return std::find(v.begin(), v.end(), x) != v.end(); }
bool overlap(mlir::DictionaryAttr a, mlir::DictionaryAttr b) {
  // A segmented matrix read aliases several producer queues. Reserve every
  // queue in ordinary allocation/conflict checks, not just its first home.
  for (auto name : {"mxm_rhs_segments", "flash_source_segments", "projection_source_segments"}) {
    if (auto segments = a.getAs<mlir::ArrayAttr>(name))
      return llvm::any_of(segments,
                          [&](auto p) { return overlap(llvm::cast<mlir::DictionaryAttr>(p), b); });
    if (auto segments = b.getAs<mlir::ArrayAttr>(name))
      return llvm::any_of(segments,
                          [&](auto p) { return overlap(a, llvm::cast<mlir::DictionaryAttr>(p)); });
  }
  if (text(a, "hemisphere") != text(b, "hemisphere") && text(a, "hemisphere") != "both" &&
      text(b, "hemisphere") != "both")
    return false;
  if (!field(a, "bank_tile_rows") && !field(b, "bank_tile_rows") &&
      field(a, "bank") != field(b, "bank"))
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
  static Ref offset(Ref ref, size_t delta) {
    ref.index += I(delta);
    return ref;
  }
  static bool same(Ref a, Ref b) {
    return a.node == b.node && a.output == b.output && a.index == b.index;
  }
  size_t spanAt(size_t index) const {
    return std::upper_bound(spans->begin(), spans->end(), index,
                            [](size_t pos, const Span &span) { return pos < span.end; }) -
           spans->begin();
  }
  std::vector<Ref> &edit() {
    if (!elements) {
      elements = std::make_shared<std::vector<Ref>>();
      elements->reserve(count);
      if (spans) {
        size_t start = 0;
        for (const auto &span : *spans) {
          for (size_t j = 0; j < span.end - start; ++j)
            elements->push_back(offset(span.first, j));
          start = span.end;
        }
        spans.reset();
      } else {
        for (size_t i = 0; i < count; ++i)
          elements->push_back(offset(first, i));
      }
    } else if (elements.use_count() != 1) {
      elements = std::make_shared<std::vector<Ref>>(*elements);
    }
    return *elements;
  }
  void appendSpan(Ref ref, size_t length) {
    if (!length)
      return;
    if (elements) {
      auto &dest = edit();
      for (size_t i = 0; i < length; ++i)
        dest.push_back(offset(ref, i));
    } else if (!count) {
      first = ref;
    } else if (!spans) {
      if (!same(offset(first, count), ref)) {
        spans = std::make_shared<std::vector<Span>>();
        spans->push_back({first, count});
        spans->push_back({ref, count + length});
      }
    } else {
      if (spans.use_count() != 1)
        spans = std::make_shared<std::vector<Span>>(*spans);
      auto &tail = spans->back();
      const size_t start = spans->size() > 1 ? (*spans)[spans->size() - 2].end : 0;
      if (same(offset(tail.first, count - start), ref))
        tail.end += length;
      else
        spans->push_back({ref, count + length});
    }
    count += length;
    if (spans && count >= 1024 && spans->size() > count / 2)
      edit();
  }

public:
  class Iterator
      : public llvm::indexed_accessor_iterator<Iterator, const TensorRefs *, Ref, void, Ref> {
    using Base = llvm::indexed_accessor_iterator<Iterator, const TensorRefs *, Ref, void, Ref>;

  public:
    Iterator(const TensorRefs *refs, ptrdiff_t index) : Base(refs, index) {}
    Ref operator*() const { return (*base)[index]; }
  };
  static TensorRefs contiguous(Ref source, size_t length) {
    TensorRefs refs;
    refs.first = source;
    refs.count = length;
    return refs;
  }
  bool empty() const { return !count; }
  size_t size() const { return count; }
  Ref operator[](size_t i) const {
    if (elements)
      return (*elements)[i];
    if (!spans)
      return offset(first, i);
    const size_t span = spanAt(i);
    const size_t start = span ? (*spans)[span - 1].end : 0;
    return offset((*spans)[span].first, i - start);
  }
  Ref at(size_t i) const {
    if (i >= count)
      throw std::out_of_range("tensor reference index");
    return (*this)[i];
  }
  Ref front() const { return at(0); }
  Ref back() const { return at(count - 1); }
  bool isWholeProducer(Ref source, size_t length) const {
    if (count != length || !count || source.index != 0)
      return false;
    if (!elements && !spans)
      return same(first, source);
    if (spans) {
      size_t start = 0;
      for (const auto &span : *spans) {
        if (!same(span.first, offset(source, start)))
          return false;
        start = span.end;
      }
      return true;
    }
    for (size_t i = 0; i < count; ++i) {
      const Ref &r = (*elements)[i];
      if (r.node != source.node || r.output != source.output || r.index != I(i))
        return false;
    }
    return true;
  }
  Iterator begin() const { return {this, 0}; }
  Iterator end() const { return {this, ptrdiff_t(count)}; }
  void push_back(Ref r) { appendSpan(r, 1); }
  void append(const TensorRefs &refs, size_t start, size_t length) {
    if (!length)
      return;
    if (start > refs.size() || length > refs.size() - start)
      throw std::out_of_range("tensor reference slice");
    if (!refs.elements && !refs.spans) {
      appendSpan(offset(refs.first, start), length);
      return;
    }
    if (refs.spans) {
      const size_t end = start + length;
      for (size_t i = refs.spanAt(start); start < end; ++i) {
        const auto &span = (*refs.spans)[i];
        const size_t base = i ? (*refs.spans)[i - 1].end : 0;
        const size_t next = std::min(end, span.end);
        appendSpan(offset(span.first, start - base), next - start);
        start = next;
      }
      return;
    }
    if (!elements) {
      for (size_t i = start; i < start + length; ++i)
        push_back((*refs.elements)[i]);
    } else {
      auto &dest = edit();
      dest.insert(dest.end(), refs.elements->begin() + start,
                  refs.elements->begin() + start + length);
      count += length;
    }
  }
  void resize(size_t length) {
    edit().resize(length);
    count = length;
  }
  void set(size_t i, Ref r) { edit().at(i) = r; }
  template <class Fn> void remapNodes(Fn fn) {
    if (!count)
      return;
    if (spans) {
      if (spans.use_count() != 1)
        spans = std::make_shared<std::vector<Span>>(*spans);
      for (auto &span : *spans)
        span.first.node = fn(span.first.node);
      first = spans->front().first;
      return;
    }
    if (!elements) {
      first.node = fn(first.node);
      return;
    }
    for (auto &ref : edit())
      ref.node = fn(ref.node);
  }
  std::vector<Key> producers() const {
    if (!count)
      return {};
    if (!elements && !spans)
      return {{first.node, first.output}};
    std::vector<Key> result;
    std::set<Key> seen;
    std::optional<Key> previous;
    auto visit = [&](const Ref &r) {
      const Key key{r.node, r.output};
      if (previous && *previous == key)
        return;
      previous = key;
      if (seen.insert(key).second)
        result.push_back(key);
    };
    if (spans)
      for (const auto &span : *spans)
        visit(span.first);
    else
      for (const auto &r : *elements)
        visit(r);
    return result;
  }
};
class GraphSramAllocationFailure : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};
enum class DelayedRowMode { None, Whole, WholeAndSplit };
class DelayedRowPlacementRetry : public GraphSramAllocationFailure {
public:
  DelayedRowPlacementRetry(const char *reason, DelayedRowMode mode)
      : GraphSramAllocationFailure(reason), next(mode) {}
  DelayedRowMode next;
};
class ProjectionBandRetry : public GraphSramAllocationFailure {
public:
  ProjectionBandRetry(const char *reason, bool first)
      : GraphSramAllocationFailure(reason), firstAdd(first) {}
  bool firstAdd;
};
class TerminalBandRetry : public GraphSramAllocationFailure {
  using GraphSramAllocationFailure::GraphSramAllocationFailure;
};
class GraphOutputPlacementRetry : public GraphSramAllocationFailure {
  using GraphSramAllocationFailure::GraphSramAllocationFailure;
};
class GraphLocalRowSumRetry : public GraphSramAllocationFailure {
  using GraphSramAllocationFailure::GraphSramAllocationFailure;
};
class IndependentTailRetry : public GraphSramAllocationFailure {
  using GraphSramAllocationFailure::GraphSramAllocationFailure;
};
class GraphPairedSumRetry : public GraphSramAllocationFailure {
  using GraphSramAllocationFailure::GraphSramAllocationFailure;
};
enum class PageSumPlacement { Band, WaveColumnPairs, ColumnPairs, Independent };
const char *pageSumPlacementName(PageSumPlacement placement) {
  switch (placement) {
  case PageSumPlacement::Band:
    return "band";
  case PageSumPlacement::WaveColumnPairs:
    return "wave_column_pairs";
  case PageSumPlacement::ColumnPairs:
    return "column_pairs";
  case PageSumPlacement::Independent:
    return "independent";
  }
  llvm_unreachable("invalid partial-sum placement");
}
PageSumPlacement retryPageSums(PageSumPlacement previous, const GraphPairedSumRetry &error) {
  auto next = PageSumPlacement::Independent;
  if (previous == PageSumPlacement::Band)
    next = PageSumPlacement::WaveColumnPairs;
  if (previous == PageSumPlacement::WaveColumnPairs)
    next = PageSumPlacement::ColumnPairs;
  llvm::errs() << "graph: retrying with partial-sum placement " << pageSumPlacementName(next)
               << ": " << error.what() << "\n";
  return next;
}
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
  bool hasUnboundPayload() const { return external() && data.empty() && size() > 0; }
  I size() const { return product(shape); }
  bool byteWeight() const { return dtype == "i8" || dtype == "f8E4M3FN" || dtype == "f8E8M0FNU"; }
  I bytes() const { return dtype == "f32" ? 4 : byteWeight() ? 1 : 2; }
};
Tensor view(const Tensor &a, const V &indices, V shape) {
  Tensor b;
  b.shape = std::move(shape);
  b.dtype = a.dtype;
  b.constant = a.constant;
  b.sourceOffset = a.sourceOffset + (indices.empty() ? 0 : indices.front());
  b.sourceContiguous = a.sourceContiguous;
  for (I i = 0; i < I(indices.size()); ++i)
    b.sourceContiguous &= indices[i] == indices.front() + i;
  if (a.external()) {
    if (!b.sourceContiguous) {
      // Keep an exact, compact description of the subscript sequence. Equal
      // views of one parameter can then share an upload across compute tiles.
      b.sourceView = a.sourceView + "/indices@" + std::to_string(a.sourceOffset);
      for (size_t i = 0; i < indices.size();) {
        const I stride = i + 1 < indices.size() ? indices[i + 1] - indices[i] : 0;
        size_t end = std::min(i + 2, indices.size());
        while (end < indices.size() && indices[end] - indices[end - 1] == stride)
          ++end;
        b.sourceView += ":" + std::to_string(indices[i]) + "," + std::to_string(stride) + "," +
                        std::to_string(end - i);
        i = end;
      }
    }
    if (a.hasUnboundPayload())
      return b;
    b.data.resize(indices.size() * a.bytes());
    for (size_t i = 0; i < indices.size(); ++i)
      std::memcpy(b.data.data() + i * a.bytes(), a.data.data() + indices[i] * a.bytes(), a.bytes());
  } else
    for (I i : indices)
      b.refs.push_back(a.refs.at(i));
  return b;
}
Tensor sliceRows(const Tensor &a, I first, I count) {
  if (a.shape[0] == 1)
    return a;
  I width = a.size() / a.shape[0];
  V shape = a.shape;
  shape[0] = count;
  return view(a, range(count * width, first * width), shape);
}
Tensor sliceColumns(const Tensor &a, I first, I count, bool pad = false) {
  Tensor b;
  b.shape = {a.shape[0], count};
  b.dtype = a.dtype;
  b.constant = a.constant;
  b.sourceOffset = a.sourceOffset + first;
  b.sourceContiguous = a.sourceContiguous && first == 0 && count == a.shape[1];
  if (a.external() && !b.sourceContiguous)
    b.sourceView = a.sourceView + "/columns@" + std::to_string(a.sourceOffset) + ":" +
                   std::to_string(a.shape[1]) + "," + std::to_string(first) + "," +
                   std::to_string(count);
  if (a.hasUnboundPayload()) {
    if (!pad && first + count > a.shape[1])
      throw std::runtime_error("column view exceeds tensor");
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
        std::memcpy(b.data.data() + dst * b.bytes(), a.data.data() + src * b.bytes(), b.bytes());
      else
        b.refs.push_back(a.refs[src]);
    }
  return b;
}
Tensor concat(const std::vector<Tensor> &parts, I axis = 0) {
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
      t.refs.append(p.refs, 0, p.refs.size());
  else
    for (I row = 0; row < t.shape[0]; ++row)
      for (auto &p : parts)
        t.refs.append(p.refs, row * p.shape[1], p.shape[1]);
  return t;
}
// Transpose the two row indices within each tile by changing compiler views.
// Elements within a row retain their original producer and physical address.
Tensor transposeRowGroups(const Tensor &x, I outer, I inner) {
  const I cols = x.shape[1], tile = outer * inner;
  Tensor result;
  result.shape = x.shape;
  result.dtype = x.dtype;
  for (I start = 0; start < x.shape[0]; start += tile)
    for (I j = 0; j < inner; ++j)
      for (I i = 0; i < outer; ++i)
        result.refs.append(x.refs, (start + i * inner + j) * cols, cols);
  return result;
}
Tensor transpose2dView(const Tensor &x) {
  V indices;
  indices.reserve(x.size());
  for (I c = 0; c < x.shape[1]; ++c)
    for (I r = 0; r < x.shape[0]; ++r)
      indices.push_back(r * x.shape[1] + c);
  return view(x, indices, {x.shape[1], x.shape[0]});
}
mlir::RankedTensorType type(mlir::MLIRContext *c, const Tensor &t) {
  auto e = t.dtype == "f32"         ? mlir::Type(mlir::Float32Type::get(c))
           : t.dtype == "bf16"      ? mlir::Type(mlir::BFloat16Type::get(c))
           : t.dtype == "f8E4M3FN"  ? mlir::Type(mlir::Float8E4M3FNType::get(c))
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
      p = llvm::cast<mlir::DictionaryAttr>(a).getAs<mlir::DictionaryAttr>(member);
    else if (auto array = llvm::dyn_cast<mlir::ArrayAttr>(a))
      p = llvm::cast<mlir::DictionaryAttr>(array[0]).getAs<mlir::DictionaryAttr>("placement");
    else
      p = llvm::cast<mlir::DictionaryAttr>(a);
    return reflect(p);
  }
  mlir::DictionaryAttr reflect(mlir::DictionaryAttr p) const {
    if (!mirrored || text(p, "hemisphere") == "both")
      return p;
    mlir::NamedAttrList a(p);
    a.set("hemisphere", mlir::StringAttr::get(op->getContext(),
                                              text(p, "hemisphere") == "east" ? "west" : "east"));
    return a.getDictionary(op->getContext());
  }
  void set(mlir::DictionaryAttr physical) const;
};
struct CausalGatherView {
  I chain, time, h, w, c, bandRows;
  I band = -1; // A full logical frame, or a window over one band.
  V pixels;
};
struct Node {
  I kernelTileIndex = -1;
  bool independentActivationSides = false;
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
  bool pairedBiasSum = false;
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
  I rotaryEpilogueHeadDim = 0;
  bool localNormalizationRows = false;
  bool normFeaturesInRows = false;
  float planarNormEpsilon = 0;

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
  bool takesResidentWeightHandoff = false;
  I residentWaveHead = -1;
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
// Common, untimed data. A replay cannot access Kernel values, Plan passes,
// native recipe selection, or a Planner through this interface.
static bool hasResidentNativeRoute(Node &node) {
  if (!node.function)
    return false;
  // The tensor task has been consumed when physical regions are placed.
  // Check the actual invocation-wide route in the resulting Schedule.
  auto native = node.function.getOps<fc::schedule::NativeW8TileOp>();
  return !native.empty() && llvm::all_of(native, [](auto tile) {
    return tile.getActivationStream() == 30 &&
           (tile.getResultStream() == 44 ||
            (tile.getUnitId() % 2 == 1 &&
             (tile.getResultStream() == 46 || tile.getResultStream() == 40))) &&
           (tile.getWeightStream() == 24 || tile.getWeightStream() == 26);
  });
}

struct PhysicalGraph {
  mlir::MLIRContext &context;
  fc::target::LPUTargetModel target;
  fc::FfnScheduleStrategy ffnStrategy = fc::FfnScheduleStrategy::Tail;
  mlir::DictionaryAttr policies;
  I argumentCount = 0;
  bool isArgument(const Tensor &value) const {
    return value.constant >= 0 && value.constant < argumentCount;
  }
  bool mxmBufferOverlap = false;
  bool columnInputOverlap = false, columnPipeline = false, columnQK = false;
  bool panelSoftmaxColumns = false, foldPanelReductions = false;
  bool panelFifoOverlap = false, paddedPanelKeyWords = false;
  bool panelDirectFifo = false, panelQueryPipeline = false;
  bool panelBankedColumns = false, panelFifoQueues = false, panelHoldInputs = false;
  bool panelOperandRows = false, panelPairedFifo = false;
  bool pipelinedColumns = false, splitMxmResults = false, independentHalfScales = false;
  // A direct gated projection can stream a taller activation through the
  // same K x N weight tile. Old graphs carry no separate M extent.
  I directColumnRows = 0;
  I columnRows() const {
    return directColumnRows ? directColumnRows : target.memory().bytes_per_word;
  }
  bool persistentState = false;
  bool hasAttention = false;
  llvm::json::Array strategySelections;
  bool distributedConvOutput = false;
  std::vector<Node> nodes;
  std::set<I> persistentAttentionOutputs;
  bool packActivationScales = false; // Paired projection and activation windows.
  I gatherFrameBudget = 2;
  I deltaConstantId = 1000000;
  bool quarterFifoPanels = false;
  bool alternateSumPages = false, usedAlternateSumPages = false;
  PageSumPlacement pageSumPlacement = PageSumPlacement::Band;
  bool shortBiasedAttention = false;
  bool shortVideoIngress = false, residentHeadRotary = false;
  I residentProjectionWidth = 0;
  PhysicalGraph(mlir::MLIRContext &c, fc::target::LPUTargetModel t) : context(c), target(t) {
    const auto paging = fc::target::GraphWeightPaging::resolve(target, {});
    mxmBufferOverlap = paging.overlap && target.throughput().mxm_weight_buffers >= 2;
    policies = paging.attributes(&context, {});
  }
  Tensor columnWords32(const Tensor &matrix) {
    const I n = matrix.shape[1];
    V order;
    order.reserve(matrix.size());
    for (I row = 0; row < matrix.shape[0]; ++row)
      for (I col = 0; col < n; ++col)
        order.push_back((row / 32 * 32 + col % 32) * n + col / 32 * 32 + row % 32);
    return view(matrix, order, matrix.shape);
  }
  // Transpose each matrix in a pair without exchanging the two owners.
  // Applying the inverse view after placement preserves the logical RHS
  // while exposing contiguous K words for the native MXM shift register.
  Tensor pairedMatrixTranspose(const Tensor &matrix) {
    const I rows = matrix.shape[0] / 2, cols = matrix.shape[1];
    V order;
    order.reserve(matrix.size());
    for (I side = 0; side < 2; ++side)
      for (I col = 0; col < cols; ++col)
        for (I row = 0; row < rows; ++row)
          order.push_back((side * rows + row) * cols + col);
    return view(matrix, order, {2 * cols, rows});
  }
};
struct Domain {
  std::array<I, 3> count, src, dst;
};
bool affine(const V &src, const V &dst, Domain &d) {
  I n = src.size();
  if (!n || dst.size() != src.size())
    throw std::runtime_error("empty or inconsistent copy view");
  V divisors;
  for (I i = 1; i <= n; ++i)
    if (n % i == 0)
      divisors.push_back(i);
  for (auto inner = divisors.rbegin(); inner != divisors.rend(); ++inner)
    for (I wave : divisors) {
      if (n % (*inner * wave))
        continue;
      I group = n / (*inner * wave);
      d.count = {*inner, wave, group};
      bool valid = true;
      for (I side = 0; side < 2 && valid; ++side) {
        auto &v = side ? dst : src;
        auto &s = side ? d.dst : d.src;
        s = {*inner > 1 ? v[1] - v[0] : 0, wave > 1 ? v[*inner] - v[0] : 0,
             group > 1 ? v[*inner * wave] - v[0] : 0};
        for (I i = 0; i < n; ++i)
          if (v[i] != v[0] + (i % *inner) * s[0] + (i / *inner % wave) * s[1] +
                          (i / (*inner * wave)) * s[2]) {
            valid = false;
            break;
          }
      }
      if (valid)
        return true;
    }
  return false;
}
class Scheduler {
public:
  mlir::MLIRContext &context;
  const fc::target::LPUTargetModel &target;
  mlir::OpBuilder b;
  mlir::OwningOpRef<mlir::ModuleOp> module;
  mlir::func::FuncOp function;
  mlir::Location loc;
  mlir::DictionaryAttr maskPlacement;
  I cursor = 64, internal = 1000, period, group;
  std::set<I> concurrentTransportStreams;
  bool deferTransportDrains = false, pendingTransportDrain = false;
  llvm::json::Array transportDomains;
  // A complete passive transfer is an independently schedulable SRAM-to-SRAM
  // region. Keep all its byte planes and the matching SR write in lockstep.
  struct TransferRegion {
    mlir::Operation *first, *last;
    size_t report;
  };
  std::vector<TransferRegion> transferRegions;
  std::string transportPhase = "initialization";
  llvm::StringRef selectedScalarPack;
  bool gatherScalarColumns = false;
  bool pairedBroadcast = false;
  std::string transportReason = "initialization_layout";
  bool consumerMulticast = false;
  bool independentTapStreams = false;
  I linkerScratchSlice() const { return fc::planar_graph_scratch_slice(target); }
  bool planarTransport() const {
    const auto wide = (*module)->getAttrOfType<mlir::BoolAttr>("ftlpu.sxm_wide");
    return wide && wide.getValue();
  }
  std::function<mlir::DictionaryAttr(mlir::DictionaryAttr, llvm::ArrayRef<mlir::DictionaryAttr>)>
      requestTransportBuffer;
  mlir::DictionaryAttr transportBuffer(mlir::DictionaryAttr preferred,
                                       llvm::ArrayRef<mlir::DictionaryAttr> protectedBuffers) {
    if (requestTransportBuffer)
      return requestTransportBuffer(preferred, protectedBuffers);
    return preferred;
  }
  Scheduler(mlir::MLIRContext &c, const fc::target::LPUTargetModel &t)
      : context(c), target(t), b(&c), loc(b.getUnknownLoc()) {
    period = target.memory().bytes_per_word / target.throughput().mem_read_bytes_per_cycle;
    group = target.streams().mem_slices_per_register_group;
    module = mlir::ModuleOp::create(loc);
    (*module)->setAttr("ftlpu.target", target.to_attribute(&context));
    function = mlir::func::FuncOp::create(
        loc, "resident",
        b.getFunctionType({mlir::RankedTensorType::get({1, 32}, b.getF32Type())}, {}));
    module->push_back(function);
    b.setInsertionPointToEnd(function.addEntryBlock());
  }
  mlir::Attribute attr(const llvm::json::Value &v) {
    if (auto n = v.getAsInteger())
      return b.getI64IntegerAttr(*n);
    if (auto n = v.getAsBoolean())
      return b.getBoolAttr(*n);
    if (auto n = v.getAsNumber())
      return b.getF32FloatAttr(*n);
    if (auto s = v.getAsString())
      return b.getStringAttr(*s);
    if (auto a = v.getAsArray()) {
      llvm::SmallVector<mlir::Attribute> attrs;
      for (auto &x : *a)
        attrs.push_back(attr(x));
      return b.getArrayAttr(attrs);
    }
    throw std::runtime_error("unsupported schedule attribute");
  }
  mlir::DictionaryAttr dict(const J &j) {
    mlir::NamedAttrList a;
    for (auto &kv : j)
      a.set(kv.first, llvm::StringRef(kv.first).ends_with("immediate")
                          ? mlir::Attribute(b.getF32FloatAttr(*kv.second.getAsNumber()))
                          : attr(kv.second));
    return a.getDictionary(&context);
  }
  mlir::DictionaryAttr change(mlir::DictionaryAttr p, const J &j) {
    mlir::NamedAttrList a(p);
    for (auto &kv : j)
      a.set(kv.first, attr(kv.second));
    return a.getDictionary(&context);
  }
  llvm::json::Array array(const V &v) {
    llvm::json::Array a;
    for (I x : v)
      a.push_back(x);
    return a;
  }
  mlir::DictionaryAttr placement(std::string kind, V ids, std::string h, I bank, I row,
                                 I count = 0) {
    return dict(J{{"kind", kind},
                  {"slices", array(ids)},
                  {"hemisphere", h},
                  {"bank", bank},
                  {"base_row", row},
                  {"instruction_count", count},
                  {"address_stride", 1}});
  }
  mlir::Operation *emit(llvm::StringRef name, J attrs) {
    // A transport can finish while a concurrent projection still owns its
    // instruction image. Publish its reload boundary only at the group end.
    if (name == "timeline" && deferTransportDrains &&
        attrs.getString("name").value_or("").starts_with("imem.drain.")) {
      pendingTransportDrain = true;
      return nullptr;
    }
    mlir::OperationState s(loc, ("ftlpu.schedule." + name).str());
    s.addAttributes(dict(attrs).getValue());
    if (name == "vxm") {
      s.addOperands({function.getArgument(0), function.getArgument(0)});
      s.addTypes(function.getArgument(0).getType());
    }
    return b.create(s);
  }
  mlir::Value binding(const Tensor &t, mlir::DictionaryAttr p, std::string access, I index,
                      std::string name, mlir::Value input = {}) {
    // Bindings are hardware addresses even when no FU issue happens to read
    // them. Validate immutable constants and archived outputs as well.
    const auto checkSlices = [&](mlir::ArrayAttr ids) {
      if (!ids)
        return;
      for (auto id : ids) {
        const I slice = llvm::cast<mlir::IntegerAttr>(id).getInt();
        if (slice < 0 || slice >= target.memory().slices_per_hemisphere)
          throw std::runtime_error(
              "graph binding slice outside target: " + name + ", slice=" + std::to_string(slice) +
              ", limit=" + std::to_string(target.memory().slices_per_hemisphere));
      }
    };
    checkSlices(p.getAs<mlir::ArrayAttr>("slices"));
    checkSlices(p.getAs<mlir::ArrayAttr>("page_storage_slices"));
    mlir::OperationState s(loc, "ftlpu.schedule.binding");
    if (input)
      s.addOperands(input);
    s.addTypes(type(&context, t));
    s.addAttributes(
        dict(J{{"access", access},
               {"index", index},
               {"role", access == "input"
                            ? (p.getAs<mlir::BoolAttr>("paged_weight") ? "weight" : "activation")
                            : "result"},
               {"name", name},
               {"bytes", t.size() * t.bytes()}})
            .getValue());
    s.addAttribute("placement", p);
    return b.create(s)->getResult(0);
  }
  void set(mlir::Operation *o, llvm::StringRef name, I n) {
    o->setAttr(name, b.getI64IntegerAttr(n));
  }
  mlir::Operation *mem(I cycle, mlir::DictionaryAttr p, I plane, std::string opcode, I address,
                       I stream, std::array<I, 3> count = {1, 1, 1},
                       std::array<I, 3> stride = {0, 0, 0}, std::array<I, 3> interval = {1, 1, 1}) {
    return emit("mem_transfer", J{{"cycle", cycle},
                                  {"hemisphere", I(text(p, "hemisphere") == "west")},
                                  {"slice", slices(p).at(plane)},
                                  {"bank", field(p, "bank")},
                                  {"opcode", opcode},
                                  {"address", address},
                                  {"packed_stream", stream},
                                  {"repeat_count", count[0]},
                                  {"repeat_interval", interval[0]},
                                  {"address_stride", stride[0]},
                                  {"wave_count", count[1]},
                                  {"wave_interval", interval[1]},
                                  {"wave_address_stride", stride[1]},
                                  {"group_count", count[2]},
                                  {"group_interval", interval[2]},
                                  {"group_address_stride", stride[2]}});
  }
  void sxm(I cycle, std::string h, std::string opcode, V sources, V destinations, V map,
           I count = 1, I interval = 1, I row = -1, I waves = 1, I waveInterval = 1,
           I mapStride = 0) {
    J a{{"cycle", cycle},
        {"hemisphere", I(h == "west")},
        {"opcode", opcode},
        {"source_streams", array(sources)},
        {"destination_streams", array(destinations)},
        {"permute_map", array(map)},
        {"weight_layout", "resident_layout_bridge"},
        {"repeat_count", count},
        {"repeat_interval", interval},
        {"wave_count", waves},
        {"wave_interval", waveInterval}};
    if (row >= 0)
      a["output_row"] = row;
    if (mapStride)
      a["permute_map_stride"] = mapStride;
    if (opcode == "transpose" && sources.size() == 2)
      a["input_row"] = 9;
    emit("sxm", std::move(a));
  }
  bool sameCopyFormat(mlir::DictionaryAttr src, mlir::DictionaryAttr dst) {
    const auto bf16Pair = [](mlir::DictionaryAttr p) {
      const auto kind = text(p, "kind");
      return kind == "fp16_hemisphere_pair_planar" || kind == "fp16_pair_planar" ||
             kind == "fp16_mxm_distributed_16" ||
             kind == "fp16_mxm_block4_partition_distributed_16" ||
             kind == "fp16_vxm_distributed_16" || kind == "fp16_scalar_broadcast_planar" ||
             kind == "fp32_quad_planar" || kind == "fp32_scalar_broadcast_planar";
    };
    const auto ss = slices(src), ds = slices(dst);
    return bf16Pair(src) && bf16Pair(dst) &&
           ((ss.size() == 2 && ds.size() == 2) ||
            (ss.size() == 4 && ds.size() == 4 && text(src, "kind").find("fp32_") == 0 &&
             text(dst, "kind").find("fp32_") == 0));
  }
  bool directPassiveCopy(mlir::DictionaryAttr src, mlir::DictionaryAttr dst) {
    if (!sameCopyFormat(src, dst))
      return false;
    const auto ss = slices(src), ds = slices(dst);
    return text(src, "hemisphere") != text(dst, "hemisphere") ||
           llvm::all_of(llvm::zip(ss, ds), [&](auto planes) {
             // FP32 has four byte planes. A shifted quad can cross SR columns
             // for its low pair while its high pair remains in the same one.
             // Every plane needs a real hop; otherwise use the passive bridge.
             return std::get<0>(planes) / group != std::get<1>(planes) / group;
           });
  }
  void scalarDomain(mlir::DictionaryAttr src, mlir::DictionaryAttr dst, I a, I z, const Domain &d,
                    bool tapLocal = false, I passiveReady = -1) {
    I beat = cursor + 32, n = product(V(d.count.begin(), d.count.end()));
    auto ss = slices(src), ds = slices(dst);
    std::array<I, 3> intervals = {period, d.count[0] * period, d.count[0] * d.count[1] * period};
    if (directPassiveCopy(src, dst)) {
      auto *before = &function.front().back();
      // An immediately preceding native frame can prove its own drain.
      // Use that bound only for this direct, cross-side affine transfer.
      if (passiveReady >= cursor && passiveReady <= beat &&
          text(src, "hemisphere") != text(dst, "hemisphere"))
        beat = passiveReady;
      // The preceding passive domain advanced the cursor past its last MEM
      // write on every superlane. There is no inward ALU operand to launch
      // early here. Reuse that drain only at an adjacent serial boundary.
      if (!deferTransportDrains && !pendingTransportDrain && concurrentTransportStreams.empty() &&
          !transferRegions.empty() && transferRegions.back().last == before) {
        const auto *prior = transportDomains[transferRegions.back().report].getAsObject();
        if (prior && prior->getInteger("end") == cursor)
          beat = cursor;
      }
      // MEM pipelines consecutive vectors with one-cycle issue spacing;
      // superlane skew is a drain latency, not a four-cycle initiation
      // interval. Native Conv/projection domains use the same contract.
      const std::array<I, 3> copyIntervals = {1, d.count[0], d.count[0] * d.count[1]};
      I maxLatency = 0;
      I copyStream = 20;
      const I directions = target.streams().streams_per_direction;
      // Independent mirrored rows on disjoint MEM queues can be in flight
      // together. Rotate closed tap domains through the bridge SR pool.
      if (tapLocal && independentTapStreams && concurrentTransportStreams.empty() &&
          !deferTransportDrains && !ss.empty() && directions - copyStream >= I(ss.size())) {
        // A mirrored tap uses the same stream number in both directions.
        // Leave 24..27 free for the score drain and the VXM read pair
        // that overlaps it. Rotate over the remaining complete byte pairs.
        if (directions == 32 && ss.size() == 2) {
          constexpr std::array<I, 4> tapPorts{20, 22, 28, 30};
          copyStream = tapPorts[transferRegions.size() % tapPorts.size()];
        } else
          copyStream +=
              I(transferRegions.size() % ((directions - copyStream) / ss.size())) * I(ss.size());
      }
      for (; copyStream + I(ss.size()) <= directions; ++copyStream) {
        bool free = true;
        for (I p = 0; p < I(ss.size()); ++p)
          free &= !concurrentTransportStreams.count(copyStream + p) &&
                  !concurrentTransportStreams.count(directions + copyStream + p);
        if (free)
          break;
      }
      if (copyStream + I(ss.size()) > directions)
        throw GraphSramAllocationFailure("no independent passive transport SR range");
      for (I p = 0; p < I(ss.size()); ++p) {
        I sourceGroup = ss[p] / group, destGroup = ds[p] / group;
        I readStream = copyStream + p, writeStream = copyStream + p, latency = 0;
        if (text(src, "hemisphere") != text(dst, "hemisphere")) {
          readStream += target.streams().streams_per_direction;
          // Passive SR crosses at the VXM input boundary, without traversing
          // the ALU chain. Include the two MEM/bridge boundary cycles only.
          latency = sourceGroup + destGroup + 2;
        } else if (sourceGroup < destGroup) {
          latency = destGroup - sourceGroup;
        } else if (sourceGroup > destGroup) {
          readStream += target.streams().streams_per_direction;
          writeStream += target.streams().streams_per_direction;
          latency = sourceGroup - destGroup;
        }
        mem(beat, src, p, "read", field(src, "base_row") + a, readStream, d.count, d.src,
            copyIntervals);
        mem(beat + latency, dst, p, "write", field(dst, "base_row") + z, writeStream, d.count,
            d.dst, copyIntervals);
        if (tapLocal) {
          auto near = change(dst, J{{"hemisphere", text(src, "hemisphere")}});
          mem(beat + sourceGroup - destGroup, near, p, "write_tap", field(near, "base_row") + z,
              readStream, d.count, d.dst, copyIntervals);
        }
        maxLatency = std::max(maxLatency, latency);
      }
      // A passive copy has no ALU pipeline to drain. Its final word is
      // visible after the route latency and the last superlane's skew.
      cursor = beat + (n - 1) + maxLatency + target.throughput().tile_rows;
      transferRegions.push_back(
          {before->getNextNode(), &function.front().back(), transportDomains.size()});
      transportDomains.push_back(J{{"phase", transportPhase},
                                   {"reason", transportReason},
                                   {"route", tapLocal ? "passive_sr_multicast" : "passive_sr"},
                                   {"local_tap", tapLocal},
                                   {"start", beat},
                                   {"end", cursor},
                                   {"vectors", n},
                                   {"byte_planes", I(ss.size())},
                                   {"source_side", text(src, "hemisphere")},
                                   {"source_slice", ss[0]},
                                   {"source_bank", field(src, "bank")},
                                   {"source_row", field(src, "base_row") + a},
                                   {"destination_side", text(dst, "hemisphere")},
                                   {"destination_slice", ds[0]},
                                   {"destination_bank", field(dst, "bank")},
                                   {"destination_row", field(dst, "base_row") + z}});
      return;
    }
    if (sameCopyFormat(src, dst)) {
      // A local same-column copy cannot tap its own newly emitted SR.
      // Route unchanged byte planes through the opposite hemisphere instead
      // of using legacy arbitrary-SR/FP32 VXM casts.
      const auto from = text(src, "hemisphere");
      auto temp = placement(ss.size() == 4 ? "fp32_quad_planar" : "fp16_pair_planar",
                            range(ss.size(), linkerScratchSlice()),
                            from == "east" ? "west" : "east", 0, 0, n);
      temp = transportBuffer(temp, {src, dst});
      Domain first = d;
      first.dst = {1, d.count[0], d.count[0] * d.count[1]};
      scalarDomain(src, temp, a, 0, first);
      Domain second = d;
      second.src = first.dst;
      scalarDomain(temp, dst, 0, z, second);
      return;
    }
    throw GraphSramAllocationFailure(
        "transport cannot change precision; require an explicit NVX1 conversion at " +
        transportPhase);
  }
  void copy(mlir::DictionaryAttr src, mlir::DictionaryAttr dst, const V &indices, const V &offsets,
            bool tapLocal = false, I passiveReady = -1) {
    if (tapLocal &&
        (text(src, "hemisphere") == "both" || text(dst, "hemisphere") == "both" ||
         text(src, "hemisphere") == text(dst, "hemisphere") || !directPassiveCopy(src, dst)))
      throw GraphSramAllocationFailure("multicast requires a disjoint cross-hemisphere route");
    if (text(dst, "hemisphere") == "both") {
      for (auto h : {"east", "west"})
        copy(src, change(dst, J{{"hemisphere", h}}), indices, offsets);
      return;
    }
    if (text(src, "hemisphere") == "both")
      src = change(src, J{{"hemisphere", text(dst, "hemisphere")}});
    if (src == dst && indices == offsets)
      return;
    if (overlap(src, dst)) {
      auto temp = change(src, J{{"hemisphere", text(src, "hemisphere") == "west" ? "east" : "west"},
                                {"slices", array(range(slices(src).size(), linkerScratchSlice()))},
                                {"base_row", 0},
                                {"bank", text(src, "hemisphere") == "west" ? 0 : 1},
                                {"instruction_count", I(indices.size())}});
      temp = transportBuffer(temp, {src, dst});
      copy(src, temp, indices, range(indices.size()));
      copy(temp, dst, range(indices.size()), offsets);
      return;
    }
    Domain d;
    if (affine(indices, offsets, d)) {
      scalarDomain(src, dst, indices[0], offsets[0], d, tapLocal, passiveReady);
      return;
    }
    const bool batchRows = directPassiveCopy(src, dst);
    struct CopyRegion {
      I source, destination;
      Domain domain;
    };
    const auto regions = [&](const V &reads, const V &writes) {
      std::vector<CopyRegion> result;
      I pos = 0, n = reads.size();
      while (pos < n) {
        I a = pos + 1 < n ? reads[pos + 1] - reads[pos] : 0;
        I z = pos + 1 < n ? writes[pos + 1] - writes[pos] : 0, end = pos + 1;
        while (end < n && reads[end] - reads[end - 1] == a && writes[end] - writes[end - 1] == z)
          ++end;
        const I width = end - pos;
        Domain domain{{width, 1, 1}, {a, 0, 0}, {z, 0, 0}};
        // Preserve complete affine rows, including partially populated pages.
        constexpr I maxCount = I{1} << 16, maxInterval = (I{1} << 24) - 1;
        const auto fits = [](I stride) { return stride >= -(I{1} << 19) && stride < (I{1} << 19); };
        if (batchRows && width > 1 && width <= maxCount && width <= n - end && fits(a) && fits(z)) {
          const I readRow = reads[end] - reads[pos], writeRow = writes[end] - writes[pos];
          const I limit = std::min({maxCount, maxInterval / width, (n - pos) / width});
          if (fits(readRow) && fits(writeRow)) {
            while (domain.count[1] < limit && reads[end] - reads[end - width] == readRow &&
                   writes[end] - writes[end - width] == writeRow) {
              I column = 1;
              while (column < width && reads[end + column] - reads[end + column - 1] == a &&
                     writes[end + column] - writes[end + column - 1] == z)
                ++column;
              if (column != width)
                break;
              ++domain.count[1];
              end += width;
            }
            if (domain.count[1] > 1) {
              domain.src[1] = readRow;
              domain.dst[1] = writeRow;
            }
          }
        }
        result.push_back({reads[pos], writes[pos], domain});
        pos = end;
      }
      return result;
    };
    auto best = regions(indices, offsets);
    // These physical queues are disjoint (overlap was handled above), so
    // independent destination words need not follow logical tensor order.
    // Plan a source- or destination-major traversal before forming the affine
    // domain. A token/head/feature view can otherwise fragment one affine
    // address map into thousands of tiny copies and pipeline drains.
    if (batchRows && std::set<I>(offsets.begin(), offsets.end()).size() == offsets.size()) {
      V order = range(indices.size()), reads, writes;
      reads.reserve(indices.size());
      writes.reserve(offsets.size());
      for (bool sourceMajor : {true, false}) {
        std::sort(order.begin(), order.end(), [&](I a, I b) {
          return sourceMajor ? std::tie(indices[a], offsets[a]) < std::tie(indices[b], offsets[b])
                             : std::tie(offsets[a], indices[a]) < std::tie(offsets[b], indices[b]);
        });
        reads.clear();
        writes.clear();
        for (I i : order) {
          reads.push_back(indices[i]);
          writes.push_back(offsets[i]);
        }
        if (affine(reads, writes, d)) {
          scalarDomain(src, dst, reads.front(), writes.front(), d, tapLocal, passiveReady);
          return;
        }
        auto candidate = regions(reads, writes);
        if (candidate.size() < best.size())
          best = std::move(candidate);
      }
    }
    for (const auto &part : best)
      scalarDomain(src, dst, part.source, part.destination, part.domain, tapLocal);
  }
  void unpack(mlir::DictionaryAttr source, mlir::DictionaryAttr dest, const V &shape,
              const V &indices, const V &offsets, I onlyResidue = -1, I sourceGroups = 1,
              bool issueSxm = true) {
    auto wide = function->getParentOfType<mlir::ModuleOp>()->getAttrOfType<mlir::BoolAttr>(
        "ftlpu.sxm_wide");
    // Repeat one packed BF16 row through the FIFO transpose. Each
    // output word broadcasts a distinct input lane, so a partial word
    // writes only its live columns. Both sides own identical inputs.
    const I lanes=target.memory().bytes_per_word;
    if (lanes>32 && issueSxm && onlyResidue<0 && sourceGroups==1 &&
        shape.size()==2 && shape[1]>0 && shape[1]<=lanes &&
        text(source,"kind")=="fp16_pair_planar" && text(source,"hemisphere")=="both" &&
        text(dest,"kind")=="fp16_scalar_broadcast_planar" && text(dest,"hemisphere")=="both" &&
        slices(source).size()==2 && slices(dest).size()==2 &&
        I(indices.size())==shape[0]*shape[1] && indices==range(indices.size()) && offsets==indices) {
      using E=fc::target::StreamEndpoint;
      using D=fc::target::StreamDirection;
      const I sl=target.throughput().tile_rows,streams=target.streams().streams_per_direction;
      const I latency=ftlpu::sxm_fifo::first_output_cycle(lanes,sl);
      for (I row=0;row<shape[0];++row) {
        I capture=cursor;
        for (I id:slices(source))
          capture=std::max(capture,cursor+target.transport_latency(E::Mem,E::SxmInput,D::East,id).value());
        for (I side=0;side<2;++side) {
          const auto h=side?"west":"east";
          auto from=change(source,J{{"hemisphere",h}}), to=change(dest,J{{"hemisphere",h}});
          emit("sxm",J{{"cycle",capture},{"hemisphere",side},{"opcode","transpose"},
              {"source_streams",array({16,17})},{"destination_streams",array({streams+4,streams+5})},
              {"permute_map",array(V(lanes,0))},{"weight_layout","vector_columns"}});
          for (I b=0;b<2;++b) {
            const auto rd=capture-target.transport_latency(E::Mem,E::SxmInput,D::East,slices(from)[b]).value();
            const auto wr=capture+latency+target.transport_latency(E::SxmResult,E::Mem,D::West,slices(to)[b]).value();
            mem(rd,from,b,"read",field(from,"base_row")+row,16+b,{lanes,1,1},{0,0,0});
            mem(wr,to,b,"write",field(to,"base_row")+row*shape[1],streams+4+b,{shape[1],1,1},{1,0,0});
            cursor=std::max<I>(cursor,wr+lanes+sl);
          }
        }
      }
      return;
    }
    bool pairedWords = wide && wide.getValue() && onlyResidue < 0 && sourceGroups == 1 &&
                       issueSxm && text(source, "kind") == "fp16_hemisphere_pair_planar" &&
                       slices(source).size() == 2 && slices(dest).size() == 2 &&
                       shape[1] % 64 == 0 && indices.size() % 32 == 0;
    for (I i = 0; pairedWords && i < I(indices.size()); i += 32)
      for (I lane = 0; lane < 32; ++lane)
        pairedWords &= indices[i] % 32 == 0 && indices[i + lane] == indices[i] + lane;
    if (pairedWords || (planarTransport() && wide && wide.getValue() &&
                        text(source, "kind") == "fp16_hemisphere_pair_planar" &&
                        shape[1] % 64 == 0 && onlyResidue < 0 && sourceGroups == 1 && issueSxm)) {
      // Native MXM results alternate N32 words between hemispheres. Interpret
      // each side as its own packed matrix, then use the wide SXM unpack and
      // passive cross-side transport. The legacy VXM bridge cannot select an
      // arbitrary lane stream on a fixed ALU input port.
      const V compactShape{shape[0], shape[1] / 2};
      for (I side = 0; side < 2; ++side) {
        V selected, selectedOffsets;
        for (I i = 0; i < I(indices.size()); ++i) {
          const I row = indices[i] / shape[1], column = indices[i] % shape[1];
          if (column / 32 % 2 != side)
            continue;
          selected.push_back(row * compactShape[1] + column / 64 * 32 + column % 32);
          selectedOffsets.push_back(offsets[i]);
        }
        if (selected.empty())
          continue;
        auto from =
            change(source, J{{"kind", "fp16_pair_planar"}, {"hemisphere", side ? "west" : "east"}});
        unpack(from, dest, compactShape, selected, selectedOffsets);
      }
      return;
    }
    bool wholeWords =
        lanes==32 && wide && wide.getValue() && onlyResidue < 0 && sourceGroups == 1 && issueSxm &&
        ((text(source, "kind") == "fp16_pair_planar" && slices(source).size() == 2) ||
         (text(source, "kind") == "fp32_quad_planar" && slices(source).size() == 4)) &&
        slices(source).size() == slices(dest).size() &&
        (text(source, "hemisphere") == "both" || text(dest, "hemisphere") == "both" ||
         text(source, "hemisphere") == text(dest, "hemisphere")) &&
        indices.size() % 32 == 0 && shape[1] % 32 == 0;
    for (I i = 0; wholeWords && i < I(indices.size()); i += 32)
      for (I lane = 0; lane < 32; ++lane)
        wholeWords &= indices[i] % 32 == 0 && indices[i + lane] == indices[i] + lane;
    if (wholeWords) {
      // Repeat a packed word as 32 SXM rows; transposition broadcasts each
      // element to one scalar-planar word. This is the inverse of pack().
      // Wide SXM permutes opaque 16-bit elements. FP32 uses two serial
      // byte-pair passes with identical indices; no arithmetic conversion.
      I nextWord = cursor + 32;
      const bool train = pairedBroadcast && !overlap(source, dest) && slices(source).size() == 4 &&
                         indices.size() == 64 && text(dest, "hemisphere") == "both" &&
                         text(source, "hemisphere") == "both";
      // Keep the MXM activation and weight ports free during the scalar
      // broadcast. All four SXM reads remain visible to SR arbitration.
      const I sxmBase = train && target.streams().streams_per_direction >= 24 ? 20 : 16;
      for (I plane = 0; plane < I(slices(source).size()); plane += 2)
        for (I i = 0; i < I(indices.size()); i += 32) {
          V selected(offsets.begin() + i, offsets.begin() + i + 32);
          Domain write;
          if (!affine(range(32), selected, write))
            throw std::runtime_error("non-affine wide scalar output");
          const std::array<I, 3> wi = {1, write.count[0], write.count[0] * write.count[1]};
          const auto wordAddress = [&](I i) {
            return indices[i] % shape[1] / 32 * shape[0] + indices[i] / shape[1];
          };
          const I address = wordAddress(i);
          I copies = 1, sourceStep = 0, destStep = 0;
          if (gatherScalarColumns && write.count[0] == 32 && i + 32 < I(indices.size()) &&
              !overlap(source, dest)) {
            sourceStep = wordAddress(i + 32) - address;
            destStep = offsets[i + 32] - selected.front();
            while (copies < 32 && i + 32 * copies < I(indices.size())) {
              const I next = i + 32 * copies;
              if (wordAddress(next) != address + copies * sourceStep)
                break;
              bool same = true;
              for (I lane = 0; lane < 32 && same; ++lane)
                same = offsets[next + lane] == selected[lane] + copies * destStep;
              if (!same)
                break;
              ++copies;
            }
          }
          const I capture = train ? nextWord : cursor + 32;
          nextWord = capture + copies * ftlpu::sxm_fifo::width;
          I end = capture + 80;
          for (I side = 0; side < 2; ++side) {
            const std::string hemi = side ? "west" : "east";
            if (text(dest, "hemisphere") != "both" && text(dest, "hemisphere") != hemi)
              continue;
            if (text(source, "hemisphere") != "both" && text(source, "hemisphere") != hemi)
              continue;
            auto from = change(source, J{{"hemisphere", hemi}}),
                 to = change(dest, J{{"hemisphere", hemi}});
            emit("sxm", J{{"cycle", capture},
                          {"hemisphere", side},
                          {"opcode", "transpose"},
                          {"source_streams", array({sxmBase + side * 2, sxmBase + 1 + side * 2})},
                          {"destination_streams", array({36 + side * 2, 37 + side * 2})},
                          {"permute_map", array(range(32))},
                          {"weight_layout", "wide_matrix"},
                          {"repeat_count", copies},
                          {"repeat_interval", 32},
                          {"wave_count", 1},
                          {"wave_interval", 32}});
            for (I byte = 0; byte < 2; ++byte) {
              const I rd = *target.transport_latency(
                  fc::target::StreamEndpoint::Mem, fc::target::StreamEndpoint::SxmInput,
                  fc::target::StreamDirection::East, slices(from)[plane + byte]);
              const I wr = *target.transport_latency(
                  fc::target::StreamEndpoint::SxmResult, fc::target::StreamEndpoint::Mem,
                  fc::target::StreamDirection::West, slices(to)[plane + byte]);
              mem(capture - rd, from, plane + byte, "read", field(from, "base_row") + address,
                  sxmBase + side * 2 + byte, {32, copies, 1}, {0, sourceStep, 0}, {1, 32, 1});
              if (copies > 1)
                mem(capture + ftlpu::sxm_fifo::output_offset + wr, to, plane + byte, "write",
                    field(to, "base_row") + selected[0], 36 + side * 2 + byte, {32, copies, 1},
                    {write.dst[0], destStep, 0}, {1, 32, 1});
              else
                mem(capture + ftlpu::sxm_fifo::output_offset + wr, to, plane + byte, "write",
                    field(to, "base_row") + selected[0], 36 + side * 2 + byte, write.count,
                    write.dst, wi);
              end = std::max(end, capture + ftlpu::sxm_fifo::output_offset + wr + 36);
            }
          }
          cursor = end + (copies - 1) * 32;
          i += (copies - 1) * 32;
        }
      if (text(source, "hemisphere") != "both" && text(dest, "hemisphere") == "both") {
        auto local = change(dest, J{{"hemisphere", text(source, "hemisphere")}});
        auto peer =
            change(dest, J{{"hemisphere", text(source, "hemisphere") == "east" ? "west" : "east"}});
        copy(local, peer, offsets, offsets);
      }
      return;
    }
    // SXM operates on one hemisphere. "both" is a storage contract, not a
    // physical SXM endpoint: broadcast the completed scalar words explicitly.
    if (text(dest, "hemisphere") == "both") {
      auto local = change(dest, J{{"hemisphere", "east"}});
      unpack(source, local, shape, indices, offsets, onlyResidue, sourceGroups, issueSxm);
      copy(local, change(dest, J{{"hemisphere", "west"}}), offsets, offsets);
      return;
    }
    if (text(source, "hemisphere") == "both" && text(dest, "hemisphere") != "both")
      source = change(source, J{{"hemisphere", text(dest, "hemisphere")}});
    if (text(source, "kind") != "fp16_hemisphere_pair_planar" &&
        text(source, "hemisphere") != "both" &&
        text(source, "hemisphere") != text(dest, "hemisphere")) {
      if (onlyResidue >= 0 || offsets.empty() ||
          *std::max_element(offsets.begin(), offsets.end()) >= target.memory().sram_depth_rows)
        throw std::runtime_error("cross-hemisphere unpack requires a bounded complete view");
      auto temporary =
          change(dest, J{{"hemisphere", text(source, "hemisphere")},
                         {"slices", array(range(slices(dest).size(), linkerScratchSlice()))},
                         {"bank", 0},
                         {"base_row", 0}});
      temporary = transportBuffer(temporary, {source, dest});
      unpack(source, temporary, shape, indices, offsets, onlyResidue, sourceGroups, issueSxm);
      copy(temporary, dest, offsets, offsets);
      return;
    }
    const I lanesPerWord=target.memory().bytes_per_word;
    const bool nativeFifo=lanesPerWord!=32 && lanesPerWord==ftlpu::sxm_fifo::width;
    if ((planarTransport() || nativeFifo) && onlyResidue < 0 && sourceGroups == 1 &&
        issueSxm &&
        ((text(source, "kind") == "fp16_pair_planar" && slices(source).size() == 2) ||
         (text(source, "kind") == "fp32_quad_planar" && slices(source).size() == 4)) &&
        slices(source).size() == slices(dest).size()) {
      // Capture an ordinary packed word for a full FIFO tile. Wide transpose emits
      // its lanes as scalar rows; write only the lanes requested by the view.
      // Repeated lanes use another capture, so one MEM ICU never writes two
      // different addresses in the same cycle. No chip-size timing constant
      // or distributed16 staging is needed for a partial word.
      struct ScalarWord {
        I address;
        std::map<I, I> laneOffsets;
      };
      std::vector<ScalarWord> groups;
      const bool groupColumns = gatherScalarColumns && !overlap(source, dest);
      std::map<I, std::map<I, V>> wordLanes;
      for (I i = 0; i < I(indices.size()); ++i) {
        const I column = indices[i] % shape[1];
        const I address = (column / lanesPerWord) * shape[0] + indices[i] / shape[1], lane = column % lanesPerWord;
        if (groupColumns) {
          wordLanes[address][lane].push_back(offsets[i]);
        } else {
          if (groups.empty() || groups.back().address != address ||
              groups.back().laneOffsets.count(lane))
            groups.push_back({address, {}});
          groups.back().laneOffsets[lane] = offsets[i];
        }
      }
      // A capture supplies each lane once. Fill the same capture with the
      // nth use of every requested lane, regardless of logical consumer order.
      for (const auto &[address, lanes] : wordLanes) {
        const size_t first = groups.size();
        for (const auto &[lane, places] : lanes) {
          while (groups.size() < first + places.size())
            groups.push_back({address, {}});
          for (size_t n = 0; n < places.size(); ++n)
            groups[first + n].laneOffsets[lane] = places[n];
        }
      }
      const std::string hemi = text(source, "hemisphere");
      const I side = hemi == "west";
      for (I plane = 0; plane < I(slices(source).size()); plane += 2)
        for (const auto &word : groups) {
          const I capture = cursor + lanesPerWord;
          I end = capture + 2*lanesPerWord;
          emit("sxm", J{{"cycle", capture},
                        {"hemisphere", side},
                        {"opcode", "transpose"},
                        {"source_streams", array({16 + side * 2, 17 + side * 2})},
                        {"destination_streams", array({36 + side * 2, 37 + side * 2})},
                        {"permute_map", array(range(lanesPerWord))},
                        {"weight_layout", "wide_matrix"},
                        {"repeat_count", 1},
                        {"repeat_interval", lanesPerWord},
                        {"wave_count", 1},
                        {"wave_interval", lanesPerWord}});
          V beats, rows;
          Domain writes;
          if (gatherScalarColumns)
            for (auto [lane, offset] : word.laneOffsets) {
              beats.push_back(lane);
              rows.push_back(offset);
            }
          const bool compact = !beats.empty() && affine(beats, rows, writes);
          if (compact)
            for (auto &interval : writes.src)
              interval = std::max<I>(interval, 1);
          for (I byte = 0; byte < 2; ++byte) {
            const I rd = *target.transport_latency(
                fc::target::StreamEndpoint::Mem, fc::target::StreamEndpoint::SxmInput,
                fc::target::StreamDirection::East, slices(source)[plane + byte]);
            const I wr = *target.transport_latency(
                fc::target::StreamEndpoint::SxmResult, fc::target::StreamEndpoint::Mem,
                fc::target::StreamDirection::West, slices(dest)[plane + byte]);
            mem(capture - rd, source, plane + byte, "read",
                field(source, "base_row") + word.address, 16 + side * 2 + byte, {lanesPerWord, 1, 1});
            if (compact)
              mem(capture + ftlpu::sxm_fifo::output_offset + wr + beats.front(), dest, plane + byte,
                  "write", field(dest, "base_row") + rows.front(), 36 + side * 2 + byte,
                  writes.count, writes.dst, writes.src);
            else
              for (auto [lane, offset] : word.laneOffsets)
                mem(capture + ftlpu::sxm_fifo::output_offset + wr + lane, dest, plane + byte,
                    "write", field(dest, "base_row") + offset, 36 + side * 2 + byte, {1, 1, 1});
            end = std::max(end, capture + ftlpu::software::sxm_timing::wide_tile::output_offset +
                                    wr + lanesPerWord + target.throughput().tile_rows);
          }
          cursor = end;
        }
      return;
    }
    I rows = shape[0], columns = shape[1];
    bool paired = text(source, "kind") == "fp16_hemisphere_pair_planar";
    I step = paired ? 64 : 32;
    std::map<I, std::set<I>> wordLanes;
    for (I ix : indices)
      wordLanes[ix / 32].insert(ix % 32);
    // Logical short rows occupy separate padded physical words. Combining
    // two 16-column rows does not make a complete 32-lane source word.
    bool full = columns % 32 == 0 && !wordLanes.empty();
    for (auto &p : wordLanes)
      full &= p.second.size() == 32;
    for (I half = 0; half < (paired && full ? 2 : 1); ++half)
      for (I residue = 0; residue < (full ? 8 : std::min(step, columns)); ++residue) {
        if (onlyResidue >= 0 && residue != onlyResidue)
          continue;
        V words, offs;
        for (size_t i = 0; i < indices.size(); ++i) {
          I ix = indices[i];
          bool selected = full ? (ix % 8 == residue && (!paired || ix % columns / 32 % 2 == half))
                               : (ix % columns % step == residue);
          if (selected) {
            words.push_back((ix % columns / step) * rows + ix / columns);
            offs.push_back(offsets[i]);
          }
        }
        if (words.empty())
          continue;
        auto src = change(source,
                          J{{"hemisphere", paired ? ((full ? half : residue / 32) ? "west" : "east")
                                                  : text(source, "hemisphere")}});
        Domain d;
        if (!affine(words, offs, d))
          throw std::runtime_error("non-affine packed-to-scalar tensor view");
        I count = product(V(d.count.begin(), d.count.end())), tile = full ? 0 : (residue % 32) / 8,
          lane = residue % 8;
        std::array<I, 3> interval = {32, d.count[0] * 32, d.count[0] * d.count[1] * 32};
        auto ss = slices(src), ds = slices(dest);
        for (I pair = 0; pair < I(ds.size()) / 2; ++pair) {
          I transpose = cursor + 32;
          for (I plane = 0; plane < 2; ++plane)
            mem(transpose - (14 - ss[2 * pair + plane] / group), src, 2 * pair + plane, "read",
                field(src, "base_row") + words[0], 16 + plane, d.count, d.src, interval);
          if (issueSxm)
            sxm(transpose, text(src, "hemisphere"), "transpose", {16, 17}, range(16, 16), range(32),
                d.count[0], 32, -1, d.count[1] * d.count[2] * sourceGroups, d.count[0] * 32);
          I permute = transpose + 5;
          bool direct = text(src, "hemisphere") == text(dest, "hemisphere");
          if (ds.size() == 4 && !direct)
            throw std::runtime_error("FP32 unpack requires same hemisphere");
          V map;
          for (I i = 0; i < 32; ++i)
            map.push_back(tile * 8 + i % 8);
          if (issueSxm)
            sxm(permute, text(src, "hemisphere"), "permute", range(16, 16), range(16, 32), map,
                d.count[0], 32, lane < 7 ? 9 + lane : 7, d.count[1] * d.count[2] * sourceGroups,
                d.count[0] * 32, full ? 8 : 0);
          if (!direct)
            throw GraphSramAllocationFailure(
                "unpack must use a local destination or a planar relay at " + transportPhase);
          for (I p = 0; p < 2; ++p)
            mem(permute + 14 - ds[2 * pair + p] / group, dest, 2 * pair + p, "write",
                field(dest, "base_row") + offs[0], 32 + 2 * lane + p, d.count, d.dst, interval);
          cursor = onlyResidue >= 0 ? cursor + count * 32 : permute + count * 32 + 32;
        }
      }
  }
  void pack(mlir::DictionaryAttr source, mlir::DictionaryAttr dest, const V &shape,
            const V &indices, const V &offsets) {
    I rows = shape[0], cols = shape[1], words = rows * (cols / 32);
    if (cols % 32 || (slices(source).size() != 2 && slices(source).size() != 4) ||
        slices(source).size() != slices(dest).size())
      throw std::runtime_error("unsupported scalar packing geometry/type");
    Domain write;
    if (!affine(range(words), offsets, write))
      throw std::runtime_error("non-affine packed destination");
    std::array<I, 3> intervals = {32, write.count[0] * 32, write.count[0] * write.count[1] * 32};
    auto wide = function->getParentOfType<mlir::ModuleOp>()->getAttrOfType<mlir::BoolAttr>(
        "ftlpu.sxm_wide");
    const auto writer = text(source, "hemisphere"), reader = text(dest, "hemisphere");
    if (wide && wide.getValue() && (writer == "both" || !selectedScalarPack.empty())) {
      auto local = dest;
      const bool relay = writer != "both" && reader != "both" && writer != reader;
      const bool mirror = writer != "both" && reader == "both";
      if (writer != "both") {
        if (selectedScalarPack != (relay    ? "writer_then_peer"
                                   : mirror ? "writer_then_mirror"
                                            : "writer_local"))
          throw GraphSramAllocationFailure("scalar pack endpoint disagrees with Plan at " +
                                           transportPhase);
        local = change(dest, J{{"hemisphere", writer}});
        if (relay) {
          auto preferred =
              placement(text(dest, "kind"), range(slices(dest).size(), linkerScratchSlice()),
                        writer, 0, 0, words);
          local = transportBuffer(preferred, {source, dest});
        }
      }
      // A scalar-planar word repeats its value on every lane. Transposing
      // 32 such words directly yields the desired packed vector in row 0.
      // Wide SXM needs neither the legacy 8-lane masks nor VXM accumulation.
      V reads;
      for (I block = 0; block < cols / 32; ++block)
        for (I row = 0; row < rows; ++row)
          for (I lane = 0; lane < 32; ++lane)
            reads.push_back(indices[row * cols + block * 32 + lane]);
      // Padded M tiles may repeat the last valid row. Keep that view exact
      // by issuing one 32-scalar transpose per packed destination word.
      // FP32 is an opaque pair of 16-bit planes; transpose both pairs with
      // the same addresses instead of converting through VXM/BF16.
      for (I plane = 0; plane < I(slices(source).size()); plane += 2)
        for (I word = 0; word < words; ++word) {
          V selected(reads.begin() + word * 32, reads.begin() + (word + 1) * 32);
          Domain read;
          if (!affine(selected, range(32), read))
            throw std::runtime_error("non-affine scalar-to-wide transpose word");
          const std::array<I, 3> ri = {1, read.count[0], read.count[0] * read.count[1]};
          const I capture = cursor + 32;
          I end = capture + 64;
          for (I side = 0; side < 2; ++side) {
            const std::string hemi = side ? "west" : "east";
            if (text(local, "hemisphere") != "both" && text(local, "hemisphere") != hemi)
              continue;
            auto from = change(source, J{{"hemisphere", hemi}}),
                 to = change(local, J{{"hemisphere", hemi}});
            emit("sxm", J{{"cycle", capture},
                          {"hemisphere", side},
                          {"opcode", "transpose"},
                          {"source_streams", array({16 + side * 2, 17 + side * 2})},
                          {"destination_streams", array({36 + side * 2, 37 + side * 2})},
                          {"permute_map", array(range(32))},
                          {"weight_layout", "wide_matrix"},
                          {"repeat_count", 1},
                          {"repeat_interval", 32},
                          {"wave_count", 1},
                          {"wave_interval", 32}});
            for (I byte = 0; byte < 2; ++byte) {
              const I rd = *target.transport_latency(
                  fc::target::StreamEndpoint::Mem, fc::target::StreamEndpoint::SxmInput,
                  fc::target::StreamDirection::East, slices(from)[plane + byte]);
              const I wr = *target.transport_latency(
                  fc::target::StreamEndpoint::SxmResult, fc::target::StreamEndpoint::Mem,
                  fc::target::StreamDirection::West, slices(to)[plane + byte]);
              mem(capture - rd, from, plane + byte, "read", field(from, "base_row") + selected[0],
                  16 + side * 2 + byte, read.count, read.src, ri);
              mem(capture + ftlpu::sxm_fifo::output_offset + wr, to, plane + byte, "write",
                  field(to, "base_row") + (relay ? word : offsets[word]), 36 + side * 2 + byte);
              end = std::max(end, capture + ftlpu::sxm_fifo::output_offset + wr + 4);
            }
          }
          cursor = end;
        }
      if (relay)
        copy(local, dest, range(words), offsets);
      if (mirror)
        copy(local, change(dest, J{{"hemisphere", writer == "east" ? "west" : "east"}}), offsets,
             offsets);
      return;
    }
    throw GraphSramAllocationFailure("scalar pack requires a legal wide FIFO transpose plan at " +
                                     transportPhase);
  }
};

// A short-lived physical representation shared by the allocation writer
// and the Stream reader. Each owns its own instance. No Kernel graph,
// placement search or pass manager is reachable from the replay constructor.
struct PhysicalContext {
  PhysicalContext(PhysicalGraph &p, fs::path dir)
      : planner(p), s(p.context, p.target), directory(std::move(dir)) {}

  PhysicalGraph &planner;
  Scheduler s;
  std::vector<Tensor> finals;
  // Only selected results cross the invocation's external boundary. Other
  // returned roots remain live in native SRAM without a validation gather.
  std::set<I> externalOutputs;
  fs::path directory;
  std::map<I, I> captureBirth;
  std::vector<std::pair<I, mlir::DictionaryAttr>> retiredCaptureHomes;
  std::map<Key, mlir::DictionaryAttr> cache, live;
  std::set<Key> directPeerPorts;
  std::map<Key, I> last;
  std::map<Key, V> consumersByValue;
  std::set<I> pairedSumRounds;
  // Only terminal unary converters may retain their separate output bands.
  // A supplied physical Tensor selects this via the producer body itself.
  bool tryTerminalBands = false;
  std::set<I> terminalBands;
  // A peer drain owns two disjoint directions in sequence. An unrelated
  // full-word input may use another bridge pair over their combined span.
  struct PeerDrain {
    I owner, begin, end, passiveReady;
    mlir::DictionaryAttr home;
    size_t transfers;
    mlir::Operation *last;
  };
  std::optional<PeerDrain> adjacentPeer;
  bool maySharePeer = false;
  I sharedStart = -1;
  struct ExclusiveReadQueue {
    Key owner;
    I begin, end;
    mlir::DictionaryAttr p;
  };
  std::vector<ExclusiveReadQueue> exclusiveReadQueues;
  std::map<std::pair<std::string, I>, std::vector<Key>> native;
  struct TimedWorkspace {
    I node, begin, end;
  };
  std::map<std::pair<std::string, I>, std::vector<TimedWorkspace>> nativeTimed, nativeBank0;
  std::map<std::pair<std::string, I>, I> staticEnd;
  struct Static {
    mlir::DictionaryAttr p;
    I index;
    mlir::Value binding;
  };
  std::map<std::string, Static> statics;
  std::vector<Tensor> inputs;
  llvm::json::Array nodeRanges;

  using ResourceCalendar=fc::analysis::PhysicalResourceCalendar;
  using PhysicalRegion=ResourceCalendar::Region;
  ResourceCalendar resourceCalendar;
  I physicalRowQuantum=0;
  bool separatePlanarStreamDirections=false;

  void fencePhysicalRegions(I end) { resourceCalendar.reset(end); }

  I physicalStreamFlight() const {
    const auto &ports=s.target.streams();
    return 2*ports.system_register_columns+ports.mem_boundary_register_columns;
  }

  // A candidate with an existing partner or persistent state cannot be
  // recolored or moved independently, even if all its SRAM rows are free.
  static bool independentRegion(const Node &node) {
    return !node.recurrent && !node.nativeChunkwiseState && node.parallel<0 &&
        node.projectionSolvePeer<0 && node.projectionConvGroup<0 && node.pointwiseGroup<0 &&
        !node.residentProjectionInput && !node.streamedTransposeJoin;
  }

  static bool physicalTimelineFence(llvm::StringRef name) {
    // Linked iMEM markers may include the parent kernel's dotted prefix.
    return name.starts_with("imem.drain.") || name.contains(".imem.drain.") ||
           name.starts_with("c2c.window.binding:") || name=="common_barrier.drain_cost";
  }

  static bool physicalBindingFence(fc::schedule::BindingOp bind) {
    return integer(bind.getOperation(),"ready_cycle") ||
           field(bind.getPlacement(),"page_rows") || bind->hasAttr("runtime_prefetch");
  }

  static bool physicalPageFence(mlir::Operation *op) {
    return op->hasAttr("weight_page") || op->hasAttr("runtime_prefetch") ||
           op->hasAttr("weight_ready_cycle");
  }

  // Physical regions contain already relocated ICU domains. Changing a
  // region's anchor must move every FU, stream and timing annotation together.
  struct GraphRegionMark {
    I node;
    I originalCursor;
    mlir::Operation *before;
    size_t firstRange;
    size_t firstTransfer;
    size_t firstTransferRegion;
    mlir::Operation *preparationEnd = nullptr;
    mlir::Operation *nativeEnd = nullptr;
    std::string barrier;
    // Half-open capture windows, one per logical column. MEM issue and
    // delayed writeback are reserved for the entire train as a single region.
    struct Column {
      I node, first, end;
    };
    std::vector<Column> fifoColumns;
    I panelConsumer = -1;
    bool columnInputs = false;
    // A single passive tap can drain before its concurrent peer exchange.
    I tapEnd = -1;
    V peerSlices;
  };
  std::optional<GraphRegionMark> graphRegion;
  bool graphScheduleEnabled = false;
  bool inResidentAttention = false;
  std::string graphScheduleBoundary;
  I lastPrefetchConsumer = -1;
  I lastStreamFence = -1;
  std::set<I> dynamicPageSlices;
  I activeActivationPage = -1;
  mlir::Operation *residentWaveBegin = nullptr;
  I graphScheduleFloor = 0, latestPhysicalIssueEnd = 0;
  I advancedRegionCount = 0, overlappingRegionCount = 0;
  llvm::json::Array physicalPlacements;
  std::vector<I> producerReady;

  // A closed transpose region may occupy the read-only prefix of a WS
  // reduction. Preserve the ingress guard and move the whole region past
  // the stop. No frame, individual MEM train or ACC edge crosses a stop.
  std::optional<GraphRegionMark> previousPanels;
  std::optional<GraphRegionMark> openingCaptures;

  // Only use a recorded, completely fenced vector region. No synthetic
  // page boundaries and no joins across a materialization or task switch.
  std::map<I, GraphRegionMark> closedVectorFrames;
  llvm::json::Array privateStreamAllocations;
  bool tryIndependentOutputRows = false;
  DelayedRowMode rowMode = DelayedRowMode::None;
  bool reservedDelayedRows = false;
  bool placedIndependentOutputRows = false;
  llvm::json::Array projectionSolveReport;
  llvm::json::Array projectionConvReport;
  llvm::json::Array projectionVectorReport;
  llvm::json::Array headIngressReport;
  std::map<I, mlir::DictionaryAttr> recurrentStates;
  std::map<I, mlir::Value> initialStateBindings;
  std::map<Key, mlir::DictionaryAttr> partitionOutputHomes;
  std::map<Key, mlir::DictionaryAttr> retainedOutputHomes;
  std::map<Key, mlir::DictionaryAttr> pointwiseHomes;
  std::map<Key, mlir::DictionaryAttr> externalVectorHomes;
  std::map<Key, Static> overlapExternalBindings;
  std::map<I, std::pair<I, I>> weightIngressWindows;
  // A packed producer row can serve multiple tiled consumers. Retain one
  // scalar-vector table per row, rather than expanding each consumer's view.
  std::map<Key, mlir::DictionaryAttr> plannedScalarTables;
  using BroadcastKey = std::tuple<I, I, I>;
  std::map<BroadcastKey, mlir::DictionaryAttr> wideBroadcastHomes;
  std::map<Key, BroadcastKey> wideBroadcastOperands;
  std::set<BroadcastKey> emittedWideBroadcasts;
  bool weightPingPong = false;
  fc::target::GraphWeightPaging weightPolicy;
  std::set<I> weightSlotSlices;
  I transportNode = -1;
  llvm::json::Array transportBufferPlan;
  llvm::json::Array memoryResourceAllocations;
  llvm::SmallVector<mlir::Attribute> outputBindings;
  V boundHalfReaders;

  bool tightFitMemory = false;
  std::map<I, fc::analysis::MemoryAccessInterval> accessStageCache;
  // A source-side SXM cannot read a MEM ICU while the same queue writes the
  // unpacked words. Keep queue identity independent of source row and order.
  using UnpackQueues = std::pair<I, V>;
  // The peer hop's endpoints are both on the other hemisphere. Their MEM
  // queues therefore add no constraints on the relay's side. Bind its row
  // capacity ranges before scheduling, for each tile and byte-plane width.
  mlir::DenseI64ArrayAttr peerRelayPlanes;
  mlir::ArrayAttr peerRelayBindings;

  // The native dense attention layouts scatter complete
  // 32-element BF16 words; none of these address changes requires arithmetic
  // or a transpose. Keep the ordinary move() path responsible for source
  // ownership, passive-SR routing and its lane-preserving-word validation.
  struct DensePhysicalElement {
    mlir::DictionaryAttr home;
    V shape;
    I index;
  };

  // A causal window often consists of rows from several resident stripes.
  // Resolve each capture beat independently so there is no intermediate
  // gather buffer. A non-planar upstream producer keeps the ordinary staging
  // path and still uses the same physical FIFO.
  struct FifoCaptureWord {
    mlir::DictionaryAttr home;
    I offset, side; // -1 denotes a mirrored source.
  };

  // Two dependent transposes form a single fenced scheduling region.
  // Only shift the second capture. Both write trains and both source
  // walks remain ordinary, complete ICU commands.
  struct PanelCapture {
    I node = -1, launch = 0, end = 0;
    bool early = false;
    I alignedFloor = -1;
    std::map<I, I> lastWrite;
    mlir::Operation *last = nullptr;
  } panels;

  // Shared by the input, the hardware address map and the history export.
  // Each spatial band holds all incoming frames at fixed addresses. A one-line
  // halo allows a Gather to select any of its 20 row indices on one MEM bank.
  struct VideoSlab {
    mlir::DictionaryAttr home;
    I firstY, rows, rowWords;
  };
  std::map<Key, VideoSlab> videoSlabs;
  std::map<I, mlir::DictionaryAttr> videoMaps;
  std::optional<I> fifoCapture;
  std::optional<std::array<I, 2>> fifoSideNext;
  std::map<I, std::vector<Key>> independentPortPeers;
  std::map<Key, std::vector<Key>> prefetchPeers;
  bool spreadQueries = false;
  std::map<Key, std::set<Key>> scaleTapSources;
  std::set<Key> scaleTemporaries, scaleStripePeers, scaleOverlapHomes, matrixAlternates;
  std::map<Key, std::set<Key>> widePortPeers;

  // A partitioned update consumes the original FP32 words on their owning
  // hemisphere. A mirrored operand can use either copy on each beat.
  struct PackedUpdateWord {
    mlir::DictionaryAttr home;
    I offset;
    I owner; // -1 for a word resident in both hemispheres
  };
  std::map<I, std::vector<mlir::DictionaryAttr>> scaleCoefficients, scaleStripes;

  using ReadPlan = fc::analysis::PlanarReadPlan;

  // Logical BF16 word handoffs. Construct this table once after the graph is
  // ordered, before choosing weight slots, allocating SRAM or binding inputs.
  struct PlanarHandoff {
    Key source;
    ReadPlan view;
  };
  std::map<Key, PlanarHandoff> planarHandoffs; // (consumer, operand)
  std::set<Key> sharedPlanarResults;
  // Keep consumer ports, including external arguments and materialized views.
  // Their execution queues can differ from the homes of their producers.
  std::map<Key, std::set<Key>> competingReadPorts;
  std::map<Key, std::string> peerFallbacks;
  std::map<Key, std::string> peerAlternatives;
  bool consumingSavedPlan = false;
  // Relative source ranges are part of the Plan even when an operator still
  // has a specialized physical port allocator. A view never names MEM rows.
  using ElementRuns = std::map<Key, V>;
  std::map<Key, std::set<I>> projectionWordReaders;
  std::set<Key> repeatedProjectionRows;
  std::set<Key> stripedProjectionPorts;
  std::map<Key, mlir::DictionaryAttr> projectionWordOwners;
  std::map<Key, std::pair<std::string, std::string>> constrainedHomes;
  std::set<Key> localNormResults;
  // Logical owners of packed update results, indexed by tensor row (East=0).
  // A local VXM read drains on the opposite fabric. Follow actual element
  // references across PV column tiles and through every preceding update.
  std::map<I, V> packedResultSides;
  std::set<I> boundPackedUpdates;
  using JoinHomes = std::map<Key, std::pair<std::string, std::string>>;
  JoinHomes joinedRegions;
  std::map<Key, mlir::DictionaryAttr> ingressGeometry;
  std::set<Key> oppositeRotaryDrains;
  std::set<Key> oppositeNormWordDrains;

  // These graph-native units read mapped producer words themselves. Their port
  // roles determine the addressing rule independently of any concrete MEM home.
  std::map<Key, std::vector<Key>> tileReaders;
  // A one-sided pair of columns must never be restaged from a missing peer.
  std::map<Key, Key> localColumnInputs;
  std::set<Key> publicTileSources;
  // A public row scale can partition the channel tiles among independent
  // depth-two chains. The second pass rotates the partition onto row stripes.
  struct PackedChains {
    I count;
    Key scalar;
    std::map<Key, I> columns;
  };
  std::map<I, PackedChains> packedChains;
  std::map<Key, I> packedChainUsers;

  std::map<I, fc::plan::PairedWindow> pairedWindows;
  std::map<I, I> windowOwner;
  std::map<I, I> windowAuxiliary;
  std::map<Key, I> scoreStripe;
  std::map<I, std::vector<mlir::DictionaryAttr>> windowHomes;
  std::map<Key, std::string> graphNativeReadPorts;
  std::map<Key, mlir::DictionaryAttr> matrixJoinReadViews;
  std::map<Key, std::set<I>> flashQueryReaders;
  std::map<Key, I> flashKvPreparation;
  std::map<Key, ElementRuns> mxmRhsReads;
  std::set<Key> mxmWholeLhsReads, mxmPartialReads;

  struct SerialMatrixRead {
    std::string contract;
    mlir::DictionaryAttr relativeWords;
    mlir::DictionaryAttr readQueues;
  };
  std::map<Key, SerialMatrixRead> serialMatrixReads;
  std::map<I, int> savedFifoReadSides;
  std::map<std::pair<Key, Key>, std::string> selectedPackRoutes;
  struct RecurrenceRead {
    Key source;
    bool tokenRow;
  };
  std::map<Key, RecurrenceRead> stateFeedbackReads;
  std::map<Key, std::pair<Key, I>> contiguousRowReads;
  std::map<Key, Key> independentMatrixPorts;
  std::map<Key, std::set<Key>> independentMatrixPeers;
  // Physical owners whose saved views are read through independent MEM ports.
  std::map<Key, std::set<Key>> directReadQueuePeers;
  std::set<Key> explicitGathers;
  std::set<std::pair<Key, Key>> scalarColumnGathers;
  std::map<Key, bool> convWindowReads;
  std::set<Key> pairedProjectionReads;

  // Preserve native attention/partial-RoPE words for the
  // local MXM. Replicate only missing remote words, once per full-K page family.
  // The two MXMs can then issue consecutive rows without competing for one MEM
  // ICU. The native projection emitter retains its existing K32/N schedule.
  struct ProjectionReplica {
    mlir::DictionaryAttr source, destination;
    I sourceRow, destinationRow, count;
    I blocks = 1, sourceStep = 0, destinationStep = 0;
  };
  std::map<I, std::vector<ProjectionReplica>> projectionReplicas;
  std::map<I, mlir::DictionaryAttr> projectionNativeInputs;

  // Native adjacent-pair RoPE. A tile is transposed once in each direction;
  // the two products never leave the FP32 VXM accumulator. All storage is
  // ordinary planar, and every MEM domain runs to completion on its ICU.
  struct RotaryWord {
    mlir::DictionaryAttr p;
    I address, side;
  };
  std::map<I, std::vector<RotaryWord>> rotaryWords;

  // Native accumulator words are striped by output feature across hemispheres.
  // Read their four byte planes at the VXM fixed FP32 ports. Each input bias
  // word is reused for every token; only the sum is rounded to BF16.
  struct ProjectionWordRun {
    I row, count, side, address;
    mlir::DictionaryAttr home;
  };
  std::map<I, std::vector<std::vector<ProjectionWordRun>>> projectionBiasSources;

  // One issue of a mirrored VXM head adds two independent N words. Each
  // operand is a native FP32 MXM (or VXM) hemisphere pair, in physical order.
  // The caller accounts for the cross-hemisphere drain in the next W8 page.
  using PairedSumInputs = std::array<mlir::DictionaryAttr, 2>;
  std::map<I, std::vector<PairedSumInputs>> pairedSumInputs;

  // A pair names two adjacent logical N words on the two local MEM heads.
  // Keep producer coordinates in the Plan until planMemory has allocated it.
  using PageSumRegion = fc::plan::PageSumRegion;
  using PageSumPort = std::tuple<I, I, I>; // consumer, operand, column pair
  std::map<PageSumPort, PageSumRegion> pageSumReads;
  // A later reduction can have a complete ordinary FP32 accumulator on the
  // left and two native MXM words on the right. Only the latter needs a view.
  std::map<I, PageSumRegion> localSumRhs;
  std::set<Key> stripedPageSumSources;
  std::set<I> independentProjectionScales;

  // Keep the first quarter in the native result. Each additional home holds
  // the same quarter of both consecutive column pairs, at offsets 0 and M/4.
  // Only two complete private views of the same input port can consume
  // this split result. The first add may take two such projections. Later
  // adds have an already resident left operand and take one projection.
  bool tryProjectionBands = false, usedProjectionBands = false;
  bool tryFirstAddBands = false, usedFirstAddBands = false;
  std::map<I, std::vector<mlir::DictionaryAttr>> projectedLeft, projectedRight;

  struct PlanarNormTileStorage {
    bool prepareGain = true;
    bool scaleTokenRows = false;
    std::vector<mlir::DictionaryAttr> inputs, transposed;
    V firstRows;
    mlir::DictionaryAttr phase, gain, broadcastGain, padding, partials, mean, estimate, factor,
        weighted, diagonal, cross, scaled, tokenFactors;
  };
  std::map<I, PlanarNormTileStorage> normTileStorage;
  // Immutable gamma expanded by the FIFO, local to the hemisphere that
  // consumed it. Its allocation remains live through the last gamma user.
  std::map<std::tuple<I, I, I>, mlir::DictionaryAttr> expandedNormGains;
  struct WideWordRun {
    mlir::DictionaryAttr home;
    I beat, address, count, stride;
  };
  using WideWordReads = std::vector<WideWordRun>;
  std::map<I, std::vector<WideWordReads>> wideProductReads;
  struct WideProductLane {
    I first, slot;
    bool direct;
  };
  std::map<I, WideProductLane> wideProductLanes;
  I wideWaveStart = 0;
  using WidePort = std::pair<I, I>; // physical hemisphere and MEM slice
  using WideAccess = std::tuple<WidePort, I, I>;
  std::vector<WideAccess> wideWaveAccess;

  struct OutputHome {
    mlir::DictionaryAttr placement;
    V shape;
    bool gather = false;
  };
  std::vector<OutputHome> outputHomes;

  // A single terminal view can use the two physical owners directly. Mark
  // only producers covered by a complete, validated output-piece walk.
  std::set<I> localPageExports;
#include "PhysicalStreamFields.inc"
};
} // namespace
