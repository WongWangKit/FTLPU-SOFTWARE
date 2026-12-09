#include "ftlpu/compiler/Dialect/Plan/Analysis/normalization_handoff.hpp"
#include "ftlpu/compiler/Dialect/Plan/IR/plan_dialect.hpp"
#include "ftlpu/compiler/Transforms/logical_kernel_graph.hpp"
#include "mlir/IR/Builders.h"
#include <algorithm>

namespace ftlpu::compiler::plan {
namespace fc = ftlpu::compiler;
using I = int64_t;
static I integer(mlir::Operation *op, llvm::StringRef name) {
  auto a=op->getAttrOfType<mlir::IntegerAttr>(name);
  if (!a) throw std::runtime_error("missing plan endpoint index " + name.str());
  return a.getInt();
}
static I field(mlir::DictionaryAttr view, llvm::StringRef key) {
  auto a=view.getAs<mlir::IntegerAttr>(key);
  if (!a) throw std::runtime_error("missing plan view field " + key.str());
  return a.getInt();
}
void emitNormalizationPlan(mlir::ModuleOp module,const KernelPlanIds &ids,
    fc::kernel::DepthwiseConv1DOp conv,const NormalizationHandoff &selected) {
  namespace pl=fc::plan;
  auto projection=conv.getInput().getDefiningOp<fc::kernel::MatmulOp>();
  mlir::OpBuilder b(module.getContext());b.setInsertionPointToEnd(module.getBody());
  const auto addBuffer=[&](mlir::Operation *producer) {
    mlir::OperationState st(producer->getLoc(),pl::PlanBufferOp::getOperationName());
    st.addTypes(producer->getResult(0).getType());
    st.addAttribute("scope",b.getStringAttr("kernel_ssa"));
    st.addAttribute("producer",b.getStringAttr(ids.id(producer)));
    st.addAttribute("producer_index",b.getI64IntegerAttr(ids.indices.at(producer)));
    st.addAttribute("output",b.getI64IntegerAttr(0));
    st.addAttribute("layout",b.getStringAttr("planar_words"));
    st.addAttribute("hemisphere",b.getStringAttr(selected.pairedReductions.empty()?"native_channel_words":"complete_reduction_rows"));
    return b.create(st)->getResult(0);
  };
  const auto encode=[&](const std::map<I,I> &groups) {
    llvm::SmallVector<mlir::Attribute> ranges;
    for(const auto &[start,d]:groups)
      ranges.push_back(b.getDictionaryAttr({b.getNamedAttr("begin",b.getI64IntegerAttr(start)),
          b.getNamedAttr("count",b.getI64IntegerAttr(2*d)),b.getNamedAttr("head_width",b.getI64IntegerAttr(d))}));
    return b.getDictionaryAttr({b.getNamedAttr("kind",b.getStringAttr("paired_channel_regions")),
                                 b.getNamedAttr("ranges",b.getArrayAttr(ranges))});
  };
  auto edge=[&](mlir::Value buf,mlir::Operation *user,I port,llvm::StringRef kind,llvm::StringRef contract,
                llvm::StringRef reason,mlir::DictionaryAttr view) {
    mlir::OperationState st(user->getLoc(),pl::PlanHandoffOp::getOperationName());
    st.addOperands(buf);st.addAttribute("consumer",b.getStringAttr(ids.id(user)));
    st.addAttribute("consumer_index",b.getI64IntegerAttr(ids.indices.at(user)));
    st.addAttribute("input",b.getI64IntegerAttr(port));st.addAttribute("kind",b.getStringAttr(kind));
    st.addAttribute("reason",b.getStringAttr(reason));st.addAttribute("view",view);
    st.addAttribute("ports",b.getDictionaryAttr({b.getNamedAttr("scope",b.getStringAttr("kernel_ssa")),
        b.getNamedAttr("contract",b.getStringAttr(contract))}));
    b.create(st);
  };
  const auto p=addBuffer(projection),c=addBuffer(conv);
  if(!selected.pairedReductions.empty())
    edge(p,conv,0,"direct_read","projection_conv_channel_order","weight columns and convolution taps share channel order",
         encode(selected.pairedReductions));
  else edge(p,conv,0,"logical_view","native_channel_order","retain native projection and convolution order",
            b.getDictionaryAttr({}));
  const auto other=[&](mlir::Value buf,mlir::Operation *user,mlir::OpOperand &use,
                       fc::kernel::IndexedViewOp indexed) {
    mlir::NamedAttrList view;
    if(indexed) {
      view.set("logical_view_index",b.getI64IntegerAttr(ids.indices.at(indexed.getOperation())));
      view.set("elements",b.getI64IntegerAttr(indexed.getResult().getType().getNumElements()));
      if(!indexed.getIndices().empty())view.set("first_element",b.getI64IntegerAttr(indexed.getIndices()[0]));
    }
    const bool out=llvm::isa<mlir::func::ReturnOp>(user);
    edge(buf,user,use.getOperandNumber(),out?"public_output":"logical_view",
         out?"inverse_logical_channel_view":"native_channel_order",
         out?"preserve public logical order through the inverse view":"reader retains its native channel words",
         view.getDictionary(b.getContext()));
  };
  for(auto producer:{projection.getOperation(),conv.getOperation()}) {
    const auto buf=producer==projection.getOperation()?p:c;
    for(auto &use:producer->getResult(0).getUses()) {
      auto *user=use.getOwner();if(user==conv.getOperation())continue;
      auto indexed=llvm::dyn_cast<fc::kernel::IndexedViewOp>(user);
      if(!indexed) {other(buf,user,use,{});continue;}
      for(auto &v:indexed.getResult().getUses()) {
        if(auto mirrored=selected.mirroredReaders.find(v.getOwner());mirrored!=selected.mirroredReaders.end()) {
          auto view=b.getDictionaryAttr({b.getNamedAttr("logical_view_index",
              b.getI64IntegerAttr(ids.indices.at(indexed.getOperation()))),
              b.getNamedAttr("elements",b.getI64IntegerAttr(indexed.getResult().getType().getNumElements())),
              b.getNamedAttr("first_element",b.getI64IntegerAttr(indexed.getIndices().front())),
              b.getNamedAttr("mirrored_destination_words",b.getI64IntegerAttr(
                  2*indexed.getResult().getType().getNumElements()/32))});
          edge(buf,v.getOwner(),v.getOperandNumber(),"copy","mirrored_reduction_staging",mirrored->second,view);
          continue;
        }
        auto it=selected.readerGroups.find(v.getOwner());
        if(it==selected.readerGroups.end()) {other(buf,v.getOwner(),v,indexed);continue;}
        std::map<I,I> groups;
        for(I start:it->second)groups.emplace(start,selected.pairedReductions.at(start));
        edge(buf,v.getOwner(),v.getOperandNumber(),"direct_read","local_reduction_rows",
             "complete rows feed local SXM; replay has an independent MEM port",encode(groups));
      }
    }
  }
}

void verifyNormalizationCoverage(mlir::ModuleOp plan,const KernelPlanIds &ids) {
  // Tile-level records refer to a different graph. Check only buffers
  // that declare the Kernel SSA scope or participate in a scoped edge.
  using Port = std::pair<I,I>;
  std::map<Port,std::set<Port>> observed;
  auto sourcePort=[&](ftlpu::compiler::plan::PlanBufferOp buffer) -> Port {
    I index=integer(buffer,"producer_index"),output=buffer.getOutputAttr().getInt();
    auto *op=ids.resolve(index,buffer.getProducer());
    if(output<0 || output>=I(op->getNumResults()) ||
       op->getResult(output).getType()!=buffer.getBuffer().getType())
      throw std::runtime_error("Kernel buffer does not refer to a matching source result");
    return {index,output};
  };
  for(auto buffer:plan.getOps<ftlpu::compiler::plan::PlanBufferOp>()) {
    auto scope=buffer->getAttrOfType<mlir::StringAttr>("scope");
    if(scope && scope.getValue()=="kernel_ssa")
      observed.try_emplace(sourcePort(buffer));
  }
  for(auto edge:plan.getOps<ftlpu::compiler::plan::PlanHandoffOp>()) {
    auto scope=edge.getPorts().getAs<mlir::StringAttr>("scope");
    if(!scope || scope.getValue()!="kernel_ssa")continue;
    auto source=sourcePort(edge.getBuffer().getDefiningOp<ftlpu::compiler::plan::PlanBufferOp>());
    Port port{integer(edge,"consumer_index"),edge.getInputAttr().getInt()};
    if(!observed[source].insert(port).second)
      throw std::runtime_error("duplicate Kernel consumer operand");
  }
  for(const auto &[source,actual]:observed) {
    std::set<Port> expected;
    auto result=ids.ops[source.first]->getResult(source.second);
    for(auto &use:result.getUses()) {
      if(auto view=llvm::dyn_cast<ftlpu::compiler::kernel::IndexedViewOp>(use.getOwner())) {
        for(auto &consumer:view.getResult().getUses())
          expected.emplace(ids.indices.at(consumer.getOwner()),consumer.getOperandNumber());
      } else expected.emplace(ids.indices.at(use.getOwner()),use.getOperandNumber());
    }
    if(expected!=actual)
      throw std::runtime_error("Kernel handoffs must cover every consumer and public output of "+ids.id(ids.ops[source.first]));
  }
}

void readNormalizationPlan(mlir::ModuleOp module,const KernelPlanIds &ids,
    std::map<mlir::Operation*,NormalizationHandoff> &plans,
    std::map<mlir::Operation*,mlir::Operation*> &producers,std::set<mlir::Operation*> &norms) {
  namespace pl=fc::plan;
  llvm::SmallVector<pl::PlanHandoffOp> readers;
  for(auto edge:module.getOps<pl::PlanHandoffOp>()) {
    auto scope=edge.getPorts().getAs<mlir::StringAttr>("scope");
    if(scope && scope.getValue()=="kernel_ssa")readers.push_back(edge);
  }
  // Handoffs depend on buffer SSA values, not on the textual order of peers.
  std::stable_partition(readers.begin(),readers.end(),[](pl::PlanHandoffOp edge) {
    auto contract=edge.getPorts().getAs<mlir::StringAttr>("contract");
    return contract && contract.getValue()=="projection_conv_channel_order";
  });
  for(auto e:readers) {
    auto contract=e.getPorts().getAs<mlir::StringAttr>("contract");
    if(!contract)throw std::runtime_error("Kernel SSA handoff misses its port contract");
    auto buffer=e.getBuffer().getDefiningOp<pl::PlanBufferOp>();
    auto *producer=ids.resolve(integer(buffer,"producer_index"),buffer.getProducer());
    auto *consumer=ids.resolve(integer(e,"consumer_index"),e.getConsumer());
    const I input=e.getInputAttr().getInt();
    if(producer->getNumResults()!=1 || buffer.getOutputAttr().getInt()!=0 ||
       input<0 || input>=I(consumer->getNumOperands()) ||
       buffer.getBuffer().getType()!=producer->getResult(0).getType())
      throw std::runtime_error("symbolic channel handoff type/port mismatch");
    if(contract.getValue()=="inverse_logical_channel_view" || contract.getValue()=="native_channel_order" ||
       contract.getValue()=="mirrored_reduction_staging") {
      mlir::Value source=producer->getResult(0);
      if(auto v=e.getView().getAs<mlir::IntegerAttr>("logical_view_index")) {
        I index=v.getInt();
        auto view=index>=0 && index<I(ids.ops.size())?
            llvm::dyn_cast<fc::kernel::IndexedViewOp>(ids.ops[index]):fc::kernel::IndexedViewOp{};
        if(!view || view.getInputs().size()!=1 || view.getInputs().front()!=source ||
           field(e.getView(),"elements")!=view.getResult().getType().getNumElements() ||
           (!view.getIndices().empty() && field(e.getView(),"first_element")!=view.getIndices()[0]))
          throw std::runtime_error("symbolic export/reader region disagrees with its Kernel indexed view");
        source=view.getResult();
      }
      const bool out=llvm::isa<mlir::func::ReturnOp>(consumer);
      const bool copy=contract.getValue()=="mirrored_reduction_staging";
      if(copy && (!llvm::isa<fc::kernel::L2NormOp>(consumer) || input!=0 ||
          field(e.getView(),"mirrored_destination_words")!=2*llvm::cast<mlir::RankedTensorType>(
              source.getType()).getNumElements()/32))
        throw std::runtime_error("invalid mirrored normalization input word count or port");
      if(consumer->getOperand(input)!=source || e.getKind()!=(out?"public_output":copy?"copy":"logical_view"))
        throw std::runtime_error("symbolic export or retained reader has the wrong source");
      continue;
    }
    auto kind=e.getView().getAs<mlir::StringAttr>("kind");
    auto ranges=e.getView().getAs<mlir::ArrayAttr>("ranges");
    if(input!=0 || e.getKind()!="direct_read" || !kind ||
       kind.getValue()!="paired_channel_regions" || !ranges || ranges.empty())
      throw std::runtime_error("direct normalization port requires paired channel regions");
    if(contract.getValue()=="projection_conv_channel_order") {
      auto conv=llvm::dyn_cast<fc::kernel::DepthwiseConv1DOp>(consumer);
      if(!conv || !llvm::isa<fc::kernel::MatmulOp>(producer) || conv.getInput()!=producer->getResult(0) ||
         plans.count(consumer))throw std::runtime_error("invalid projection to Conv plan edge");
      auto &plan=plans[consumer];
      for(auto attr:ranges) {
        auto r=llvm::cast<mlir::DictionaryAttr>(attr);
        plan.pairedReductions.emplace(field(r,"begin"),field(r,"head_width"));
      }
      plan.bindChannelOrder(conv.getResult().getType().getDimSize(1));
      producers[consumer]=consumer;producers[producer]=consumer;
    } else if(contract.getValue()=="local_reduction_rows") {
      auto norm=llvm::dyn_cast<fc::kernel::L2NormOp>(consumer);
      auto indexed=norm?norm.getInput().getDefiningOp<fc::kernel::IndexedViewOp>():fc::kernel::IndexedViewOp{};
      if(!indexed || indexed.getInputs().size()!=1 || indexed.getInputs().front()!=producer->getResult(0) ||
         !plans.count(producer))throw std::runtime_error("invalid Conv to local normalization plan edge");
      auto &p=plans.at(producer);const I w=I(p.physicalToLogical.size()),d=norm.getInput().getType().getDimSize(1);
      std::set<I> starts;
      for(auto attr:ranges) {
        auto r=llvm::cast<mlir::DictionaryAttr>(attr);I start=field(r,"begin");
        if(p.pairedReductions.find(start)==p.pairedReductions.end() || p.pairedReductions.at(start)!=d ||
           field(r,"head_width")!=d)throw std::runtime_error("reduction view exceeds the negotiated channel region");
        starts.insert(start);
      }
      const auto indices=indexed.getIndices();
      for(I row=0;row<I(indices.size());row+=d) {
        const I start=indices[row];
        if(start<0 || start%d || start%w+d>w || row+d>I(indices.size()) ||
           !starts.count((start%w)/(2*d)*(2*d)))
          throw std::runtime_error("source row outside declared normalization handoff");
        for(I lane=1;lane<d;++lane)if(indices[row+lane]!=start+lane)
          throw std::runtime_error("declared reduction row differs from Kernel channel ordering");
      }
      if(!norms.insert(consumer).second)throw std::runtime_error("duplicate normalization reader contract");
      p.consumers.insert(consumer);
    } else throw std::runtime_error("unrecognized Kernel normalization contract");
  }
  verifyNormalizationCoverage(module,ids);
}

} // namespace ftlpu::compiler::plan

mlir::LogicalResult ftlpu::compiler::verify_kernel_normalization_plan(
    mlir::ModuleOp plan, mlir::ModuleOp kernel) {
  if(mlir::failed(ftlpu::compiler::plan::verifySymbolicPlan(plan)))return mlir::failure();
  auto functions=kernel.getOps<mlir::func::FuncOp>();
  if(!llvm::hasSingleElement(functions))return kernel.emitError("expected one source Kernel function");
  auto function=*functions.begin();
  if(!llvm::hasSingleElement(function.getBody()))
    return kernel.emitError("expected a single-block source Kernel function");
  plan::KernelPlanIds ids(function);
  std::map<mlir::Operation*,plan::NormalizationHandoff> decisions;
  std::map<mlir::Operation*,mlir::Operation*> producers;
  std::set<mlir::Operation*> norms;
  try {
    readNormalizationPlan(plan,ids,decisions,producers,norms);
  }
  catch(const std::exception &e){return plan.emitError(e.what());}
  return mlir::success();
}
