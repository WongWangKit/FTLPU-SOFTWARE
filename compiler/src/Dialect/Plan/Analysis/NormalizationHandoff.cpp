#include "ftlpu/compiler/Dialect/Plan/Analysis/normalization_handoff.hpp"
#include <algorithm>
#include <numeric>

namespace ftlpu::compiler::plan {
using I = int64_t;
using J = llvm::json::Object;
I depthwiseChannelTile(I channels,I tokens,I taps,I wordsPerBank) {
  I tile=std::min<I>(1024,channels);
  const auto arenaRows=[](I bytes) {return ((bytes+319)/320-1)*16+1;};
  while(tile>32 && arenaRows(tokens*tile*2)+arenaRows((tokens+taps-1)*tile*2)>wordsPerBank)
    tile/=2;
  return tile;
}
void NormalizationHandoff::bindChannelOrder(I width) {
    physicalToLogical.resize(width);
    std::iota(physicalToLogical.begin(),physicalToLogical.end(),0);
    logicalToPhysical=physicalToLogical;
    I end=0;
    for(const auto &[start,d]:pairedReductions) {
      if(d<=32 || d%32!=0 || d>width/2 || start<end || start%(2*d)!=0 || start>width-2*d)
        throw std::runtime_error("invalid symbolic paired reduction channel interval");
      for(I pos=0;pos<2*d;++pos) {
        const I word=pos/32;
        const I logical=start+(word%2)*d+(word/2)*32+pos%32;
        physicalToLogical[start+pos]=logical;
        logicalToPhysical[logical]=start+pos;
      }
      end=start+2*d;
    }
  }

// Each non-reduction reader can veto changing ownership of the channels it
// observes. Public exports use the inverse logical view (no fixed on-chip ABI).
std::optional<NormalizationHandoff> chooseNormalizationHandoff(
    kernel::DepthwiseConv1DOp conv, I wordsPerBank, llvm::StringRef retainNative,
    llvm::json::Array &report) {
  const I width=conv.getResult().getType().getDimSize(1);
  const I tokens=conv.getResult().getType().getDimSize(0);
  if (tokens<32 || tokens%32 || width<=0 || width%64) return {};
  auto proj=conv.getInput().getDefiningOp<kernel::MatmulOp>();
  if (!proj || !proj.getRhs().getType().getElementType().isInteger(8) ||
      !llvm::isa<mlir::BlockArgument>(proj.getRhs()) ||
      proj->hasAttr("rhs_block_scales") || !conv.getResult().getType().getElementType().isBF16())
    return {};
  for (auto *user:proj.getResult().getUsers()) {
    if(user==conv.getOperation() || llvm::isa<mlir::func::ReturnOp>(user))continue;
    auto view=llvm::dyn_cast<kernel::IndexedViewOp>(user);
    if(!view || !llvm::all_of(view.getResult().getUsers(),[](auto *u) {
         return llvm::isa<mlir::func::ReturnOp>(u);
       }))return {};
  }
  const auto taps=llvm::cast<mlir::RankedTensorType>(conv->getOperand(1).getType()).getDimSize(1);
  const I channelTile=depthwiseChannelTile(width,tokens,taps,wordsPerBank);
  // Only the paired native Conv path preserves MXM's even/odd physical words.
  if(width%(2*channelTile) || channelTile%32)return {};
  std::vector<bool> keep(width,false);
  llvm::json::Array edges;
  auto label=[](mlir::Operation *op) {
    auto name=op->getAttrOfType<mlir::StringAttr>("ftlpu.logical_name");
    return name?name.getValue().str():op->getName().getStringRef().str();
  };
  std::map<I,I> demands;
  std::map<mlir::Operation*,std::set<I>> reads;
  for(auto *user:conv.getResult().getUsers()) {
    if(llvm::isa<mlir::func::ReturnOp>(user)) {
      edges.push_back(J{{"consumer","return"},{"requirement","inverse_logical_channel_view"}});
      continue;
    }
    auto slice=llvm::dyn_cast<kernel::IndexedViewOp>(user);
    if(!slice || slice.getInputs().size()!=1)return {};
    const auto indices=slice.getIndices();
    for(auto *consumer:slice.getResult().getUsers()) {
      if(llvm::isa<mlir::func::ReturnOp>(consumer)) {
        edges.push_back(J{{"consumer","return"},{"requirement","inverse_logical_channel_view"},
                          {"elements",I(indices.size())}});
        continue;
      }
      auto norm=llvm::dyn_cast<kernel::L2NormOp>(consumer);
      const I d=norm ? norm.getInput().getType().getDimSize(1) : 0;
      bool valid=d>32 && d<=width/2 && d%32==0 && norm.getInput().getType().getDimSize(0)%32==0;
      std::set<I> pairs;
      unsigned sideMask=0;
      for(I i=0;valid && i<I(indices.size());i+=d) {
        const I start=indices[i];
        valid=start>=0 && start+d<=tokens*width && start%width%d==0 &&
              start%width+d<=width && i+d<=I(indices.size());
        for(I c=1;valid && c<d;++c)valid=indices[i+c]==start+c;
        const I pair=(start%width)/(2*d)*(2*d);
        if(pair+2*d>width)valid=false;
        sideMask|=1u<<((start%width/d)%2);
        if((i/d+1)%32==0) {
          valid &= sideMask==3;
          sideMask=0;
        }
        pairs.insert(pair);
      }
      if(!valid) {
        for(I i:indices)if(i>=0 && i<tokens*width)keep[i%width]=true;
        edges.push_back(J{{"consumer",label(consumer)},{"requirement","retain_native_word_order"},
            {"reason",norm?"unsupported_reduction_view_or_single_fabric_tile":"no_alternate_reader_contract"},
            {"elements",I(indices.size())}});
        continue;
      }
      for(I pair:pairs) {
        auto [it,inserted]=demands.emplace(pair,d);
        if(!inserted && it->second!=d)return {};
      }
      reads[consumer]=std::move(pairs);
    }
  }
  if(reads.empty())return {};
  NormalizationHandoff plan;
  I end=0;
  for(const auto &[start,d]:demands) {
    if(start<end)return {};
    end=start+2*d;
  }
  std::set<I> selected;
  for(const auto &[consumer,pairs]:reads) {
    const bool conflict=llvm::any_of(pairs,[&](I start) {
      return std::find(keep.begin()+start,keep.begin()+start+2*demands.at(start),true)!=
             keep.begin()+start+2*demands.at(start);
    });
    auto norm=llvm::cast<kernel::L2NormOp>(consumer);
    const I words=norm.getInput().getType().getNumElements()/32;
    // Both native streaming norm fabrics read the complete mirrored ingress.
    // These are destination vector slots, not a cycle estimate or a count of
    // MEM read instructions (one SR read can supply several writes).
    const I stagedWords=2*words;
    const bool useLocal=!conflict && retainNative.empty() && 0<stagedWords;
    llvm::json::Array candidates;
    candidates.push_back(J{{"handoff","native_order_direct_read"},{"legal",false},
        {"reason","aligned_reduction_spans_alternating_32_channel_fabrics"}});
    candidates.push_back(J{{"handoff","partitioned_direct_read"},{"legal",!conflict},
        {"temporary_destination_words",0},
        {"reason",conflict?"another_reader_requires_the_same_channels_in_native_order":
                           "each_reduction_row_is_local_and_both_fabrics_have_rows"}});
    candidates.push_back(J{{"handoff","producer_sr_to_sxm"},{"legal",false},
        {"reason","conv_emitter_exports_mem_words_and_norm_requires_sxm_capture_order"}});
    candidates.push_back(J{{"handoff","mirrored_consumer_staging"},{"legal",true},
        {"temporary_destination_words",stagedWords},{"reason","native_bilateral_norm_input"}});
    edges.push_back(J{{"consumer",label(consumer)},{"input",0},{"logical_words",words},
        {"selected",useLocal?"partitioned_direct_read":"mirrored_consumer_staging"},
        {"candidates",std::move(candidates)}});
    if(useLocal) {
      selected.insert(pairs.begin(),pairs.end());
      plan.consumers.insert(consumer);
    } else plan.mirroredReaders.emplace(consumer,retainNative.empty()?
        "another reader requires native channel order on this region":retainNative.str());
  }
  I changed=0;
  for(I start:selected) {
    const I d=demands.at(start);
    plan.pairedReductions.emplace(start,d);
    changed+=2*d;
  }
  report.push_back(J{{"decision",selected.empty()?"retain_native_channel_order":"partition_complete_reduction_rows"},
      {"phase","before_mem_placement"},{"policy","minimum_temporary_operand_words"},
      {"producer",conv->getName().getStringRef().str()},{"reduction_consumers",I(plan.consumers.size())},
      {"grouped_channels",changed},{"native_order_channels",width-changed},
      {"edges",std::move(edges)}});
  for(auto *consumer:plan.consumers)plan.readerGroups.emplace(consumer,reads.at(consumer));
  return plan;
}

} // namespace ftlpu::compiler::plan
