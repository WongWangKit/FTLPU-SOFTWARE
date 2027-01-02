// Each local NMX2 unit keeps its own weight stream for the entire
// invocation. Reserve it even on targets that describe weight bandwidth
// as a shared stream count, including the odd final column group.
bool nativeW8SiblingPorts() const {
  const auto &h=target.throughput();
  return h.mxms_per_hemisphere==2 && h.mxm_weight_buffers==2 &&
      target.streams().streams_per_direction==32 && target.memory().hemispheres==2 &&
      target.attention_output_weight_slices().size()==8 &&
      (h.mxm_prefill_weight_streams>=2 ||
       (h.mxm_prefill_weight_streams==1 && h.mxm_int8_load_streams_per_cycle==1)) &&
      fc::target::NativeProjectionTiming::fits(target) && target.supports_mxm_weight_activation_overlap();
}

// Shared logical projection planning. Quantization is an input policy; weight
// residency splits N only. Every native projection retains the complete K
// reduction in the existing MXM accumulator, including block-scaled FP8.
Tensor lowerBlockQuantizedActivation(const std::string &name,const Tensor &input,
                                    bool materializeResult=false) {
  const I tile=target.throughput().mxm_rows;
  auto x=input.external()?join(input,name+".input"):input;
  std::vector<Tensor> quantized,packed;
  // The scalar fallback replicates each logical element across lanes. Bound
  // its live representation by one bank's row capacity. The packed strategy
  // instead streams channels through the accumulator, one token per lane.
  const I groupsPerBatch=std::max<I>(1,target.memory().words_per_bank/(x.shape[0]*tile));
  const I groups=x.shape[1]/tile;
  const auto rowPartition=policies.getAs<mlir::BoolAttr>("ftlpu.vector_bf16_token_halves");
  // Row partitioning assumes rows are tokens. After transposition they are
  // channels, so retain the scalar strategy when that policy is requested.
  const bool tokenLanes=x.shape[0]==tile && !(rowPartition && rowPartition.getValue());
  for(I group=0;group<x.shape[1]/tile;++group) {
    auto part=sliceColumns(x,group*tile,tile);
    if(tokenLanes)part=deltaTranspose(part);
    mlir::OpBuilder b(&context);auto loc=b.getUnknownLoc();
    mlir::OwningOpRef<mlir::ModuleOp> module=mlir::ModuleOp::create(loc);
    auto ty=type(&context,part);
    auto fn=mlir::func::FuncOp::create(loc,"activation_quantization",b.getFunctionType({ty},{ty}));
    module->push_back(fn);b.setInsertionPointToStart(fn.addEntryBlock());
    mlir::OperationState state(loc,fc::kernel::BlockFp8QdqOp::getOperationName());
    state.addOperands(fn.getArgument(0));state.addTypes(ty);
    auto *op=b.create(state);b.create<mlir::func::ReturnOp>(loc,op->getResults());
    if(tokenLanes) {
      // A lane owns one token and streams its K32 channels in order. The
      // existing axis-zero maximum gives 32 independent group scales; all
      // subsequent FP32 arithmetic retains those token lanes.
      fn->setAttr("ftlpu.vector_bf16_spill",b.getBoolAttr(true));
      fn->setAttr("ftlpu.qdq_token_lanes",b.getUnitAttr());
      mlir::IRRewriter rewriter(&context);
      fc::kernel::expandBlockFp8Arithmetic(op,fn.getArgument(0),true,rewriter,true);
    }
    std::string source;llvm::raw_string_ostream os(source);module->print(os);
    auto value=add(name+".qdq"+std::to_string(group),source,{part},{part})[0];
    quantized.push_back(tokenLanes?deltaTranspose(value):value);
    nodes.back().function->setAttr("ftlpu.imem_drain_after",b.getUnitAttr());
    if(!tokenLanes && groups>groupsPerBatch && (I(quantized.size())==groupsPerBatch || group+1==groups)) {
      packed.push_back(join(concat(quantized,1),name+".packed"+std::to_string(packed.size())));
      quantized.clear();
    }
  }
  auto result=concat(packed.empty()?quantized:packed,1);
  // A standalone QDQ can feed consumers with scatter-only native layouts
  // (e.g. attention K and V). Restore feature lanes once, shared by all such
  // consumers, using the ordinary wide-SXM transpose mover. Projection input
  // preparation can consume the token-lane views directly and skips this.
  return tokenLanes && materializeResult?join(result,name+".token_major"):result;
}
// A large immutable RHS is staged at the MXM port. Reserve just one
// copy per panel, balanced across the available ingress hemispheres.
std::set<I> eastPanelIngress;
Tensor lowerNativeBf16Projection(const std::string &name,const Tensor &input,
    const Tensor &weight,const Tensor &output) {
  const I m=input.shape[0],k=input.shape[1],n=weight.shape[1];
  // A pair of bound matrices can feed the same planar WS product as QK.
  // Form the NK view and pad only the reduction axis, before ingress.
  // The result has exactly M rows and N live lanes, including short tails.
  const I word=target.memory().bytes_per_word;
  if (weight.external() && input.dtype=="bf16" && weight.dtype=="bf16" &&
      (output.dtype=="f32" || output.dtype=="bf16") &&
      word>32 && word==target.throughput().mxm_rows && target.streams().streams_per_direction>=28 &&
      m>0 && m<=word && n>0 && k>0) {
    // Share the activation panels across output bands. Only the final
    // reduction panel is zero-padded. The wide product keeps its FP32
    // accumulator across every pair of K panels and drains once.
    std::vector<Tensor> lhs,bands;
    for (I first=0;first<k;first+=word) {
      const auto part=k<=word?name:name+".k"+std::to_string(first);
      const auto panel=sliceColumns(input,first,std::min(word,k-first));
      if (needsPlanarReblock(panel)) {
        lhs.push_back(reblockPlanarRows(part+".lhs",panel,true));
      } else if (input.external() || first+word<=k) {
        lhs.push_back(join(sliceColumns(input,first,word,true),part+".lhs",true));
      } else {
        // A resident partial word has no host padding contract. Open the
        // live channels through the FIFO, then append an explicit zero row
        // on the reduction axis before returning to token-major order.
        auto tail=sliceColumns(input,first,k-first);
        auto features=planarGatherTranspose(part+".features",tail,word,true);
        lhs.push_back(sliceRows(paddedWordTranspose(part+".lhs",features,true),0,m));
      }
    }
    for (I col=0;col<n;col+=word) {
      const I width=std::min(word,n-col);
      const auto band=n<=word?name:name+".n"+std::to_string(col);
      auto weights=deltaTranspose(n<=word?weight:sliceColumns(weight,col,width));
      std::vector<Tensor> rhs;
      for (I first=0;first<k;first+=word) {
        const auto part=k<=word?band:band+".k"+std::to_string(first);
        const bool compact=k>word && n>word &&
            ((k+word-1)/word)*n>target.memory().words_per_bank;
        if (compact && ((col/word+first/word)%2==0)) eastPanelIngress.insert(nodes.size());
        rhs.push_back(join(sliceColumns(weights,first,word,true),part+".rhs",!compact));
      }
      bands.push_back(wideProduct(band,lhs,rhs,output.dtype));
    }
    if (bands.size()>1) return concat(bands,1);
    auto product=bands.front();
    // The result port writes a whole word even for a short N. Expose
    // the physical stride to lane-preserving consumers, never to the ABI.
    if (output.dtype=="f32" && n<word && m%2==0 && m>=target.throughput().tile_rows) {
      product=this->output(nodes.size()-1,0,{m,word},output.dtype);
      nodes.back().outputs.front()=product;
      return sliceColumns(product,0,n);
    }
    return product;
  }
  if(input.dtype!="bf16" || weight.dtype!="bf16" || k%32 || n<1 || (n!=1 && n%32) || m<1)
    throw std::runtime_error("native BF16 projection requires positive M, K32, and scalar or N32 output");
  if(m>32) {
    std::vector<Tensor> rows;
    for(I first=0;first<m;first+=32) {
      const I count=std::min<I>(32,m-first);
      auto part=output;part.shape[0]=count;
      rows.push_back(lowerNativeBf16Projection(name+".row"+std::to_string(first),
                                              sliceRows(input,first,count),weight,part));
    }
    return concat(rows);
  }
  const I perSide=((n+63)/64)*32;V wi,xi;
  for(I side=0;side<2;++side)for(I row=0;row<perSide;++row)for(I d=0;d<k;++d)
    wi.push_back(d*n+std::min<I>(side*perSide+row,n-1));
  // MXM consumes a complete 32-row activation tile. Repeating the last live
  // token row is not a 32x32 block transpose, so a produced activation cannot
  // be read straight from its home when M is short: the wide SXM recognizer
  // rejects the repeated row and the passive copy cannot change lanes.
  // Establish the full 32 rows as a real matrix first. Repeating whole rows
  // moves every word verbatim, which the passive transport does support.
  Tensor activation=input;
  if(m<32 && !input.external()) {
    V rows;
    for(I t=0;t<32;++t)for(I d=0;d<k;++d)rows.push_back(std::min<I>(t,m-1)*k+d);
    activation=join(view(input,rows,{32,k}),name+".token_pad");
  }
  const bool paddedTokens=activation.size()!=input.size();
  for(I side=0;side<2;++side)for(I d=0;d<k;++d)for(I t=0;t<32;++t)
    xi.push_back(paddedTokens?t*k+d:std::min<I>(t,m-1)*k+d);
  Tensor out;out.shape={2,perSide,32};out.dtype=output.dtype;
  auto result=lowerActivationBatchMatmul(name,view(weight,wi,{2,perSide,k}),
      view(activation,xi,{2,k,32}),out,false,nullptr,nullptr,true,true,true);
  // One output feature already contains every token in lane order.
  // Return the live lanes of the first physical column directly.
  if(n==1)return view(result,range(m),output.shape);
  if(m<32) {
    // Consumers may pad/repeat a short token prefix. Establish complete
    // feature rows before that view so SXM sees whole transpose tiles;
    // a repeated partial transpose cannot be implemented by a MEM copy.
    V order;for(I t=0;t<32;++t)for(I d=0;d<n;++d)order.push_back(d*32+t);
    auto rows=join(view(result,order,{32,n}),name+".partial_token_rows");
    return sliceRows(rows,0,m);
  }
  V order;for(I t=0;t<m;++t)for(I d=0;d<n;++d)order.push_back(d*32+t);
  return view(result,order,output.shape);
}
// Weight tensors and output tensors use inverse views of the same Plan.
// No MEM transfer is needed. Scale blocks use order.logical() as well.
Tensor projectionColumns(Tensor x, const ftlpu::compiler::matmul::ColumnOrder &order,
                         bool output) {
  if (!order.span) return x;
  const I width=x.shape[1];
  V indices;
  indices.reserve(x.size());
  for (I row=0;row<x.shape[0];++row)
    for (I c=0;c<width;++c)
      indices.push_back(row*width+(output ? order.physical(c) : order.logical(c)));
  return view(x,indices,x.shape);
}

// Pair the last N word of two independent FP32 K groups. The second
// group may finish early on the last physical page.
struct IndependentTail {
  Tensor activation, weights;
  std::vector<float> scales;
  std::optional<Tensor> result;
  bool unequal=false;
};
Tensor lowerProjection(const std::string &name, const Tensor &input,
                       const Tensor &weight, const Tensor &output,
                       mlir::DictionaryAttr attributes,
                       bool quantizeActivation = false, bool narrowFinalPageSum = false,
                       IndependentTail *tailPair = nullptr) {
  const I tile = target.throughput().mxm_rows;
  const I m = input.shape[0], k = input.shape[1], n = weight.shape[1];
  const bool rectangular=directColumnRows && m==directColumnRows;
  const bool fullSweep=m==tile || rectangular;
  // Translate the logical scale grid once, before padding K or slicing a page.
  // Every physical tile must be covered by exactly one logical weight block.
  if(auto block=attributes.getAs<mlir::IntegerAttr>("rhs_block_size")) {
    const I side=block.getInt();
    const auto scales=attributes.getAs<mlir::DenseF32ArrayAttr>("rhs_block_scales");
    if(side<=0 || !scales || side%tile || scales.size()!=((n-1)/side+1)*((k-1)/side+1))
      throw std::runtime_error("W8 block grid cannot be mapped to whole target MXM tiles");
    llvm::SmallVector<float> grid;
    for(I col=0;col<n;col+=tile)
      for(I row=0;row<k;row+=tile)
        grid.push_back(scales.asArrayRef()[(col/side)*((k-1)/side+1)+row/side]);
    mlir::NamedAttrList physical(attributes);
    physical.erase("rhs_block_size");
    physical.set("rhs_block_scales",mlir::DenseF32ArrayAttr::get(&context,grid));
    attributes=physical.getDictionary(&context);
  }
  if(auto precision=attributes.getAs<mlir::StringAttr>("mxm_precision");precision && precision.getValue()=="bf16")
    return lowerNativeBf16Projection(name,input,weight,output);
  const bool fp8 = weight.dtype == "f8E4M3FN";
  if (fp8 && (tile % 32 || k % 32 || n % 32 || (quantizeActivation && tile != 32)))
    throw std::runtime_error("FP8 requires 32x32 scales and a compatible activation quantizer");
  if ((fp8 || weight.dtype == "i8") && input.dtype == "bf16" && k > 0 && k % tile) {
    if (!weight.external()) throw std::runtime_error("K-tail projection requires immutable weights");
    const I paddedK = ((k + tile - 1) / tile) * tile;
    auto w = weight;
    w.shape[0] = paddedK;
    w.data.resize(paddedK * n, 0);
    w.sourceContiguous = false;
    Tensor x;
    if (input.external()) x = sliceColumns(input, 0, paddedK, true);
    else if (tile==target.memory().bytes_per_word && tile>32) {
      // Zero weight columns still consume full, defined input words. Retain
      // the aligned prefix and extend just the last word in the transpose FIFO.
      const I tail=k%tile, first=k-tail;
      mlir::NamedAttrList attrs(policies);
      attrs.set("ftlpu.sxm_wide",mlir::BoolAttr::get(&context,true));
      policies=attrs.getDictionary(&context);
      std::vector<Tensor> rows;
      for (I t=0; t<m;) {
        // The aligned SwiGLU tail has a real full-width physical owner.
        // Its padded lanes never need to pass through a transpose FIFO.
        I live=rectangular ? m-t : std::min(tile,m-t);
        // A transpose reads one source address sequence. Stop where the
        // producer of the partial K word changes its bank or row sequence.
        const auto start=input.refs[t*k+first];
        const auto &source=nodes.at(start.node).outputs.at(start.output);
        // A mirrored pair stores each column in a consecutive bank span.
        // Its logical index wraps at half height, but the FIFO still sees
        // one contiguous word per token. Require the complete capture map
        // before keeping the band intact. Only the live K lanes are read.
        const auto &writer=nodes.at(start.node);
        bool paired=live==tile && tile%2==0 && writer.replicateColumns &&
            writer.pairedColumnReader>=0 && source.dtype=="bf16" &&
            source.shape==V{tile/2,2*tile};
        for(I r=0;r<live && paired;++r) {
          const I at=(t+r)*k+first;
          const auto ref=input.refs[at];
          const auto capture=fc::plan::fifoWordView(input.refs,at,tail,
              source.shape[0],source.shape[1],tile,false,-1);
          paired=ref.node==start.node && ref.output==start.output &&
              capture && capture->offset==r;
        }
        if(!paired && source.shape.size()==2) {
          for(I r=1;r<live;++r) {
            const auto next=input.refs[(t+r)*k+first];
            if(next.node!=start.node || next.output!=start.output ||
               next.index!=start.index+r*source.shape[1]) { live=r;break; }
          }
        }
        auto p=name+".pad_k"+std::to_string(t);
        Tensor padded;
        // A FIFO commits the complete physical word, even when the logical
        // view exposes only its prefix. Zero K weights make the suffix inert.
        const auto ref=input.refs[t*k+first];
        bool resident=ref.node>=0 && nodes[ref.node].gatheredFifo;
        if (resident) {
          const auto &source=nodes[ref.node].outputs[ref.output];
          resident=source.shape[1]==tile && ref.index%tile==0 && ref.index+live*tile<=source.size();
          for (I r=0;r<live && resident;++r)
            for (I c=0;c<tail;++c) {
              const auto next=input.refs[(t+r)*k+first+c];
              if (next.node!=ref.node || next.output!=ref.output || next.index!=ref.index+r*tile+c) {
                resident=false;
                break;
              }
            }
          if (resident) padded=sliceRows(source,ref.index/tile,live);
        }
        if (!resident && alignPackedWeights && alignedProductTails.count(ref.node) &&
            writer.residentActivationTileCommands==gateFrames() &&
            source.shape==V{live,tile} && source.dtype=="bf16" && !ref.index) {
          resident=true;
          for(I row=0;row<live;++row)for(I col=0;col<tail;++col) {
            const auto value=input.refs[(t+row)*k+first+col];
            if(value.node!=ref.node || value.output!=ref.output || value.index!=row*tile+col)
              resident=false;
          }
          if(resident)padded=source;
        }
        if (!resident) {
          if (rectangular)
            throw std::runtime_error("rectangular W8 sweep needs a complete aligned activation tail");
          auto rectangle=sliceColumns(sliceRows(input,t,live),first,tail);
          auto features=planarGatherTranspose(p+".features",std::move(rectangle),live,false);
          // The FIFO repeats its last valid capture row to fill the output
          // word. Those lanes multiply zero weights in the padded K tile.
          padded=planarGatherTranspose(p+".word",std::move(features),tile,true);
        }
        if (first) padded=concat({sliceColumns(sliceRows(input,t,live),0,first),padded},1);
        rows.push_back(padded);
        t+=live;
      }
      x=concat(rows);
    } else {
      // The added reduction weights are zero. Reuse an existing feature
      // of this token so the view never reads an unallocated SRAM lane.
      V order;
      for (I row=0; row<m; ++row)
        for (I c=0; c<paddedK; ++c) order.push_back(row*k + std::min(c,k-1));
      x = view(input,order,{m,paddedK});
    }
    if (fp8) {
      if (auto scales=attributes.getAs<mlir::DenseF32ArrayAttr>("rhs_block_scales")) {
        if (scales.size()!=(n/32)*(k/32)) throw std::runtime_error("invalid FP8 K tail scales");
        llvm::SmallVector<float> padded;
        for (I r=0;r<n/32;++r) {
          auto row=scales.asArrayRef().slice(r*(k/32),k/32);
          padded.append(row.begin(),row.end());
          padded.append((paddedK-k)/32,1.f);
        }
        mlir::NamedAttrList cfg(attributes);
        cfg.set("rhs_block_scales",mlir::DenseF32ArrayAttr::get(&context,padded));
        attributes=cfg.getDictionary(&context);
      }
    }
    return lowerProjection(name,x,w,output,attributes,quantizeActivation,narrowFinalPageSum);
  }
  // Round the last M tile up with an address view. Scaling and accumulation
  // operate independently per row, so the extra lanes can be discarded.
  if (fp8 && tile == 32 && m > 0 && m % tile) {
    const I paddedRows=((m-1)/tile+1)*tile;
    V order;
    for (I row=0;row<paddedRows;++row)
      for (I col=0;col<k;++col) order.push_back(std::min(row,m-1)*k+col);
    auto padded=view(input,order,{paddedRows,k});
    auto result=output;result.shape[0]=paddedRows;
    return sliceRows(lowerProjection(name,padded,weight,result,attributes,quantizeActivation),0,m);
  }
  if (m <= 0 || n <= 0 || k <= 0 || k % tile
      || (fp8 && tile==32 && (m % tile || n % (2 * tile))))
    throw std::runtime_error("shared projection requires supported aligned dimensions");
  const auto paging = fc::target::GraphWeightPaging::resolve(target, policies);
  const ftlpu::compiler::matmul::Shape dims{m, k, n, tile};
  // NMX2's scale port consumes one parameter per weight tile. A
  // per-tensor W8 scale broadcasts unchanged to all reduction tiles.
  if (input.dtype=="bf16" && weight.dtype=="i8" && !attributes.get("rhs_block_scales") &&
      !attributes.get("rhs_scale_west") && n%tile==0) {
    if (auto scalar=attributes.getAs<mlir::FloatAttr>("rhs_scale")) {
      mlir::NamedAttrList native(attributes);
      native.set("rhs_block_scales",mlir::DenseF32ArrayAttr::get(&context,
          std::vector<float>(dims.tile_count(),scalar.getValue().convertToFloat())));
      attributes=native.getDictionary(&context);
    }
  }
  const auto blockScales = attributes.getAs<mlir::DenseF32ArrayAttr>("rhs_block_scales");
  if (blockScales && blockScales.size() != (fp8 ? (n/32)*(k/32) : dims.tile_count()))
    throw std::runtime_error("projection block scale shape mismatch");
  if (rectangular && input.external()) {
    if (!packedActivationRegion || !columnPairW1 || !independentHalfScales ||
        !blockScales || input.dtype!="bf16" || weight.dtype!="i8" || !weight.external() ||
        quantizeActivation || tailPair || attributes.get("acc_reduction"))
      throw std::runtime_error("invalid rectangular W8 input");
    // Six K words can exceed one bank at this M. Keep the exact logical
    // activation, but bind each complete word independently once, shared
    // by every N band. The physical linker proves both read ports.
    std::vector<Tensor> words;
    for(I c=0;c<k;c+=tile)
      words.push_back(join(sliceColumns(input,c,tile),name+".input"+std::to_string(c),true));
    return lowerProjection(name,concat(words,1),weight,output,attributes,false,narrowFinalPageSum);
  }
  namespace mm = ftlpu::compiler::matmul;
  const auto &throughput=target.throughput();
  const I stripes=target.attention_output_weight_slices().size();
  const mm::WeightLayout weights(dims, stripes);
  const bool scaledWeights=blockScales || attributes.get("ftlpu.fp8_scale_parameter");
  const mm::Resources resources{paging.rows, target.memory().words_per_bank,
      throughput.mxm_accumulator_blocks * tile, target.memory().hemispheres,
      scaledWeights ? I(throughput.mxms_per_hemisphere) : I(1)};
  mm::Constraints limits;
  limits.packing=mm::Packing::Striped;
  if (auto page=attributes.getAs<mlir::IntegerAttr>("planned_page_k")) {
    const I step=page.getInt(),panel=tile*resources.sides;
    if (!fp8 || !weight.external() || quantizeActivation || m>tile ||
        step<=0 || step%tile || step>=k || !fc::plan::fp8PageItemCapacity(target,step,paging.rows))
      throw std::runtime_error("invalid native FP8 K-page geometry");
    // Each N band owns a fixed pair of accumulators until its final K
    // tile. No intermediate FP32 value may be rounded or exported.
    std::vector<Tensor> bands;
    mlir::Builder b(&context);
    for (I col=0;col<n;col+=panel) {
      const I width=std::min(panel,n-col);
      const auto chain=name+".columns"+std::to_string(col);
      auto band=sliceColumns(weight,col,width);
      for (I first=0;first<k;first+=step) {
        const I count=std::min(step,k-first);
        mlir::NamedAttrList cfg(attributes);
        cfg.erase("planned_page_k");
        cfg.set("acc_reduction",b.getDictionaryAttr({
            b.getNamedAttr("chain",b.getStringAttr(chain)),
            b.getNamedAttr("first_k",b.getI64IntegerAttr(first)),
            b.getNamedAttr("total_k",b.getI64IntegerAttr(k))}));
        if (blockScales) {
          llvm::SmallVector<float> grid;
          for (I row=col/32;row<(col+width)/32;++row) {
            const auto span=blockScales.asArrayRef().slice(row*(k/32)+first/32,count/32);
            grid.append(span.begin(),span.end());
          }
          cfg.set("rhs_block_scales",b.getDenseF32ArrayAttr(grid));
        }
        auto part=output;
        part.shape[1]=width;
        if (first+count<k) part.dtype="f32";
        auto result=lowerProjection(chain+".kpage"+std::to_string(first),
            sliceColumns(input,first,count),sliceRows(band,first,count),part,cfg.getDictionary(&context));
        if (first+count==k) bands.push_back(result);
      }
    }
    return concat(bands,1);
  }
  if (fp8) {
    limits.max_panels=fc::plan::fp8PageItemCapacity(target,k,paging.rows);
    if (!limits.max_panels)
      throw std::runtime_error("one projection reduction item exceeds weight page capacity");
  }
  if (auto planned=attributes.getAs<mlir::IntegerAttr>("planned_page_columns")) {
    const I width=planned.getInt(), item=resources.sides*tile;
    if (!fp8 || width<=0 || width%item || width/item>limits.max_panels)
      throw std::runtime_error("Plan -> Tensor requires replanning: FP8 page exceeds the independent weight slot");
    limits.max_panels=width/item;
  }
  // Resolve policy and producer constraints before assigning individual
  // pages. The original M keeps the K partition stable across row stripes.
  if (auto full=attributes.getAs<mlir::IntegerAttr>("graph_full_projection_rows"))
    limits.burst_rows=full.getInt();
  limits.weight_streams=throughput.mxm_prefill_weight_streams;
  limits.parallel_columns=paging.overlap && target.supports_mxm_weight_activation_overlap() &&
      limits.weight_streams<throughput.mxm_int8_load_streams_per_cycle;
  limits.allow_bands=allowPageFirst;
  limits.one_wave=pageSumPlacement==PageSumPlacement::WaveColumnPairs;
  limits.can_retain_acc=blockScales && fc::target::NativeProjectionTiming::fits(target);
  // A resident head consumes the final BF16 cast. Retain FP32 across
  // short K pages in MXM when the existing bank and band checks allow
  // it, avoiding a compact VXM sum in a native-only vector image.
  limits.allow_short_acc=limits.can_retain_acc && !fp8 && !quantizeActivation &&
      (throughput.native_vxm_activations || (residentHeadRotary && narrowFinalPageSum));
  // A mirrored producer word has its own planar home for every K tile.
  // No monolithic M*(K/tile) staging bank is necessary in this case.
  // Check the logical word mapping before tiling; the handoff verifier
  // independently checks actual mirrored ports before accepting this plan.
  const bool segmentedActivation = [&] {
    // Preserve the existing W8 grouping and accumulator chain for direct
    // column drains. Segmented input selects a different row tiling before
    // the physical word owners and the final projection ports are known.
    if (!rectangular && columnStreams && !input.external() && !input.refs.empty()) {
      const auto src=input.refs.front();
      if (src.node>=0 && nodes.at(src.node).function &&
          nodes.at(src.node).function->hasAttr("ftlpu.column_swiglu")) return false;
    }
    if ((!limits.allow_bands && !attributes.get("acc_reduction")) || !blockScales ||
        quantizeActivation || input.external() ||
        input.dtype!="bf16" || weight.dtype!="i8" || !weight.external() ||
        !fullSweep || tile!=target.memory().bytes_per_word || tile%64 ||
        I(input.refs.size())!=m*k || target.memory().hemispheres!=2 ||
        tile!=ftlpu::hw::kTileRows*ftlpu::hw::kLanesPerTile) return false;
    for (I c=0;c<k;c+=tile) {
      const auto src=input.refs[c];
      if (src.node<0 || src.index!=0) return false;
      const auto &producer=nodes.at(src.node);
      const auto &word=producer.outputs.at(src.output);
      const bool ingress=rectangular && packedActivationRegion && !producer.module &&
          producer.mirroredJoin && producer.inputs.size()==1 && producer.inputs[0].external() &&
          producer.inputs[0].shape==V{m,tile} && producer.inputs[0].dtype=="bf16";
      if (word.shape!=V{m,tile} || word.dtype!="bf16" ||
          !((producer.residentActivationTileCommands && !src.output) ||
            (producer.gatheredFifo && producer.mirroredJoin) || ingress)) return false;
      TensorRefs refs;
      for (I row=0;row<m;++row)refs.append(input.refs,row*k+c,tile);
      if(!refs.isWholeProducer(src,m*tile))return false;
    }
    return true;
  }();
  const bool singleTile = tile != 32 || output.dtype == "f32" || (m > tile && m % tile);
  limits.segmented_input=segmentedActivation;
  limits.rectangular_rows=rectangular;
  limits.max_rows=rectangular ? m : fp8 || singleTile || (segmentedActivation && attributes.get("acc_reduction"))
      ? tile : resources.acc_rows;
  limits.staged_input=!rectangular && singleTile && !fp8 && !(segmentedActivation && attributes.get("acc_reduction"));
  // Only substitute for a complete reduction. Existing spilled FP32
  // partial sums must retain their original rounding boundaries.
  // A panel too large for a full slot has an existing FP32 sum
  // boundary. Determine its outer groups before selecting sibling
  // stripes. Lanes and row staging subdivide a group, never join two.
  const bool groupedW8=limits.can_retain_acc && !fp8 && !quantizeActivation &&
      limits.allow_bands && nativeW8SiblingPorts() && !attributes.get("acc_reduction") &&
      fullSweep && input.dtype=="bf16" && weight.external() && weight.dtype=="i8" &&
      output.dtype=="f32" && !weights.panel_capacity(resources.slot_rows);
  if(groupedW8)limits.parallel_columns=false;
  auto physical=mm::plan(weights,resources,limits);
  if (!physical.split_k && physical.columns_per_page && fullSweep &&
      nativeW8SiblingPorts() &&
      paging.overlap && limits.can_retain_acc &&
      input.dtype=="bf16" && weight.dtype=="i8" && weight.external() &&
      !fp8 && !quantizeActivation && !attributes.get("acc_reduction") && limits.allow_bands) {
    auto candidate=limits;
    candidate.parallel_columns=true;
    candidate.weight_streams=throughput.mxms_per_hemisphere;
    // Staging a whole K panel can force multiple M stripes even if
    // both output pairs fit. Retain each *existing* FP32 reduction
    // separately. Split only within it, never across a rounding boundary.
    if (((limits.staged_input && physical.row_tiles()>1) ||
         (rectangular && k/tile>resources.bank_rows/tile)) &&
        n>=resources.sides*resources.units_per_side*tile &&
        output.dtype=="f32" && !attributes.get("planned_page_widths"))
      candidate.max_panels=1;
    auto paired=mm::plan(weights,resources,candidate);
    if(paired.paired && paired.keep_acc && paired.split_k && n>2*tile) physical=paired;
  }
  const I columnsPerItem=physical.columns_per_item;
  // A weight slot can hold many more panels than their live outputs
  // when K is short. Restrict only the N pages of a full-K planar W8
  // result. Split reductions and explicitly planned FP8 pages keep
  // their own proven tile and accumulation order.
  const bool planarDrain = !physical.split_k && !fp8 && !quantizeActivation &&
      input.dtype=="bf16" && weight.dtype=="i8" && output.dtype=="f32" &&
      !attributes.get("acc_reduction") && !attributes.get("planned_page_widths");
  const I columnsPerPage=planarDrain ? physical.planar_page_columns(resources.bank_rows)
                                     : physical.columns_per_page;
  const I groupKTiles=physical.k_tiles_per_page, groupK=groupKTiles*tile;
  const auto localUnits=physical.local_units;
  const bool pairColumns=physical.paired;
  if (physical.split_k && !fp8 && weight.dtype=="i8" && input.dtype=="bf16" &&
      output.dtype=="f32" && weight.external() && !quantizeActivation) {
    if (physical.long_bands && columnsPerPage) usedLongProjectionBands=true;
    const bool keepAcc=physical.keep_acc;
    // Two simultaneous gate/up pairs need two long SiLU and two
    // shorter multiply windows. Equalize the short pages so the next
    // weight upload does not have to reuse a bank still being read by
    // the preceding long page. SiLU hides the shorter third reduction.
    // The compiler never waits for an estimated transfer completion.
    V activationPages;
    if(packedActivationRegion && !attributes.get("acc_reduction")) {
      const auto enabled=[&](llvm::StringRef key) {
        auto policy=policies.getAs<mlir::BoolAttr>(key);
        return !policy || policy.getValue();
      };
      const I remainder=k/tile-2*groupKTiles;
      const bool eligible=keepAcc && input.external() && narrowFinalPageSum &&
          mxmBufferOverlap && enabled("ftlpu.graph_schedule_overlap") &&
          enabled("ftlpu.projection_consumer_overlap") &&
          throughput.native_vxm_activations && throughput.vxm_alus==16 &&
          throughput.mxms_per_hemisphere==2 && localUnits==2 && m==tile &&
          m>=256 && m<=1023 && m%4==0 && target.memory().hemispheres==2 &&
          target.streams().streams_per_direction==32 &&
          target.streams().c2c_streams_per_direction<=8 &&
          target.memory().slices_per_hemisphere>=40 &&
          target.streams().mem_slices_per_register_group<=4 &&
          remainder>=4 && remainder<=groupKTiles;
      auto saved=packedActivationRegion->getAttrOfType<mlir::DenseI64ArrayAttr>("activation_k_pages");
      if(eligible && (!replayActivationPages || saved)) {
        packActivationScales=true;
        const I shortK=((remainder+1)/2)*tile;
        activationPages={groupK,shortK,k-groupK-2*shortK,shortK};
        // An earlier Plan assigned an odd spare block to the third
        // reduction. Preserve that exact partition on explicit replay.
        const V previous={groupK,shortK,groupK,(remainder/2)*tile};
        if(saved && saved.asArrayRef()==llvm::ArrayRef<int64_t>(previous))
          activationPages=previous;
        if(!replayActivationPages)
          packedActivationRegion->setAttr("activation_k_pages",
              mlir::DenseI64ArrayAttr::get(&context,activationPages));
      }
      if(saved && saved.asArrayRef()!=llvm::ArrayRef<int64_t>(activationPages))
        throw std::runtime_error("Plan -> Tensor requires replanning: inconsistent gated K pages");
    }
    auto recordPaging=[&](const std::string &projection) {
      strategySelections.push_back(J{{"node",projection},{"selected","projection_k_pages"},
          {"reduction_page_width",groupK},{"partial_sum_home",keepAcc?"mxm_accumulator":"mem"}});
    };
    recordPaging(name);
    if(auto source=attributes.getAs<mlir::StringAttr>("graph_full_projection_name"))
      recordPaging(source.str());
    const I band=physical.band_columns;
    // A paired W8 stripe is ordered E0,W0,E1,W1. Keep quantization words
    // intact. A partial Up word also owns the first lanes of Gate, so pair
    // this boundary word with the final partial Gate word separately.
    V packedWords;
    if(columnPairW1 && packedActivationRegion && (input.external() || rectangular) && weight.external() &&
       weight.dtype=="i8" && keepAcc && narrowFinalPageSum && blockScales &&
       !tailPair && activationPages.empty() && band==4*tile && fullSweep &&
       tile==target.memory().bytes_per_word && target.throughput().mxms_per_hemisphere==2 &&
       k%tile==0 && n%2==0 && blockScales.size()==((n+tile-1)/tile)*(k/tile)) {
      const I full=(n/2)/tile,tail=(n/2)%tile;
      if(full>=2 && full%2==0 && (tail==0 || tail>tile/2)) {
        const I gate=full+(tail!=0);
        for(I i=0;i<full;i+=2)
          packedWords.insert(packedWords.end(),{i,i+1,gate+i,gate+i+1});
        if(tail)packedWords.insert(packedWords.end(),{full,gate+full});
      }
    }
    // N is packed as two logical halves. A word of the second half
    // can straddle two quantization blocks. Preserve both scale tables
    // and the exact reversed-N transition in the native load.
    const I shift=alignPackedWeights && !packedWords.empty() && (n/2)%tile ?
        tile-(n/2)%tile : 0;
    const I halfWords=(n/2+tile-1)/tile;
    // Weights quantized separately for each half use the same physical
    // placement but already have one scale per aligned word.
    const bool splitScales=shift && !independentHalfScales;
    if(independentHalfScales && packedActivationRegion && blockScales) {
      if(packedWords.empty() || 2*halfWords*(k/tile)!=blockScales.size())
        throw std::runtime_error("unsupported independent W8 scale count");
      usedIndependentScales=true;
    }
    const bool independent=tailPair && keepAcc && band==4*tile &&
        n>band && n%band>0 && n%band<=tile && fullSweep && activationPages.empty() &&
        blockScales && !narrowFinalPageSum &&
        tailPair->weights.shape==V{2*groupK,2*tile} &&
        I(tailPair->scales.size())==2*groupK/tile &&
        (tailPair->unequal ?
          (tailPair->activation.shape[0]==m && tailPair->activation.shape[1]>groupK &&
           tailPair->activation.shape[1]<2*groupK &&
           k==(tailPair->result ? tailPair->activation.shape[1] : 2*groupK)) :
          (k==2*groupK && tailPair->activation.shape==input.shape));
    if(tailPair && tailPair->unequal && !independent)
      throw IndependentTailRetry("incompatible unequal projection tail partitions");
    // Keep full-precision page partials. Narrow only after all K groups
    // have been reduced and the caller has applied its bias.
    std::vector<Tensor> bands;
    for (I column=0;column<n;column+=band) {
      const I width=std::min(band,n-column);
      const auto bandName=band<n ? name+".columns"+std::to_string(column) : name;
      const bool jointTail=independent && width<=tile;
      if(jointTail && tailPair->result) {
        bands.push_back(*tailPair->result);
        continue;
      }
      const I pair=2*tile;
      // The second mirrored FP32 head reads byte streams 16..23.
      // Short rows need the native single-column FP32 add, not
      // the separate compact paired-page program.
      const bool bilateral=!narrowFinalPageSum && !shortBiasedAttention && pageSumPlacement!=PageSumPlacement::Independent && allowPageFirst && pairColumns && tile==target.memory().bytes_per_word &&
          target.memory().hemispheres==2 && target.streams().streams_per_direction>=24 && width>=pair;
      const I paired=bilateral ? ((width+pair-1)/pair)*pair : 0;
      const I storedWidth=shift ? ((width+tile-1)/tile)*tile : jointTail ? pair : bilateral ? paired : width;
      std::optional<Tensor> slicedWeight;
      if(!packedWords.empty()) {
        auto &b=slicedWeight.emplace();
        b.shape={k,storedWidth};
        b.dtype=weight.dtype;
        b.constant=weight.constant;
        b.sourceContiguous=false;
        b.sourceOffset=weight.sourceOffset+packedWords.at(column/tile)*tile;
        b.sourceView=weight.sourceView+(shift?"/aligned_pair_words@":"/pair_words@")+std::to_string(weight.sourceOffset)+":"+
            std::to_string(n)+","+std::to_string(tile)+","+std::to_string(storedWidth);
        if(!weight.hasUnboundPayload()) {
          if(I(weight.data.size())!=k*n)throw std::runtime_error("invalid packed W8 payload");
          b.data.resize(b.size(),0);
        }
        for(I offset=0;offset<width;offset+=tile) {
          const I index=packedWords.at((column+offset)/tile);
          const I from=index*tile-(index>=halfWords?shift:0);
          const I len=shift?std::min(tile,n/2-index%halfWords*tile):std::min(tile,width-offset);
          if(from+len>n)throw std::runtime_error("invalid packed W8 word");
          b.sourceView+=","+std::to_string(from);
          if(!b.data.empty())
            for(I r=0;r<k;++r)
              std::memcpy(b.data.data()+r*storedWidth+offset,weight.data.data()+r*n+from,len);
        }
      } else if (band<n || storedWidth!=width) slicedWeight=sliceColumns(weight,column,storedWidth,true);
      const auto &bandWeight=slicedWeight ? *slicedWeight : weight;
      Tensor bandOutput=output;
      bandOutput.shape={m,storedWidth};
      // An NVX3 add drains into the opposite MEM hemisphere. Pack
      // each W8 page (and its scales) in the incoming sum's physical order.
      // Select the first order so the final sum has the ordinary output ABI.
      bool reversed=!keepAcc && ((k+groupK-1)/groupK-1)%2!=0;
      Tensor sum;
      // Only the first two equal groups are candidates. The page-local
      // reduction order, all later groups and the logical sum stay intact.
      std::optional<IndependentTail> next;
      std::optional<IndependentTail> finalPair;
      bool pairedTailOnFirstSum=false;
      if(!tailPair && allowIndependentTails && !keepAcc && !paired &&
         blockScales && activationPages.empty() && fullSweep && tile%64==0 &&
         tile==target.memory().bytes_per_word && resources.sides==2 &&
         resources.units_per_side==2 && nativeW8SiblingPorts() &&
         k>=2*groupK && groupK>tile && column==0 && width==n &&
         n>4*tile && n%(4*tile)>0 && n%(4*tile)<=tile &&
         !input.external() && input.refs.size()==size_t(m*k) &&
         !attributes.get("acc_reduction") && !attributes.get("planned_page_widths")) {
        bool matched=true;
        for(I col=0;matched && col<2*groupK;col+=tile) {
          const auto ref=input.refs[col];
          if(ref.node<0 || ref.output || ref.index) {matched=false;break;}
          const auto &source=nodes.at(ref.node);
          // Both forms produce a complete mirrored word. The split
          // producer packs the second half into the next column, while
          // column programs drain a row-major word. The physical linker
          // still proves the two owners and their actual ports.
          const bool split=!rectangular && source.pairedColumnReader>=0 && source.replicateColumns &&
              source.outputs.size()==1 && source.outputs.front().shape==V{tile/2,2*tile};
          const bool whole=columnStreams && source.residentActivationTileCommands==gateFrames() &&
              source.function && source.function->hasAttr("ftlpu.column_swiglu") &&
              source.outputs.size()==1 && source.outputs.front().shape==V{m,tile};
          matched=(split || whole) && source.outputs.front().dtype=="bf16";
          for(I row=0;matched && row<m;++row)for(I lane=0;lane<tile;++lane) {
            const auto r=input.refs[row*k+col+lane];
            if(r.node!=ref.node || r.output ||
                r.index!=(split ? (row%(tile/2))*2*tile+(row/(tile/2))*tile+lane
                                : row*tile+lane)) {
              matched=false;break;
            }
          }
        }
        if(matched) {
          next.emplace();
          next->activation=sliceColumns(input,groupK,groupK);
          const I c=n-n%(4*tile);
          auto compact=sliceColumns(weight,c,tile,true);
          V rows;rows.reserve(2*groupK*tile);
          for(I r=0;r<groupK;++r)for(I side=0;side<2;++side)
            for(I lane=0;lane<tile;++lane)
              rows.push_back((r+side*groupK)*tile+lane);
          next->weights=view(compact,rows,{groupK,2*tile});
          auto scales=blockScales.asArrayRef().slice((c/tile)*(k/tile)+groupK/tile,groupK/tile);
          next->scales.assign(scales.begin(),scales.end());
          // The last two reduction groups use the same N tail. Keep the
          // logical K axes independent, including the shorter final group.
          // Only the checkpoint page is rectangular. Its unused bytes refer
          // to an explicit zero in the padded N word, never another scale
          // group or an activation that is not yet available.
          const I west=k-3*groupK;
          if(allowUnequalTails && kernelHandoffPlan && groupedW8 &&
             narrowFinalPageSum && n-c<tile && groupK%(2*tile)==0 &&
             west>groupK/2 && west<groupK && west%tile==0) {
            bool complete=true;
            for(I col=2*groupK;complete && col<k;col+=tile) {
              const auto first=input.refs[col];
              if(first.node<0 || first.output || first.index) { complete=false;break; }
              const auto &src=nodes.at(first.node);
              complete=src.function && src.function->hasAttr("ftlpu.column_swiglu") &&
                   src.residentActivationTileCommands==gateFrames() &&
                   src.outputs.size()==1 && src.outputs.front().dtype=="bf16" &&
                   src.outputs.front().shape==V{m,tile};
              for(I r=0;complete && r<m;++r)for(I l=0;l<tile;++l) {
                const auto x=input.refs[r*k+col+l];
                if(x.node!=first.node || x.output || x.index!=r*tile+l) {
                  complete=false;break;
                }
              }
            }
            if(complete) {
              auto &pairedLast=finalPair.emplace();
              pairedLast.unequal=true;
              pairedLast.activation=sliceColumns(input,3*groupK,west);
              rows.clear();
              for(I r=0;r<groupK;++r)for(I side=0;side<2;++side)
                for(I l=0;l<tile;++l)
                  rows.push_back(side && r>=west ? n-c :
                      ((2+side)*groupK+r)*tile+l);
              pairedLast.weights=view(compact,rows,{groupK,2*tile});
              auto lastScales=blockScales.asArrayRef().slice(
                  (c/tile)*(k/tile)+3*groupK/tile,west/tile);
              pairedLast.scales.assign(lastScales.begin(),lastScales.end());
              pairedLast.scales.resize(groupK/tile,1.f);
            }
          }
        }
      }
      I count=0;
      for (I first=0,page=0;first<k;first+=count,++page) {
        count=activationPages.empty()?std::min(groupK,k-first):activationPages.at(page);
        const auto label=bandName+".kpage"+std::to_string(first);
        mlir::NamedAttrList pageAttrs(attributes);
        if (keepAcc) {
          mlir::Builder b(&context);
          pageAttrs.set("acc_reduction",b.getDictionaryAttr({
              b.getNamedAttr("chain",b.getStringAttr(bandName)),
              b.getNamedAttr("first_k",b.getI64IntegerAttr(first)),
              b.getNamedAttr("total_k",b.getI64IntegerAttr(k))}));
          if (narrowFinalPageSum && first+count==k) bandOutput.dtype="bf16";
        } else if (groupedW8 && !paired && activationPages.empty() &&
                   width==resources.sides*resources.units_per_side*tile &&
                   count/tile>=2 && count/tile<=resources.bank_rows/m &&
                   count/tile<=weights.slots(resources.slot_rows)/resources.units_per_side) {
          // A complete group can use one first-and-last ACC page. This
          // gives the same four sibling ports without carrying a partial
          // across the FP32 boundary of the next group.
          mlir::Builder b(&context);
          pageAttrs.set("acc_reduction",b.getDictionaryAttr({
              b.getNamedAttr("chain",b.getStringAttr(label)),
              b.getNamedAttr("first_k",b.getI64IntegerAttr(0)),
              b.getNamedAttr("total_k",b.getI64IntegerAttr(count))}));
        }
        if (bilateral && storedWidth-width>=tile) {
          pageAttrs.set("graph_band_live_columns",mlir::IntegerAttr::get(
              mlir::IntegerType::get(&context,64),width));
          pageAttrs.set("graph_pair_order_reversed",mlir::BoolAttr::get(&context,reversed));
        }
        // The previous binary sum drains each word to the opposite side.
        // When the next source covers full sibling pairs, exchange the two
        // physical N words (including scales), then undo it in the SSA view.
        const I reversePrefix=alternateSumPages && pairRemainderRows && pairedTailOnFirstSum &&
            next && page==2 && first+count<k && k-first-count<=groupK &&
            narrowFinalPageSum && groupedW8 && !paired && blockScales &&
            count==groupK && kernelHandoffPlan ? width/(4*tile)*(4*tile) : 0;
        const I reversedColumns=reversePrefix ? reversePrefix : (reversed ? paired : 0);
        if(blockScales) {
          llvm::SmallVector<float> page, second;
          for(I col=0;col<storedWidth;col+=tile) {
            const I original=column+(col<reversedColumns ? ((col/tile)^1)*tile : col);
            if(jointTail && col==tile) {
              const auto start=tailPair->scales.begin()+first/tile;
              page.append(start,start+count/tile);
              continue;
            }
            if (original>=column+width) {page.append(count/tile,1.f);continue;}
            const I scaleWord=packedWords.empty()?original/tile:packedWords.at(original/tile);
            const auto part=blockScales.asArrayRef().slice(scaleWord*(k/tile)+first/tile,count/tile);
            page.append(part.begin(),part.end());
            if(splitScales && scaleWord>=halfWords) {
              const auto prev=blockScales.asArrayRef().slice((scaleWord-1)*(k/tile)+first/tile,count/tile);
              second.append(prev.begin(),prev.end());
            }
          }
          if(splitScales) {
            if(I(second.size())*2!=I(page.size()) || reversedColumns)
              throw std::runtime_error("invalid paired W8 split scale map");
            pageAttrs.set("rhs_second_scales",mlir::DenseF32ArrayAttr::get(&context,second));
            pageAttrs.set("rhs_scale_split",mlir::IntegerAttr::get(mlir::IntegerType::get(&context,64),tile-shift));
          }
          pageAttrs.set("rhs_block_scales",mlir::DenseF32ArrayAttr::get(&context,page));
        }
        auto pageWeight=sliceRows(jointTail?tailPair->weights:bandWeight,first,count);
        if (reversePrefix) {
          // A rectangular word permutation repeats on every row. Encode
          // the exact source mapping once rather than expanding it into
          // an index per byte and a source-view run for every word.
          if(!pageWeight.external() || pageWeight.dtype!="i8" ||
             pageWeight.shape!=V{count,storedWidth} || reversePrefix>storedWidth ||
             reversePrefix%pair || (!pageWeight.hasUnboundPayload() &&
             I(pageWeight.data.size())!=pageWeight.size()))
            throw IndependentTailRetry("invalid W8 word permutation");
          pageWeight.sourceView+="/swap_pairs@"+std::to_string(pageWeight.sourceOffset)+":"+
              std::to_string(count)+","+std::to_string(storedWidth)+","+
              std::to_string(reversePrefix)+","+std::to_string(tile);
          pageWeight.sourceContiguous=false;
          pageWeight.sourceOffset+=tile;
          if(!pageWeight.hasUnboundPayload())
            for(I row=0;row<count;++row)for(I col=0;col<reversePrefix;col+=pair) {
              auto low=pageWeight.data.begin()+row*storedWidth+col;
              std::swap_ranges(low,low+tile,low+tile);
            }
        } else if (paired && reversed) {
          V order; order.reserve(pageWeight.size());
          for (I row=0;row<count;++row) for (I col=0;col<storedWidth;++col)
            order.push_back(row*storedWidth+((col/tile)^1)*tile+col%tile);
          pageWeight=view(pageWeight,order,pageWeight.shape);
        }
        const auto beforePage=nodes.size();
        auto partial=lowerProjection(label,sliceColumns(input,first,count),
                                     pageWeight,bandOutput,pageAttrs.getDictionary(&context),
                                     false,false,next && page<2?&*next:
                                        finalPair && (page==2 || page==3)?&*finalPair:nullptr);
        if(finalPair && page==3) {
          if(!finalPair->result)
            throw IndependentTailRetry("missing unequal projection output");
          usedUnequalTails=true;
          (*kernelHandoffPlan)->setAttr("ftlpu.plan.unequal_projection_tails",
                                       mlir::UnitAttr::get(&context));
        }
        if(reversePrefix) {
          if(partial.shape!=V{m,width} || partial.dtype!="f32")
            throw IndependentTailRetry("alternate word order requires an FP32 partial sum");
          std::vector<Tensor> words;
          for(I c=0;c<reversePrefix;c+=tile)
            words.push_back(sliceColumns(partial,((c/tile)^1)*tile,tile));
          if(reversePrefix<width)
            words.push_back(sliceColumns(partial,reversePrefix,width-reversePrefix));
          partial=concat(words,1);
          usedAlternateSumPages=true;
          (*kernelHandoffPlan)->setAttr("ftlpu.plan.alternate_sum_pages",mlir::UnitAttr::get(&context));
        }
        if(jointTail) {
          if(nodes.size()!=beforePage+1 || partial.shape!=V{m,pair} ||
             nodes.back().inputs.size()!=2 || nodes.back().inputs[0].shape!=V{m,count} ||
             nodes.back().inputs[1].shape!=V{count,pair})
            throw IndependentTailRetry("independent tail requires a single physical page");
          auto &node=nodes.back();
          // Store only the live operand words. The weight page still
          // determines the eastern K extent and the seam in this view.
          const I west=std::min(count,tailPair->activation.shape[1]-first);
          if(west<=0 || west%tile || (west<count && (!tailPair->unequal || first+count!=k)))
            throw IndependentTailRetry("invalid independent activation extent");
          node.inputs[0]=concat({node.inputs[0],sliceColumns(tailPair->activation,first,west)},1);
          node.independentActivationSides=true;
          if(kernelHandoffPlan)(*kernelHandoffPlan)->setAttr(
              "ftlpu.plan.independent_activation_sides",mlir::UnitAttr::get(&context));
          if(first+count==k)tailPair->result=sliceColumns(partial,tile,width);
        }
        if (keepAcc || !first) {sum=std::move(partial); continue;}
        const std::string sumDtype=narrowFinalPageSum && first+count==k ? "bf16" : "f32";
        std::vector<Tensor> cols;
        if (paired) {
          std::vector<Tensor> rowBands;
          for (I row=0; row<m;) {
            // A read domain stays in one producer buffer. MXM can split M
            // at a different row on each reduction page.
            I rows=m-row;
            for (const Tensor *operand:{&sum,&partial}) for (I c=0;c<paired;c+=pair) {
              const auto ref=operand->refs[row*paired+c];
              const auto &shape=nodes.at(ref.node).outputs.at(ref.output).shape;
              rows=std::min(rows,shape[0]-ref.index/shape[1]);
            }
            if (rows<=0) throw std::runtime_error("empty projection partial-sum row region");
            Node merge;
            merge.name=label+".paired_sum"+(rows==m ? "" : ".row"+std::to_string(row));
            merge.pairedPageSum=true;
            if (storedWidth-width>=tile) merge.inactiveSumSide=reversed?0:1;
            merge.inputs={sliceRows(sum,row,rows),sliceRows(partial,row,rows)};
            const bool splitPairs=pageSumPlacement==PageSumPlacement::ColumnPairs ||
                                  pageSumPlacement==PageSumPlacement::WaveColumnPairs;
            const I chunk=splitPairs ? pair : paired;
            for (I c=0;c<paired;c+=chunk)
              merge.outputs.push_back(this->output(nodes.size(),c/chunk,{rows,chunk},sumDtype));
            rowBands.push_back(merge.outputs.size()==1 ? merge.outputs.front() : concat(merge.outputs,1));
            nodes.push_back(std::move(merge));
            row+=rows;
          }
          cols.push_back(rowBands.size()==1 ? std::move(rowBands.front()) : concat(rowBands));
          reversed=!reversed;
        }
        const auto each=policies.getAs<mlir::BoolAttr>("ftlpu.vxm_output_each");
        // A final BF16 sum still adds its operands in FP32. Keep the
        // two columns independent through the separate RNE frame.
        const auto rne=policies.getAs<mlir::BoolAttr>("ftlpu.vxm_rne_boundaries");
        const bool roundPair=sumDtype=="bf16" && rne && rne.getValue() &&
            target.streams().streams_per_direction==32 && target.memory().slices_per_hemisphere>=40;
        const bool nativePair=each && each.getValue() && (sumDtype=="f32" || roundPair) && !paired &&
            target.memory().hemispheres==2 && tile==target.memory().bytes_per_word &&
            fullSweep && 2*m<=target.memory().words_per_bank && blockScales;
        for (I col=paired;col<width;) {
          const bool two=nativePair && width-col>=pair;
          const I live=two ? pair:std::min(tile,width-col);
          // Preserve the K-page order for every token. Match the stripes
          // used by the bias and residual readers without padding the tail.
          if(stripedBiasedAttention && !two && m>tile) {
            std::vector<Tensor> rows;
            for(I first=0;first<m;first+=tile) {
              const I count=std::min(tile,m-first);
              auto lhs=sliceColumns(sliceRows(sum,first,count),col,live);
              auto rhs=sliceColumns(sliceRows(partial,first,count),col,live);
              const auto tag=label+".sum"+std::to_string(col)+".t"+std::to_string(first);
              const I addIndex=nodes.size();
              rows.push_back(planarBinaryResult(tag,lhs,rhs,"add",sumDtype));
              nodes.at(addIndex).projectionPageSum=true;
            }
            cols.push_back(concat(rows,0));
            col+=live;
            continue;
          }
          auto left=sliceColumns(sum,col,live),right=sliceColumns(partial,col,live);
          bool halfRows=false;
          if(pairRemainderRows && next && nativePair && !two && live>0 && live<tile &&
             col+live==width && narrowFinalPageSum && kernelHandoffPlan) {
            auto a=pageSumRows(left,tile),b=pageSumRows(right,tile);
            if(a && b) {
              left=std::move(*a);
              right=std::move(*b);
              halfRows=usedRemainderRows=true;
              if(page==1)pairedTailOnFirstSum=true;
              (*kernelHandoffPlan)->setAttr("ftlpu.plan.paired_remainder_rows",mlir::UnitAttr::get(&context));
            }
          }
          const I addIndex=nodes.size();
          auto combined=planarBinaryResult(label+".sum"+std::to_string(col),left,right,"add",sumDtype);
          if(halfRows) {
            auto rows=concat({sliceColumns(combined,0,tile),sliceColumns(combined,tile,tile)});
            combined=sliceColumns(rows,0,live);
          }
          cols.push_back(std::move(combined));
          if(two || halfRows) {
            // Each FP32 sum is private to the next add in this K chain.
            // Only elide its peer copy if the left input names both columns
            // of a single preceding sum with no other use or reordering.
            auto &add=nodes.at(addIndex);
            I reader=0;
            if(page>1) {
              const auto &lhs=add.inputs.front();
              const auto r=lhs.refs.front();
              auto &previous=nodes.at(r.node);
              if(previous.pairedColumnReader>=0 && r.output==0 && r.index==0 &&
                 previous.outputs.size()==1 && previous.outputs.front().shape==lhs.shape &&
                 previous.outputs.front().dtype=="f32" && lhs.refs.isWholeProducer(r,lhs.size())) {
                reader=previous.pairedColumnReader^1;
                previous.replicateColumns=false;
              }
            }
            if(col<reversePrefix && (reader!=1 || !two))
              throw IndependentTailRetry("alternate sum requires the opposite local accumulator");
            pairResidentColumns(add,reader,!roundPair);
            if(roundPair) {
              if(nodes.size()!=size_t(addIndex+2) || add.outputs.front().dtype!="f32" ||
                 nodes.back().outputs.front().dtype!="bf16")
                throw std::runtime_error("paired page sum requires an explicit BF16 conversion");
              pairResidentColumns(nodes.back(),reader^1,true);
            }
          }
          nodes.at(addIndex).projectionPageSum=true;
          col+=live;
        }
        sum=cols.size()==1?std::move(cols.front()):concat(cols,1);
      }
      if(shift && width!=storedWidth) {
        const auto ref=sum.refs.front();
        if(ref.node<0 || ref.index || sum.shape!=V{m,2*tile} ||
           nodes.at(ref.node).outputs.at(ref.output).shape!=sum.shape)
          throw std::runtime_error("invalid aligned pair tail");
        alignedPairTails.insert(ref.node);
      }
      bands.push_back(shift || storedWidth==width?std::move(sum):sliceColumns(sum,0,width));
    }
    if(!packedWords.empty()) {
      // Undo the permutation in SSA references only. FIFO capture can still
      // read a carry from one producer and a prefix from its successor.
      std::vector<Tensor> logical(packedWords.size());
      for(I col=0;col<n;col+=tile)
        logical.at(packedWords.at(col/tile))=
            sliceColumns(bands.at(col/band),col%band,shift?
                std::min(tile,n/2-packedWords.at(col/tile)%halfWords*tile):std::min(tile,n-col));
      return concat(logical,1);
    }
    return bands.size()==1 ? bands.front() : concat(bands,1);
  }
  if (!columnsPerPage)
    throw std::runtime_error("one projection reduction item exceeds weight page capacity");
  auto resident = quantizeActivation && input.external() ? join(input, name + ".input") : input;
  const I rowCapacity=physical.row_capacity;
  const I rowTiles=physical.row_tiles();
  const auto explicitWidths=attributes.getAs<mlir::DenseI64ArrayAttr>("planned_page_widths");
  V offsets{0};
  if (explicitWidths) {
    for (auto width:explicitWidths.asArrayRef()) {
      if (!fp8 || width<=0 || width%columnsPerItem || width>columnsPerPage || width>n-offsets.back())
        throw std::runtime_error("invalid explicit projection weight page");
      offsets.push_back(offsets.back()+width);
    }
    if (offsets.back()!=n) throw std::runtime_error("projection pages do not cover the output channels");
  }
  const I pages = explicitWidths ? I(offsets.size())-1 : (n + columnsPerPage - 1) / columnsPerPage;
  const auto enabled = [&](llvm::StringRef key) {
    auto flag = policies.getAs<mlir::BoolAttr>(key);
    return flag && flag.getValue();
  };
  const auto headPolicy = policies.getAs<mlir::BoolAttr>("ftlpu.l2_head_partition");
  // Both orders issue the same GEMMs and produce the same number of output
  // words. Row-first may retain the activation staging layout between pages.
  // Charge page-first for reading and writing that layout again, against
  // the external cycles saved by retaining the weights across row tiles.
  const I physicalN = ((n + columnsPerItem - 1) / columnsPerItem) * columnsPerItem;
  const auto loopOrder = attributes.getAs<mlir::StringAttr>("projection_loop_order");
  if (loopOrder && loopOrder.getValue() != "auto" && loopOrder.getValue() != "token_rows_first")
    throw std::runtime_error("projection_loop_order must be auto or token_rows_first");
  const bool allowReuse = allowPageFirst && (!loopOrder || loopOrder.getValue() == "auto") &&
      rowTiles > 1 && paging.overlap && resident.external() &&
      weight.external() && weight.dtype == "i8" && !quantizeActivation &&
      !enabled("ftlpu.l2_head_partition") && !enabled("ftlpu.projection_consumer_overlap") &&
      !enabled("ftlpu.projection_vector_overlap") && !enabled("ftlpu.projection_conv_overlap") &&
      !enabled("ftlpu.projection_solve_overlap");
  const auto traversal=physical.traversal(pages,allowReuse,target.external_read_transfer_cycles(k*physicalN));
  const bool pageFirst=traversal.page_first;
  if (rowTiles > 1 && weight.dtype == "i8")
    strategySelections.push_back(J{{"node",name},{"selected",pageFirst ? "weight_page_first" : "token_rows_first"},
        {"row_tiles",rowTiles},{"column_pages",pages},{"estimated_weight_cycles_saved",traversal.saved_weight_cycles},
        {"estimated_activation_staging_cycles",traversal.extra_activation_cycles}});
  std::vector<Tensor> rowInputs(rowTiles);
  std::vector<std::vector<Tensor>> rowOutputs(rowTiles);
  V families(rowTiles), weightGroups(pages);
  for (I visit=0;visit<pages*rowTiles;++visit) {
    const auto [r,page]=traversal.at(visit);
    const I first = r * rowCapacity, rowCount = std::min(rowCapacity, m - first);
    const I column = explicitWidths ? offsets[page] : page * columnsPerPage;
    auto &x = rowInputs[r];
    if (page == 0) {
      x = sliceRows(resident, first, rowCount);
      if (quantizeActivation)
        x=lowerBlockQuantizedActivation(name+".row"+std::to_string(first),x);
      families[r] = nodes.size();
    }
    if (pageFirst && r == 0) weightGroups[page] = nodes.size();
    const I width = explicitWidths ? offsets[page+1]-column : std::min(columnsPerPage,
        ((n - column + columnsPerItem - 1) / columnsPerItem) * columnsPerItem);
    const bool heads = headPolicy && headPolicy.getValue();
    const auto order=mm::ColumnOrder::select(tile,n,width,rowCount,
        heads ? pairedHeadWidth(n) : 0, heads ? decodeHeadWidth : 0);
    auto w=projectionColumns(sliceColumns(weight,column,width,true),order,false);
    Tensor result = output; result.shape = {rowCount, width};
    // A full-K page is already the last reduction. Honor the same Plan
    // decision as a paged ACC chain, never narrowing an exposed FP32 sum.
    if (narrowFinalPageSum && fc::target::NativeProjectionTiming::fits(target) &&
        blockScales && weight.dtype=="i8" && input.dtype=="bf16" &&
        !quantizeActivation && output.dtype=="f32")
      result.dtype="bf16";
    mlir::OpBuilder b(&context); auto loc = b.getUnknownLoc();
    mlir::OwningOpRef<mlir::ModuleOp> module = mlir::ModuleOp::create(loc);
    auto fn = mlir::func::FuncOp::create(loc, "projection", b.getFunctionType(
        {type(&context, x), type(&context, w)}, {type(&context, result)}));
    module->push_back(fn); b.setInsertionPointToStart(fn.addEntryBlock());
    mlir::NamedAttrList config(attributes);
    config.erase("planned_page_widths");
    config.erase("planned_bandwidth_pages");
    if (attributes.get("ftlpu.fp8_scale_parameter"))
      config.set("ftlpu.fp8_scale_first_row",b.getI64IntegerAttr(
          field(attributes,"ftlpu.fp8_scale_first_row",0)+column/32));
    config.set("m", b.getI64IntegerAttr(rowCount));
    config.set("n", b.getI64IntegerAttr(width));
    config.set("k", b.getI64IntegerAttr(k));
    // Only the cropped planar result escapes this page. A wholly padded
    // hemisphere tile has neither a producer requirement nor a consumer.
    if (scaledWeights && !order.span && n-column<=width-tile)
      config.set("graph_live_output_columns", b.getI64IntegerAttr(n-column));
    if (auto live=attributes.getAs<mlir::IntegerAttr>("graph_band_live_columns")) {
      // Paging uses the logical prefix before the optional E/W exchange.
      config.erase("graph_band_live_columns");
      config.set("graph_live_output_columns",b.getI64IntegerAttr(std::min(width,live.getInt()-column)));
    }
    if (blockScales) {
      llvm::SmallVector<float> pageScales;
      for (I block = 0; block < width / tile; ++block) {
        const I original = (column + order.logical(block * tile)) / tile;
        if (fp8) {
          for (I row=original*tile/32;row<(original+1)*tile/32;++row) {
            if (row>=n/32) pageScales.append(k/32,1.f);
            else {
              auto scales=blockScales.asArrayRef().slice(row*(k/32),k/32);
              pageScales.append(scales.begin(),scales.end());
            }
          }
          continue;
        }
        if (original >= (n+tile-1)/tile) {
          pageScales.append(k/tile,1.f);
          continue;
        }
        const auto source = blockScales.asArrayRef().slice(original * (k / tile), k / tile);
        pageScales.append(source.begin(), source.end());
      }
      if(config.get("rhs_scale_split") && (width!=n || column || order.span))
        throw std::runtime_error("split scale map cannot be reordered");
      config.set("rhs_block_scales", b.getDenseF32ArrayAttr(pageScales));
    }
    mlir::OperationState state(loc, fc::kernel::MatmulOp::getOperationName());
    state.addOperands(fn.getArguments()); state.addTypes(type(&context, result));
    state.addAttributes(config);
    auto *op = b.create(state);
    b.create<mlir::func::ReturnOp>(loc, op->getResults());
    std::string source; llvm::raw_string_ostream os(source); module->print(os);
    const auto rowName = m <= rowCapacity ? name : name + ".row" + std::to_string(first);
    auto value = add(rowName + ".page" + std::to_string(page),
        source, {x, w}, {result})[0];
    nodes.back().projectionPageFamily = families[r];
    nodes.back().bandwidthPlannedPage = bool(attributes.get("planned_bandwidth_pages"));
    if (pageFirst) nodes.back().projectionWeightGroup = weightGroups[page];
    // Existing INT8 projection barriers and overlap policy are unchanged.
    if (fp8) {
      auto acc=attributes.getAs<mlir::DictionaryAttr>("acc_reduction");
      if (!acc || field(acc,"first_k")+k==field(acc,"total_k"))
        nodes.back().function->setAttr("ftlpu.imem_drain_after", b.getUnitAttr());
    }
    if (order.span) value=projectionColumns(std::move(value),order,true);
    rowOutputs[r].push_back(sliceColumns(value, 0, std::min(width, n - column)));
    if (page + 1 == pages) x = {};
  }
  std::vector<Tensor> rows;
  for (const auto &columns : rowOutputs) rows.push_back(concat(columns, 1));
  return concat(rows);
}
