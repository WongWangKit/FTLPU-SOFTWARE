// An independent token row can run all the way through a gated MLP before the
// next stripe starts. Keep the full logical IR; specialize only the child
// kernels passed to the existing projection, bias, norm, and vector lowerers.
// inner is the number of consecutive elements of one token within an outer
// group, so [M,2,I] and [2,M,I] have inner=2I and I respectively.
struct TokenRowView {
  I inner = 0;
  std::optional<size_t> axis(llvm::ArrayRef<I> shape,I rows) const {
    I suffix=1;
    for (size_t i=shape.size(); i>0; --i) {
      if (inner>=suffix && inner%suffix==0 &&
          shape[i-1]%(rows*(inner/suffix))==0) return i-1;
      suffix*=shape[i-1];
    }
    return std::nullopt;
  }
  V stripe(llvm::ArrayRef<I> shape,I rows,I count) const {
    V result(shape.begin(),shape.end());
    if(inner) {
      const auto i=axis(shape,rows).value();
      result[i]=result[i]/rows*count;
    }
    return result;
  }
};

struct TokenRowKernel {
  mlir::OwningOpRef<mlir::ModuleOp> module;
  std::vector<TokenRowView> args;
  TokenRowView result;
};

static std::optional<Key> directEdge(const J &edge) {
  if(auto c=edge.getInteger("constant")) return Key{-1,*c};
  if(auto n=edge.getInteger("node")) return Key{*n,edge.getInteger("output").value_or(0)};
  return std::nullopt;
}

static std::optional<TokenRowView> inferTokenRow(mlir::Operation *op,
    llvm::ArrayRef<TokenRowView> inputs,I m) {
  if(op->getNumResults()!=1 || inputs.empty() || inputs.size()!=op->getNumOperands()) return {};
  const auto shape=[&](mlir::Value v){return llvm::cast<mlir::RankedTensorType>(v.getType()).getShape();};
  const auto out=shape(op->getResult(0));
  if(auto cv=llvm::dyn_cast<fc::kernel::ReshapeOp>(op)) {
    if(inputs[0].inner && inputs[0].axis(out,m)) return inputs[0];
    return {};
  }
  if(auto tr=llvm::dyn_cast<fc::kernel::TransposeOp>(op)) {
    const auto in=shape(tr->getOperand(0));
    auto axis=inputs[0].axis(in,m);
    if(!axis || in[*axis]!=m) return {};
    const auto perm=tr.getPermutation();
    auto pos=llvm::find(perm,I(*axis));
    if(pos==perm.end()) return {};
    return TokenRowView{std::accumulate(out.begin()+std::distance(perm.begin(),pos)+1,
                                        out.end(),I(1),std::multiplies<I>())};
  }
  if(llvm::isa<fc::kernel::SliceRowsOp>(op)) {
    auto axis=inputs[0].axis(shape(op->getOperand(0)),m);
    if(axis && *axis!=0 && inputs[0].axis(out,m)) return inputs[0];
    return {};
  }
  if(out.size()!=2 || out[0]!=m) return {};
  if(auto mm=llvm::dyn_cast<fc::kernel::MatmulOp>(op)) {
    if(mm.getM()!=m || !mm.getRhs().getType().getElementType().isInteger(8) ||
       !mm.getLhs().getType().getElementType().isBF16() || inputs.size()!=2 ||
       inputs[0].inner!=I(mm.getK()) || inputs[1].inner) return {};
    return TokenRowView{out[1]};
  }
  if(auto norm=llvm::dyn_cast<fc::kernel::RmsNormOp>(op)) {
    if(norm.getAxis()!=-1 && norm.getAxis()!=1) return {};
  } else if(auto vector=llvm::dyn_cast<fc::kernel::VectorAluOp>(op)) {
    auto kind=vector.getKind();
    if(vector.getReduce() || !(kind=="cast" || kind=="silu" || kind=="add" || kind=="multiply")) return {};
  } else if(!llvm::isa<fc::kernel::BiasAddOp>(op)) return {};
  bool hasRows=false;
  for(auto [v,r]:llvm::zip(op->getOperands(),inputs)) {
    auto in=shape(v);
    if(r.inner) {
      if(in!=out || r.inner!=out[1]) return {};
      hasRows=true;
    } else if(!((in.size()==1 || (in.size()==2 && in[0]==1)) && in.back()==out[1])) return {};
  }
  if(hasRows) return TokenRowView{out[1]};
  return {};
}

static size_t lowerTokenRowRegion(Planner &planner,const llvm::json::Array &nodes,size_t start,
    const llvm::json::Array &finals,const std::vector<Tensor> &constants,
    std::vector<std::vector<Tensor>> &outputs) {
  const auto &front=*nodes[start].getAsObject();
  if(!front.getString("kernel")->contains("ftlpu.kernel.rms_norm")) return 0;
  const auto &boundary=*(*front.getArray("inputs"))[0].getAsObject();
  const auto boundaryKey=directEdge(boundary);
  const V hidden=ints(*boundary.getArray("shape"));
  if(!boundaryKey || hidden.size()!=2 || hidden[0]<=1 || hidden[1]<=0) return 0;
  const I m=hidden[0],width=hidden[1],tile=planner.target.throughput().mxm_rows;
  const I bankRows=planner.target.memory().words_per_bank;
  std::vector<TokenRowKernel> stages;
  size_t residualEnd=0;
  I expansion=0;
  bool gated=false,product=false,down=false,residual=false;
  for(size_t i=start;i<nodes.size();++i) {
    const auto &node=*nodes[i].getAsObject();
    auto module=mlir::parseSourceString<mlir::ModuleOp>(*node.getString("kernel"),&planner.context);
    if(!module) return 0;
    auto fn=*module->getOps<mlir::func::FuncOp>().begin();
    if(fn.front().getOperations().size()!=2 || fn.getNumResults()!=1) break;
    auto *op=&fn.front().front();
    std::vector<TokenRowView> argViews;
    bool usesBoundary=false;
    for(const auto &v:*node.getArray("inputs")) {
      const auto key=directEdge(*v.getAsObject());
      if(!key) break;
      if(key==boundaryKey) { argViews.push_back({width});usesBoundary=true; }
      else if(key->first==-1) argViews.push_back({});
      else if(key->first>=I(start) && key->first<I(i) && key->second==0)
        argViews.push_back(stages[key->first-start].result);
      else break;
    }
    if(argViews.size()!=fn.getNumArguments()) break;
    std::vector<TokenRowView> operandViews;
    for(auto v:op->getOperands()) {
      auto arg=llvm::dyn_cast<mlir::BlockArgument>(v);
      if(!arg) break;
      operandViews.push_back(argViews[arg.getArgNumber()]);
    }
    auto out=inferTokenRow(op,operandViews,m);
    if(!out) break;
    if(auto mm=llvm::dyn_cast<fc::kernel::MatmulOp>(op)) {
      if(!expansion && mm.getK()==width && I(mm.getN())>width) {
        expansion=mm.getN();
        if(m*((expansion+2*tile-1)/(2*tile))<=bankRows) return 0;
      } else if(expansion && gated && product && 2*I(mm.getK())==expansion && I(mm.getN())==width && !down)
        down=true;
      else break;
    }
    auto vector=llvm::dyn_cast<fc::kernel::VectorAluOp>(op);
    if(residual && (!vector || vector.getKind()!="cast" || !vector.getUseImmediate())) break;
    if(vector) {
      gated |= expansion && !down && vector.getKind()=="silu";
      product |= gated && !down && vector.getKind()=="multiply" && !vector.getUseImmediate();
      residual |= down && usesBoundary && vector.getKind()=="add" && !vector.getUseImmediate();
    }
    stages.push_back({std::move(module),std::move(argViews),*out});
    if(residual) residualEnd=i+1;
  }
  if(!residualEnd) return 0;
  stages.resize(residualEnd-start);
  auto leaks=[&](const llvm::json::Value &value) {
    const auto &v=*value.getAsObject();
    auto internal=[&](const J &edge) {
      return edge.getInteger("node").value_or(-1)>=I(start) &&
             edge.getInteger("node").value_or(-1)<I(residualEnd-1);
    };
    if(internal(v))return true;
    if(auto parts=v.getArray("segments"))for(const auto &p:*parts)
      if(internal(*p.getAsObject()))return true;
    return false;
  };
  for(size_t i=residualEnd;i<nodes.size();++i)
    if(llvm::any_of(*nodes[i].getAsObject()->getArray("inputs"),leaks))return 0;
  if(llvm::any_of(finals,leaks))return 0;
  const I rowsPerStripe=std::max<I>(1,std::min(tile,bankRows/((expansion+2*tile-1)/(2*tile))));
  auto input=descriptor(boundary,constants,outputs);
  std::vector<Tensor> stripes;
  for(I first=0;first<m;first+=rowsPerStripe) {
    const I count=std::min(rowsPerStripe,m-first);
    auto rowInput=sliceRows(input,first,count);
    std::vector<Tensor> computed;
    for(auto [index,stage]:llvm::enumerate(stages)) {
      const auto &node=*nodes[start+index].getAsObject();
      auto copy=mlir::OwningOpRef<mlir::ModuleOp>(stage.module->clone());
      auto fn=*copy->getOps<mlir::func::FuncOp>().begin();
      auto *op=&fn.front().front();
      llvm::SmallVector<mlir::Type> argTypes;
      std::vector<Tensor> args;
      for(auto [j,edge]:llvm::enumerate(*node.getArray("inputs"))) {
        const auto &d=*edge.getAsObject();
        auto key=*directEdge(d);
        args.push_back(key==*boundaryKey ? rowInput : key.first==-1 ? constants.at(key.second)
                                                        : computed.at(key.first-start));
        auto old=llvm::cast<mlir::RankedTensorType>(fn.getArgument(j).getType());
        auto dims=stage.args[j].stripe(old.getShape(),m,count);
        argTypes.push_back(mlir::RankedTensorType::get(dims,old.getElementType()));
        fn.getArgument(j).setType(argTypes.back());
        args.back().shape=std::move(dims);
      }
      Tensor output;
      const auto &d=*(*node.getArray("outputs"))[0].getAsObject();
      output.shape=stage.result.stripe(ints(*d.getArray("shape")),m,count);
      output.dtype=d.getString("dtype")->str();
      auto resultTy=type(&planner.context,output);
      op->getResult(0).setType(resultTy);
      fn.setFunctionType(mlir::FunctionType::get(&planner.context,argTypes,{resultTy}));
      if(auto mm=llvm::dyn_cast<fc::kernel::MatmulOp>(op)) {
        mlir::Builder b(&planner.context);
        mm.setM(count);
        op->setAttr("graph_full_projection_rows",b.getI64IntegerAttr(m));
        if(!first) op->setAttr("graph_full_projection_name",b.getStringAttr(*node.getString("name")));
      }
      std::string kernel;
      llvm::raw_string_ostream os(kernel);
      copy->print(os);os.flush();
      const auto name=node.getString("name")->str()+".mstripe"+std::to_string(first);
      computed.push_back(planner.lower(J{{"name",name},{"kernel",std::move(kernel)}},
                                        std::move(args),{output}).front());
    }
    stripes.push_back(std::move(computed.back()));
  }
  outputs.resize(residualEnd);
  outputs.back()={concat(stripes)};
  planner.strategySelections.push_back(J{{"node",front.getString("name")->str()},
      {"selected","gated_ffn_token_stripes"},{"tokens",m},{"tokens_per_stripe",rowsPerStripe},
      {"stripes",I(stripes.size())}});
  return stages.size();
}
