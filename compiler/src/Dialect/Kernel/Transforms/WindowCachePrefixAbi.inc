// Expose a complete attention tile in request-major order. The remaining
// time-major rows grow independently as the decoder appends the current KV.
void ftlpu::compiler::prepare_window_cache_abi(mlir::ModuleOp module, mlir::func::FuncOp fn,
                                     I tile, const fs::path &directory) {
  auto indexAttr=module->getAttrOfType<mlir::IntegerAttr>("ftlpu.window_cache_result");
  if (!indexAttr) return;
  const I index=indexAttr.getInt();
  const char *prefixAttr="ftlpu.attention_cache_prefix";
  auto ret=llvm::dyn_cast<mlir::func::ReturnOp>(fn.front().getTerminator());
  if (!ret || index<0 || index>=ret.getNumOperands())
    throw std::runtime_error("invalid Window cache return index");
  if (fn.getResultAttr(index,prefixAttr)) return;
  auto append=ret.getOperand(index).getDefiningOp<fc::kernel::UpdateRowsOp>();
  if (!append || mlir::failed(append.verify()))
    throw std::runtime_error("Window prefix ABI requires an appended cache");
  auto matrix=append.getResult().getType();
  auto added=append.getUpdate().getType();
  const I rows=matrix.getDimSize(0), width=matrix.getDimSize(1);
  const I batch=added.getDimSize(0), offset=append.getOffset();
  const I split=tile*batch, tailRows=rows-split;
  if (!matrix.hasStaticShape() || !added.hasStaticShape() || !matrix.getElementType().isBF16() ||
      batch<=0 || tile<=0 || offset!=rows-batch || rows%batch || tailRows<batch)
    throw std::runtime_error("Window prefix ABI requires a complete history tile and a batch append");
  mlir::OpBuilder b(append);
  auto loc=append.getLoc();
  auto type=[&](llvm::ArrayRef<I> dims) {return mlir::RankedTensorType::get(dims,matrix.getElementType());};
  auto op=[&](llvm::StringRef kind, mlir::ValueRange operands, mlir::Type result,
              llvm::StringRef label, llvm::ArrayRef<mlir::NamedAttribute> attrs={}) {
    mlir::OperationState s(loc,kind);
    s.addOperands(operands); s.addTypes(result); s.addAttributes(attrs);
    s.addAttribute("ftlpu.logical_name",b.getStringAttr(label));
    return b.create(s)->getResult(0);
  };
  auto reshape=[&](mlir::Value value, llvm::ArrayRef<I> dims, llvm::StringRef label) {
    return op("ftlpu.kernel.reshape",value,type(dims),label);
  };
  auto transpose=[&](mlir::Value value, llvm::ArrayRef<I> dims, llvm::StringRef label) {
    return op("ftlpu.kernel.transpose",value,type(dims),label,
              {b.getNamedAttr("permutation",b.getDenseI64ArrayAttr({1,0,2}))});
  };
  auto slice=[&](mlir::Value value, I first, I count, llvm::StringRef label) {
    return op("ftlpu.kernel.slice_rows",value,type({count,width}),label,
              {b.getNamedAttr("offset",b.getI64IntegerAttr(first))});
  };
  auto update=[&](mlir::Value base, mlir::Value patch, I first, llvm::StringRef label) {
    return op("ftlpu.kernel.update_rows",{base,patch},base.getType(),label,
              {b.getNamedAttr("offset",b.getI64IntegerAttr(first))});
  };
  mlir::Value full=append.getResult();
  auto previous=module->getAttrOfType<mlir::ArrayAttr>("ftlpu.window_cache_previous");
  if (previous) {
    const I oldTail=offset-split;
    auto paths=fn->getAttrOfType<mlir::ArrayAttr>("ftlpu.logical_inputs");
    if (!paths || paths.size()!=fn.getNumArguments() || oldTail<=0 ||
        previous.size()!=2 || !llvm::all_of(previous,[](mlir::Attribute a) {
          return llvm::isa<mlir::StringAttr>(a);
        })) throw std::runtime_error("invalid previous Window cache prefix/tail inputs");
    const unsigned arg=fn.getNumArguments();
    auto mark=b.getDictionaryAttr({b.getNamedAttr(prefixAttr,b.getUnitAttr())});
    fn.insertArgument(arg,type({batch,tile,width}),mark,loc);
    fn.insertArgument(arg+1,type({oldTail/batch,batch,width}),b.getDictionaryAttr({}),loc);
    llvm::SmallVector<mlir::Attribute> files(paths.begin(),paths.end());
    files.append(previous.begin(),previous.end());
    fn->setAttr("ftlpu.logical_inputs",b.getArrayAttr(files));
    auto prefix=transpose(fn.getArgument(arg),{tile,batch,width},"window.prefix.time_major");
    auto prefixRows=reshape(prefix,{split,width},"window.prefix.rows");
    auto saved=reshape(fn.getArgument(arg+1),{oldTail,width},"window.tail.previous");
    auto base=append.getInput();
    auto suffix=slice(base,split,tailRows,"window.tail.base");
    auto old=update(suffix,saved,0,"window.tail.retain");
    auto tail=update(old,append.getUpdate(),oldTail,"window.tail.append");
    auto low=update(base,prefixRows,0,"window.prefix.retain");
    full=update(low,tail,split,"window.join");
    append.getResult().replaceAllUsesWith(full);
    append.erase();
  }
  b.setInsertionPoint(ret);
  auto prefixRows=slice(full,0,split,"window.prefix.range");
  auto prefixTime=reshape(prefixRows,{tile,batch,width},"window.prefix.by_time");
  auto prefix=transpose(prefixTime,{batch,tile,width},"window.prefix.by_request");
  auto tail=reshape(slice(full,split,tailRows,"window.tail.range"),
                    {tailRows/batch,batch,width},"window.tail.by_time");
  llvm::SmallVector<mlir::Value> outputs;
  llvm::SmallVector<mlir::DictionaryAttr> attrs;
  for (unsigned i=0;i<ret.getNumOperands();++i) {
    auto original=b.getDictionaryAttr(fn.getResultAttrs(i));
    if (i==index) {
      mlir::NamedAttrList tags(original);
      tags.set(prefixAttr,b.getUnitAttr());
      outputs.push_back(prefix); attrs.push_back(tags.getDictionary(fn.getContext()));
      outputs.push_back(tail); attrs.push_back(b.getDictionaryAttr({}));
    } else {
      outputs.push_back(ret.getOperand(i)); attrs.push_back(original);
    }
  }
  ret->setOperands(outputs);
  llvm::SmallVector<mlir::Type> types;
  for (auto value:outputs) types.push_back(value.getType());
  fn.setType(b.getFunctionType(fn.getArgumentTypes(),types));
  fn.setAllResultAttrs(attrs);
  if (mlir::failed(mlir::verify(fn))) throw std::runtime_error("invalid Window prefix ABI rewrite");
  if (directory.empty()) return;
  fs::create_directories(directory);
  std::error_code ec;
  llvm::raw_fd_ostream out((directory/"window_prefix_abi.mlir").string(),ec);
  if (ec) throw std::runtime_error("cannot write Window prefix ABI IR: "+ec.message());
  module.print(out);
}
