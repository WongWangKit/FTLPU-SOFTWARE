// Recognise a closed, row-wise BF16 product followed by a BF16 add.
// Keep both narrow edges, including any FP32 -> BF16 cast before the
// product. There must be no extra observer of an on-column value.
bool columnAffine = false,channelAffine=false,splitAffineRows=false,pairedNormInputs=false;
bool orderedColumnAdds=false;

struct AffineColumns {
  mlir::Value data, gain, multiplier, addend;
  fc::kernel::RmsNormOp norm;
  bool cast=false, productFirst=false;
};

std::optional<AffineColumns> matchAffineColumns(mlir::func::FuncOp f) const {
#if defined(FTLPU_EXPERIMENTAL_VXM_COLUMNS) && defined(FTLPU_EXPERIMENTAL_VXM_ALL_SPECIAL) && defined(FTLPU_EXPERIMENTAL_VXM_FP32_IO)
  using Alu=fc::kernel::VectorAluOp;
  const auto &mem=target.memory();
  const I word=mem.bytes_per_word;
  if(word<=32 || target.throughput().vxm_alus!=16 || target.streams().streams_per_direction!=32 ||
     mem.words_per_bank<word || word!=target.throughput().mxm_rows || !f.getBody().hasOneBlock())
    return {};
  auto ret=llvm::dyn_cast<mlir::func::ReturnOp>(f.front().getTerminator());
  if(!ret || ret.getNumOperands()!=1)return {};
  auto add=ret.getOperand(0).getDefiningOp<Alu>();
  if(!add || add.getKind()!="add")return {};
  const auto type=add.getResult().getType();
  if(!type.hasStaticShape() || type.getRank()!=2 || !type.getElementType().isBF16() ||
     type.getDimSize(0)!=word || type.getDimSize(1)<=word)return {};
  auto binary=[&](Alu op) {
    return op && !op.getReduce() && !op.getUseImmediate() &&
        op->hasAttrOfType<mlir::UnitAttr>("ftlpu.vector_require_fp32") &&
        op.getLhs().getType()==type && op.getRhs().getType()==type &&
        op.getResult().getType()==type && op.getResult().hasOneUse();
  };
  AffineColumns a;
  a.productFirst=bool(add.getLhs().getDefiningOp<Alu>());
  auto mul=(a.productFirst?add.getLhs():add.getRhs()).getDefiningOp<Alu>();
  if(!binary(add) || !binary(mul) || mul.getKind()!="multiply")return {};
  a.addend=a.productFirst?add.getRhs():add.getLhs();
  a.data=mul.getLhs();
  a.multiplier=mul.getRhs();
  if(auto cast=mul.getRhs().getDefiningOp<Alu>()) {
    if(cast.getKind()!="cast" || !cast.getUseImmediate() || cast.getLhs()!=cast.getRhs() ||
       !cast->hasAttrOfType<mlir::UnitAttr>("ftlpu.vector_require_fp32") ||
       !cast.getResult().hasOneUse() || cast.getReduce() ||
       !cast.getLhs().getType().getElementType().isF32() ||
       cast.getLhs().getType().getShape()!=type.getShape())return {};
    a.cast=true;
    a.data=cast.getLhs();
    a.multiplier=mul.getLhs();
  } else if(auto norm=mul.getLhs().getDefiningOp<fc::kernel::RmsNormOp>()) {
    auto gain=norm.getWeight().getType();
    if(norm.getInput().getType()!=type || !norm.getResult().hasOneUse() ||
       !(gain.getElementType().isF32() || gain.getElementType().isBF16()) || gain.getRank()!=1 ||
       gain.getDimSize(0)!=type.getDimSize(1) ||
       (norm.getAxis()!=-1 && norm.getAxis()!=1) ||
       !(norm.getEpsilon().convertToFloat()>0.f))return {};
    a.norm=norm;
    a.data=norm.getInput();
    a.gain=norm.getWeight();
  }
  llvm::SmallVector<mlir::Value> args{a.data,a.multiplier,a.addend};
  if(a.norm)args.push_back(a.gain);
  if(f.getNumArguments()!=args.size() ||
     f.front().getOperations().size()!=size_t(3+(a.cast || a.norm)) ||
     !llvm::all_of(f.getArguments(),[&](auto arg){return llvm::is_contained(args,arg);}))
    return {};
  return a;
#else
  (void)f;
  return {};
#endif
}

Tensor lowerAffineColumns(const std::string &name,mlir::func::FuncOp fn,
                          const std::vector<Tensor> &args) {
  auto match=matchAffineColumns(fn);
  if(!match)throw std::runtime_error("invalid affine column region");
  auto &a=*match;
  auto get=[&](mlir::Value v)->const Tensor& {
    return args.at(llvm::cast<mlir::BlockArgument>(v).getArgNumber());
  };
  const I word=target.memory().bytes_per_word, width=get(a.data).shape[1];
  // The physical tail may have padding. Never include those lanes in
  // the norm denominator, the reduction or the public output.
  if(channelAffine && a.norm)
    return residentRowNorm(name+".norm",get(a.data),get(a.gain),
        a.norm.getEpsilon().convertToFloat(),&get(a.multiplier),&get(a.addend),a.productFirst);
  auto input=a.norm?residentRowNorm(name+".norm",get(a.data),get(a.gain),
                                       a.norm.getEpsilon().convertToFloat()):get(a.data);
  std::vector<Tensor> result;
  for(I c=0;c<width;c+=word) {
    const I rows=splitAffineRows?word/4:word;
    std::vector<Tensor> bands;
    for(I row=0;row<word;row+=rows) {
      auto tile=name+".affine"+std::to_string(c)+(splitAffineRows?".r"+std::to_string(row):"");
      const auto block=[&](const Tensor &v) {
        return sliceColumns(splitAffineRows?sliceRows(v,row,rows):v,c,word,true);
      };
      auto y=columnProducts(tile,{block(input),block(get(a.multiplier)),block(get(a.addend))},
                            true,a.cast,a.productFirst);
      bands.push_back(sliceColumns(y,0,std::min(word,width-c)));
    }
    result.push_back(splitAffineRows?concat(bands,0):bands.front());
  }
  return concat(result,1);
}
