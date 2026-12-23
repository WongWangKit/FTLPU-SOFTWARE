// The symbolic port planner and the FU emitter use the same chain matches.
using plan::hasPlanarArithmeticContract;
using plan::isPlanarArithmeticType;
using plan::matchScaleAdd;
using plan::matchAddScale;
using plan::matchPointwiseFold;

template<class Op> bool matchSquareSum(Op square,Op sum) {
  if(!square || !sum || square.getKind()!="multiply" || square.getUseImmediate() || square.getReduce() ||
      square.getLhs()!=square.getRhs() || !reduceAlongRows(sum) ||
      !llvm::all_of(square.getResult().getUsers(),[&](auto *user){return user==sum.getOperation();}) ||
      sum.getLhs()!=square.getResult() || sum.getKind()!="multiply" || !sum.getUseImmediate() ||
      sum.getImmediate().convertToFloat()!=1.f || !square->template getParentOfType<mlir::func::FuncOp>()->hasAttr("ftlpu.vector_bf16_spill") ||
      !isPlanarArithmeticType(square.getLhs().getType()) || square.getLhs().getType().getDimSize(1)%32)return false;
  const auto kind=sum->template getAttrOfType<mlir::StringAttr>("reduction_kind");
  return kind && kind.getValue()=="add" && square.getResult().getType().getElementType().isF32() &&
      sum.getResult().getType().getElementType().isF32();
}

bool matchProductSum(kernel::VectorAluOp product,kernel::VectorAluOp sum) {
  if(!product || !sum || product.getKind()!="multiply" || product.getUseImmediate() || product.getReduce() ||
      product.getLhs()==product.getRhs() || !hasPlanarArithmeticContract(product) ||
      !reduceAlongRows(sum) || sum.getLhs()!=product.getResult() || sum.getRhs()!=product.getResult() ||
      sum.getKind()!="multiply" || !sum.getUseImmediate() || sum.getImmediate().convertToFloat()!=1.f ||
      !llvm::all_of(product.getResult().getUsers(),[&](auto *user){return user==sum.getOperation();}))return false;
  const auto a=product.getLhs().getType(),b=product.getRhs().getType();
  const auto kind=sum->getAttrOfType<mlir::StringAttr>("reduction_kind");
  return isPlanarArithmeticType(a) && isPlanarArithmeticType(b) && a.getShape()==b.getShape() &&
      a.getDimSize(1)%32==0 && !(a.getElementType().isF32() && !b.getElementType().isF32()) &&
      product.getResult().getType().getElementType().isF32() &&
      sum.getResult().getType().getElementType().isF32() && kind && kind.getValue()=="add";
}
