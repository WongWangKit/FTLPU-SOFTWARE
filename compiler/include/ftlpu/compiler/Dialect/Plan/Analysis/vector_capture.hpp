#pragma once

#include "ftlpu/compiler/Dialect/Kernel/IR/kernel_dialect.hpp"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringSwitch.h"

namespace ftlpu::compiler::plan {

// Reducing rows preserves every channel in the word. A reduction across
// channels has a different, scalar-broadcast result ABI.
inline bool reducesRowsToFp32Words(kernel::VectorAluOp op, int64_t lanes) {
  if (!op.getReduce() || lanes <= 0) return false;
  auto axis = op->getAttrOfType<mlir::IntegerAttr>("reduction_axis");
  auto input = op.getLhs().getType(), result = op.getResult().getType();
  return axis && axis.getInt() == 0 && input.getRank() == 2 && result.getRank() == 2 &&
      input.getDimSize(0) > 0 && input.getDimSize(1) > 0 &&
      // A short final query tile still drains one physical four-plane word.
      (input.getDimSize(1) <= lanes || input.getDimSize(1) % lanes == 0) &&
      result.getDimSize(0) == 1 && result.getDimSize(1) == input.getDimSize(1) && result.getElementType().isF32();
}

inline bool hasPlanarArithmeticContract(kernel::VectorAluOp op) {
  auto fn=op->getParentOfType<mlir::func::FuncOp>();
  return fn && fn->hasAttr("ftlpu.vector_bf16_spill");
}
inline bool isPlanarArithmeticType(mlir::RankedTensorType type) {
  return type.getRank()==2 && type.getDimSize(0)>0 && type.getDimSize(1)>0 &&
      (type.getElementType().isF32() || type.getElementType().isBF16());
}
inline bool usesFixedPointwisePorts(mlir::func::FuncOp function, bool pairedPorts) {
  auto spill = function->getAttrOfType<mlir::BoolAttr>("ftlpu.vector_bf16_spill");
  if (!pairedPorts || (spill && spill.getValue())) return false;
  return llvm::all_of(function.front(), [](mlir::Operation &op) {
    auto alu = llvm::dyn_cast<kernel::VectorAluOp>(op);
    if (!alu) return llvm::isa<mlir::func::ReturnOp>(op);
    auto kind = alu.getKind();
    return !alu.getReduce() && kind!="cumsum_rows" && kind!="causal_exp_difference" &&
        kind!="weighted_gram" && kind!="cross_gram" && kind!="unit_lower_solve" &&
        kind!="unit_lower_solve_blocked" && kind!="head_scale" && kind!="unit_lower_inverse" &&
        kind!="head_matmul" && kind!="head_last_row_scale_transpose" && kind!="head_cross_product";
  });
}

// These elementwise results carry complete words and retain their declared
// precision on the paired ports, including a BF16 spill at the final stage.
inline bool hasChannelWordResult(kernel::VectorAluOp op, int64_t lanes) {
  if (!op || op.getReduce() || lanes<=0) return false;
  auto function=op->getParentOfType<mlir::func::FuncOp>();
  auto result=op.getResult().getType();
  if (!function || !isPlanarArithmeticType(result) || result.getDimSize(1)%lanes ||
      !(function->hasAttr("ftlpu.vector_fixed_ports") || hasPlanarArithmeticContract(op))) return false;
  return llvm::StringSwitch<bool>(op.getKind())
      .Case("multiply",true).Case("add",true).Case("subtract",true).Case("min",true).Case("max",true)
      .Case("bypass",true).Case("reciprocal",true).Case("sigmoid",true).Case("exp",true).Default(false);
}

// A same-shape operand or a row reused across tokens preserves channel
// order. Each short FP32 result row drains one padded word.
inline bool writesShortFp32ChannelRow(kernel::VectorAluOp op, int64_t lanes) {
  if (!op || op.getReduce() || !hasPlanarArithmeticContract(op) ||
      (op.getKind()!="multiply" && op.getKind()!="add")) return false;
  auto out=op.getResult().getType(), rhs=op.getRhs().getType();
  return isPlanarArithmeticType(out) && out.getElementType().isF32() &&
      out.getDimSize(1)<lanes && op.getLhs().getType().getShape()==out.getShape() &&
      isPlanarArithmeticType(rhs) && rhs.getDimSize(1)==out.getDimSize(1) &&
      (rhs.getDimSize(0)==1 || rhs.getDimSize(0)==out.getDimSize(0));
}

// A matrix word stays packed when only its per-row FP32 coefficient broadcasts.
inline bool isPackedRowProduct(mlir::func::FuncOp function, int64_t lanes) {
  if (!function || function.front().getOperations().size()!=2 || lanes<=0) return false;
  auto op=llvm::dyn_cast<kernel::VectorAluOp>(function.front().front());
  if (!op || op.getKind()!="multiply" || op.getUseImmediate() || op.getReduce()) return false;
  auto lhs=op.getLhs().getType(), rhs=op.getRhs().getType(), out=op.getResult().getType();
  return isPlanarArithmeticType(lhs) && isPlanarArithmeticType(rhs) && isPlanarArithmeticType(out) &&
      lhs.getElementType().isF32() && rhs.getElementType().isF32() &&
      lhs.getShape()==out.getShape() && lhs.getDimSize(0)==rhs.getDimSize(0) &&
      rhs.getDimSize(1)==1 && lhs.getDimSize(1)%lanes==0;
}
inline bool matchScaleAdd(kernel::VectorAluOp mul,kernel::VectorAluOp add) {
  if(!mul || !add || mul.getKind()!="multiply" || mul.getUseImmediate() || mul.getReduce() ||
      add.getKind()!="add" || add.getUseImmediate() || add.getReduce() ||
      add.getLhs()!=mul.getResult() || !mul.getResult().hasOneUse() ||
      !mul.getResult().getType().getElementType().isF32() || !hasPlanarArithmeticContract(mul))return false;
  const auto x=mul.getLhs().getType(),c=mul.getRhs().getType(),s=add.getRhs().getType();
  return isPlanarArithmeticType(x) && isPlanarArithmeticType(c) && isPlanarArithmeticType(s) &&
      isPlanarArithmeticType(add.getResult().getType()) && x.getDimSize(1)%32==0 &&
      c.getShape()==llvm::ArrayRef<int64_t>({1,x.getDimSize(1)}) &&
      s.getDimSize(1)==x.getDimSize(1) && (s.getDimSize(0)==1 || s.getDimSize(0)==x.getDimSize(0)) &&
      !(x.getElementType().isF32() && !s.getElementType().isF32());
}
inline bool matchAddScale(kernel::VectorAluOp add,kernel::VectorAluOp mul) {
  if(!add || !mul || add.getKind()!="add" || add.getUseImmediate() || add.getReduce() ||
      mul.getKind()!="multiply" || mul.getUseImmediate() || mul.getReduce() ||
      mul.getLhs()!=add.getResult() || !add.getResult().hasOneUse() ||
      !add.getResult().getType().getElementType().isF32() || !hasPlanarArithmeticContract(add))return false;
  const auto x=add.getLhs().getType(),y=add.getRhs().getType(),c=mul.getRhs().getType();
  return isPlanarArithmeticType(x) && isPlanarArithmeticType(y) && isPlanarArithmeticType(c) &&
      isPlanarArithmeticType(mul.getResult().getType()) && x.getDimSize(1)%32==0 && y.getShape()==x.getShape() &&
      c.getShape()==llvm::ArrayRef<int64_t>({1,x.getDimSize(1)}) &&
      !(x.getElementType().isF32() && !y.getElementType().isF32());
}

struct PointwiseFoldPlan {
  llvm::SmallVector<int64_t> columns;
  llvm::SmallVector<mlir::Value> inputs;
};
inline PointwiseFoldPlan matchPointwiseFold(llvm::ArrayRef<kernel::VectorAluOp> ops) {
  PointwiseFoldPlan plan;
  auto head=ops.front();const auto ty=head.getLhs().getType();
  if((head.getKind()!="add" && head.getKind()!="max") || head.getUseImmediate() || head.getReduce() ||
      !hasPlanarArithmeticContract(head) || !isPlanarArithmeticType(ty) ||
      !ty.getElementType().isF32() || ty!=head.getRhs().getType() ||
      ty.getDimSize(0)>32 || ty.getDimSize(1)%32)return plan;
  plan.columns={0};plan.inputs={head.getLhs(),head.getRhs()};
  size_t i=1;
  for(;i<ops.size() && plan.inputs.size()<4;++i) {
    auto next=ops[i],prior=ops[i-1];
    if(next.getKind()!=head.getKind() || next.getUseImmediate() || next.getReduce() ||
        next.getLhs()!=prior.getResult() || !prior.getResult().hasOneUse() ||
        next.getRhs().getType()!=ty || next.getRhs().getDefiningOp<kernel::VectorAluOp>())break;
    plan.columns.push_back(plan.inputs.size()==2?1:3);plan.inputs.push_back(next.getRhs());
  }
  if(plan.inputs.size()<3)return {};
  for(;i<ops.size();++i) {
    auto next=ops[i],prior=ops[i-1];
    if(!next.getUseImmediate() || next.getReduce() || next.getLhs()!=prior.getResult() ||
        !llvm::all_of(prior.getResult().getUsers(),[&](auto *user){return user==next.getOperation();}) ||
        !prior.getResult().getType().getElementType().isF32())break;
    auto k=next.getKind();
    if(k!="add" && k!="multiply" && k!="reciprocal" && k!="rsqrt")break;
    int64_t col=plan.columns.back()+1;
    if(k=="reciprocal" || k=="rsqrt")while(col%4!=3)++col;
    if(col>=8)break;
    plan.columns.push_back(col);
  }
  return plan;
}


inline mlir::ArrayAttr vectorCaptureArguments(mlir::func::FuncOp function,
                                              llvm::ArrayRef<kernel::VectorAluOp> ops) {
    if (ops.empty()) return {};
    // Capture phases finish before the binary stream starts. Their sources
    // may share MEM queues with ordinary data reads without simultaneous use.
    llvm::SmallVector<mlir::Attribute> captured;
    const auto captureArgument=[&](mlir::Value value) {
        if(auto arg=llvm::dyn_cast<mlir::BlockArgument>(value))
            captured.push_back(mlir::IntegerAttr::get(mlir::IntegerType::get(function.getContext(),64),arg.getArgNumber()));
    };
    if (ops.size()==2) {
        auto first=ops.front(),second=ops.back();
        if (matchScaleAdd(first,second) && first.getRhs()!=first.getLhs() && first.getRhs()!=second.getRhs())
            captureArgument(first.getRhs());
        if (matchAddScale(first,second) && second.getRhs()!=first.getLhs() && second.getRhs()!=first.getRhs())
            captureArgument(second.getRhs());
    }
    if(auto fold=matchPointwiseFold(ops);fold.columns.size()==ops.size())
        for(size_t i=2;i<fold.inputs.size();++i)
            if(fold.inputs[i]!=fold.inputs[0] && fold.inputs[i]!=fold.inputs[1])captureArgument(fold.inputs[i]);
    return mlir::ArrayAttr::get(function.getContext(),captured);
}

inline void recordVectorCaptureArguments(mlir::func::FuncOp function,
                                         llvm::ArrayRef<kernel::VectorAluOp> ops) {
    auto captured=vectorCaptureArguments(function,ops);
    if (captured && !captured.empty())
        function->setAttr("ftlpu.vector_capture_arguments",captured);
    else
        function->removeAttr("ftlpu.vector_capture_arguments");
}

} // namespace ftlpu::compiler::plan
