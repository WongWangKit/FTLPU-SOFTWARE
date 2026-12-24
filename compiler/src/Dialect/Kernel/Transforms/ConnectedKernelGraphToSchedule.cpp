#include "ftlpu/compiler/Dialect/Kernel/IR/kernel_dialect.hpp"
#include "ftlpu/compiler/Transforms/passes.hpp"
#include "ftlpu/compiler/Transforms/logical_kernel_graph.hpp"
#include "BlockFp8ActivationLowering.hpp"
#include "ftlpu/compiler/Support/rsqrt_bands.hpp"
#include "llvm/Support/raw_ostream.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/STLExtras.h"

#include <cmath>
#include <stdexcept>

namespace ftlpu::compiler {
// A positive epsilon after a scaled sum of squares proves the minimum
// input to this lookup. The port converts to FP16 and flushes subnormals.
static float normLookupMinimum(kernel::VectorAluOp op) {
    if (op.getKind() != "rsqrt" || op.getReduce() || !op.getResult().getType().getElementType().isF32()) return 0;
    auto offset = op.getLhs().getDefiningOp<kernel::VectorAluOp>();
    if (!offset || offset.getKind() != "add" || !offset.getUseImmediate() || offset.getReduce() ||
        !offset.getResult().getType().getElementType().isF32()) return 0;
    const auto epsilon = offset.getImmediate().convertToFloat();
    if (!(epsilon > 0) || !std::isfinite(epsilon)) return 0;
    auto scale = offset.getLhs().getDefiningOp<kernel::VectorAluOp>();
    if (!scale || scale.getKind() != "multiply" || !scale.getUseImmediate() || scale.getReduce() ||
        !scale.getResult().getType().getElementType().isF32()) return 0;
    const auto factor = scale.getImmediate().convertToFloat();
    if (!(factor > 0) || !std::isfinite(factor)) return 0;
    auto square = scale.getLhs().getDefiningOp<kernel::VectorAluOp>();
    if (!square || !square.getReduce() || square.getKind() != "multiply" || square.getUseImmediate() ||
        square.getLhs() != square.getRhs() || square->hasAttr("reduction_kind")) return 0;
    return epsilon;
}

mlir::LogicalResult expand_kernel_vector_semantics(mlir::func::FuncOp function) {
    // Expand mathematical unary operators before storage planning. Importers
    // supply sigmoid/softplus semantics, never a hardware approximation or
    // instruction sequence. Every generated value is executed by VXM.
    llvm::SmallVector<kernel::VectorAluOp> semantic;
    function.walk([&](kernel::VectorAluOp op) {
        if (op.getKind() == "sigmoid" || op.getKind() == "softplus" || op.getKind() == "sqrtsoftplus" ||
            normLookupMinimum(op) > 0)
            semantic.push_back(op);
    });
    mlir::IRRewriter expansion(function.getContext());
    for (auto op : semantic) {
        if (op->hasAttr("ftlpu.vector_result_placement"))
            return op.emitError("semantic vector operations must expand before memory planning");
        expansion.setInsertionPoint(op);
        const auto alu = [&](llvm::StringRef kind, mlir::Value lhs,
                             mlir::Value rhs = {}, float immediate = 0.0f) {
            mlir::OperationState state(op.getLoc(), kernel::VectorAluOp::getOperationName());
            state.addOperands({lhs, rhs ? rhs : lhs});
            state.addTypes(op.getResult().getType());
            state.addAttributes({
                expansion.getNamedAttr("kind", expansion.getStringAttr(kind)),
                expansion.getNamedAttr("use_immediate", expansion.getBoolAttr(!rhs)),
                expansion.getNamedAttr("immediate", expansion.getF32FloatAttr(immediate)),
                expansion.getNamedAttr("reduce", expansion.getBoolAttr(false)),
            });
            return expansion.create(state)->getResult(0);
        };
        auto x = op.getLhs();
        mlir::Value result;
        if (op.getKind() == "rsqrt") {
            for (const auto &band : rsqrtBands(normLookupMinimum(op))) {
                auto y = alu("max", x, {}, band.minimum());
                y = alu("multiply", y, {}, band.scale());
                if (band.exponent > 126) y = alu("multiply", y, {}, band.extraScale());
                auto estimate = alu("multiply", alu("rsqrt", y), {}, band.correction());
                result = result ? alu("max", result, estimate) : estimate;
            }
        } else if (op.getKind() == "sqrtsoftplus") {
            // Evaluate exp(-|x|) with FP32 multiplies. Range reduction keeps
            // the Taylor argument in [-1/2,0]; below exp(-64) even its square
            // root is < 1.3e-14. This avoids FP16 LUT rounding near Top-K ties.
            const auto unary = [&](llvm::StringRef kind, mlir::Value a, float imm=0.f) {
                return alu(kind,a,{},imm);
            };
            auto negAbs = unary("negate",alu("max",x,unary("negate",x)));
            auto z = unary("multiply",unary("max",negAbs,-64.f),1.f/128);
            auto exponential = unary("add",unary("multiply",z,1.f/40320),1.f/5040);
            for (float c : {1.f/720,1.f/120,1.f/24,1.f/6,0.5f,1.f,1.f})
                exponential = unary("add",alu("multiply",exponential,z),c);
            for (int i=0;i<6;++i) exponential=alu("multiply",exponential,exponential);
            auto halfExp=exponential;
            exponential=alu("multiply",exponential,exponential);
            auto denominator=unary("add",exponential,2.f);
            auto inv=unary("reciprocal",denominator);
            inv=alu("multiply",inv,unary("add",unary("negate",alu("multiply",denominator,inv)),2.f));
            auto t=alu("multiply",exponential,inv);
            auto square=alu("multiply",t,t);
            auto p=unary("add",unary("multiply",square,1.f/11),1.f/9);
            for (float c : {1.f/7,1.f/5,1.f/3,1.f}) p=unary("add",alu("multiply",p,square),c);
            auto s=alu("add",unary("max",x),unary("multiply",alu("multiply",t,p),2.f));
            // For small s, sqrt(log1p(t)) differs from sqrt(t) by O(t^1.5).
            // Use that tail below the FP16 normal range of the rsqrt seed.
            constexpr float floor=1.f/16384;
            auto seed=unary("rsqrt",unary("max",s,floor));
            auto root=alu("multiply",s,seed);
            result=alu("multiply",root,unary("add",unary("multiply",alu("multiply",root,seed),-0.5f),1.5f));
            auto tail=unary("negate",unary("max",unary("negate",halfExp),-1.f/128));
            result=alu("max",result,tail);
        } else if (op.getKind() == "sigmoid") {
            auto neg = alu("negate", x);
            auto exponential = alu("exp", neg);
            result = alu("reciprocal", alu("add", exponential, {}, 1.0f));
        } else if (auto policy = function->getParentOfType<mlir::ModuleOp>()->getAttrOfType<mlir::BoolAttr>("ftlpu.vector_log_softplus");
                   policy && policy.getValue()) {
            // Split t=exp(-abs(x)) at an exactly representable boundary.
            // Log sees >=1+1/16, avoiding FP16 cancellation around 1.
            // Its baseline is subtracted inside the chain before BF16 spill.
            // Below the boundary use u-u^2/2+u^3/3 (absolute error <4e-6).
            constexpr float boundary = 0.0625f;
            // Commutative max keeps negate -> max(previous, Original) in
            // one chain. No opposite-side spill/mirror is needed for abs(x).
            auto absolute = alu("max", alu("negate", x), x);
            auto exponential = alu("exp", alu("negate", absolute));
            auto upper = alu("max", exponential, {}, boundary);
            auto logarithm = alu("log", alu("add", upper, {}, 1.0f));
            // The standard runtime LUT stores its baseline in FP16. Match
            // that coefficient exactly so the clamped branch produces zero.
            llvm::APFloat baseline(std::log1p(boundary));
            bool losesInfo = false;
            baseline.convert(llvm::APFloat::IEEEhalf(), llvm::APFloat::rmNearestTiesToEven, &losesInfo);
            auto large = alu("subtract", logarithm, {}, baseline.convertToFloat());
            // p(t)=t-t^2/2+t^3/3 is monotone on [0,1], hence
            // p(min(t,a))=min(p(t),p(a)). Clamp after the polynomial:
            // every multiply can reuse the chain's Original=t, eliminating
            // the clamped-t spill and keeping both branch outputs on the
            // same token hemisphere. C7 performs the final negate/output.
            float limit=boundary*(1.0f/3.0f);
            limit=(limit-0.5f)*boundary;
            limit=(limit+1.0f)*boundary;
            auto polynomial = alu("add", alu("multiply", exponential, {}, 1.0f/3), {}, -0.5f);
            polynomial = alu("add", alu("multiply", polynomial, exponential), {}, 1.0f);
            polynomial = alu("multiply", polynomial, exponential);
            auto small = alu("negate", alu("max", alu("negate", polynomial), {}, -limit));
            auto correction = alu("add", large, small);
            result = alu("add", alu("max", x), correction);
        } else {
            // softplus(x) = max(x,0) + 2*atanh(t),
            // t = exp(-abs(x))/(2+exp(-abs(x))) in [0,1/3].
            // Six odd Taylor terms bound truncation error below 1.1e-7;
            // exp never sees a positive input, including for large logits.
            auto absolute = alu("max", x, alu("negate", x));
            auto exponential = alu("exp", alu("negate", absolute));
            auto inverse = alu("reciprocal", alu("add", exponential, {}, 2.0f));
            auto t = alu("multiply", exponential, inverse);
            auto square = alu("multiply", t, t);
            auto polynomial = alu("add", alu("multiply", square, {}, 1.0f/11), {}, 1.0f/9);
            for (int degree : {7, 5, 3, 1})
                polynomial = alu("add", alu("multiply", polynomial, square), {}, 1.0f/degree);
            auto correction = alu("multiply", alu("multiply", polynomial, t), {}, 2.0f);
            result = alu("add", alu("max", x), correction);
        }
        expansion.replaceOp(op, result);
    }
    return mlir::success();
}

mlir::LogicalResult prepare_native_kernel(mlir::func::FuncOp function) {
    // Local expansion would erase the SiLU algorithm and the independent
    // scale domains before the connected graph can validate their users.
    for (auto &op : function.front())
      if (op.hasAttr("ftlpu.silu_algorithm") || op.hasAttr("ftlpu.rhs_independent_halves"))
        return op.emitError("explicit gated projection semantics require a connected Plan with logical input bindings");
    mlir::IRRewriter rewriter(function.getContext());
    for (auto qdq : llvm::make_early_inc_range(function.getOps<kernel::BlockFp8QdqOp>())) {
      auto shape=llvm::cast<mlir::RankedTensorType>(qdq.getInput().getType()).getShape();
      if (shape[1]!=32) {
        qdq.emitError("wide block FP8 QDQ requires the logical graph planner");
        return mlir::failure();
      }
      kernel::expandBlockFp8Arithmetic(qdq.getOperation(), qdq.getInput(), true, rewriter);
    }
    if (mlir::failed(expand_kernel_vector_semantics(function))) return mlir::failure();
    kernel::RmsNormOp norm;kernel::MatmulOp projection;kernel::DepthwiseConv1DOp conv;
    int64_t kernels=0;
    for (auto &op : function.front()) {
      if (auto n=llvm::dyn_cast<kernel::RmsNormOp>(op)) norm=n;
      else if (auto p=llvm::dyn_cast<kernel::MatmulOp>(op)) projection=p;
      else if (auto c=llvm::dyn_cast<kernel::DepthwiseConv1DOp>(op)) conv=c;
      else if (!llvm::isa<mlir::func::ReturnOp>(op)) return mlir::success();
      if (!llvm::isa<mlir::func::ReturnOp>(op)) ++kernels;
    }
    if (kernels!=3 || !norm || !projection || !conv
        || projection.getLhs()!=norm.getResult() || conv.getInput()!=projection.getResult()) return mlir::success();
    function.emitError("this connected kernel graph requires logical tensor bindings; use "
                       "ftlpu-compile --input-stage kernel --logical-inputs FILE");
    return mlir::failure();
}
} // namespace ftlpu::compiler
