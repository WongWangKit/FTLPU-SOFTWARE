#include "ftlpu/compiler/Dialect/Kernel/IR/kernel_dialect.hpp"
#include "ftlpu/compiler/Target/lpu_target_model.hpp"

#include "mlir/IR/Builders.h"
#include "mlir/IR/Diagnostics.h"

#include <algorithm>
#include <cmath>
#include <limits>

using namespace mlir;

#include "ftlpu/compiler/Dialect/Kernel/IR/KernelOpsDialect.cpp.inc"

#define GET_OP_CLASSES
#include "ftlpu/compiler/Dialect/Kernel/IR/KernelOps.cpp.inc"

namespace ftlpu::compiler::kernel {

void KernelDialect::initialize()
{
    addOperations<
#define GET_OP_LIST
#include "ftlpu/compiler/Dialect/Kernel/IR/KernelOps.cpp.inc"
        >();
}

LogicalResult IndexerScoreOp::verify()
{
    const auto q = getQuery().getType();
    const auto keys = getKeys().getType();
    const auto weights = getHeadWeights().getType();
    const auto scores = getScores().getType();
    if (!q.hasStaticShape() || !keys.hasStaticShape() ||
        !weights.hasStaticShape() || !scores.hasStaticShape() ||
        q.getRank() != 2 || keys.getRank() != 2 || weights.getRank() != 1 ||
        scores.getRank() != 1 || !q.getElementType().isBF16() ||
        !keys.getElementType().isBF16() || !weights.getElementType().isF32() ||
        !scores.getElementType().isF32() || q.getDimSize(0) <= 0 ||
        q.getDimSize(1) <= 0 || keys.getDimSize(0) <= 0 ||
        q.getDimSize(1) != keys.getDimSize(1) ||
        q.getDimSize(0) != weights.getDimSize(0) ||
        keys.getDimSize(0) != scores.getDimSize(0))
        return emitOpError("expects BF16 query[H,D], BF16 keys[N,D], FP32 weights[H] and FP32 scores[N]");
    return success();
}

LogicalResult Top512IndicesOp::verify()
{
    const auto scores = getScores().getType();
    const auto positions = getIndices().getType();
    if (!scores.hasStaticShape() || !positions.hasStaticShape() ||
        scores.getRank() != 1 || positions.getRank() != 1 ||
        !scores.getElementType().isF32() || !positions.getElementType().isInteger(32) ||
        scores.getDimSize(0) <= 0 ||
        positions.getDimSize(0) != std::min<int64_t>(512, scores.getDimSize(0)))
        return emitOpError("expects FP32 scores[N] and i32 positions[min(N,512)]");
    return success();
}

LogicalResult MatmulOp::verify()
{
    const auto lhs_type = getLhs().getType();
    const auto rhs_type = getRhs().getType();
    const auto result_type = getResult().getType();
    if (lhs_type.getRank() != 2 || rhs_type.getRank() != 2 || result_type.getRank() != 2)
        return emitOpError("requires rank-2 tensors");
    if (!lhs_type.hasStaticShape() || !rhs_type.hasStaticShape() || !result_type.hasStaticShape())
        return emitOpError("requires static tensor shapes");
    if (lhs_type.getDimSize(0) != getM() || lhs_type.getDimSize(1) != getK()
        || rhs_type.getDimSize(0) != getK() || rhs_type.getDimSize(1) != getN()
        || result_type.getDimSize(0) != getM() || result_type.getDimSize(1) != getN())
        return emitOpError("tensor shapes do not match m, n, and k");
    if (getUnit() != "MXM") return emitOpError("unit must be MXM");
    if (!std::isfinite(getRhsScale().convertToDouble())
        || getRhsScale().convertToDouble() <= 0.0)
        return emitOpError("requires a finite positive rhs_scale");
    if (getOperation()->hasAttr("rhs_block_size")) {
        auto block=getOperation()->getAttrOfType<IntegerAttr>("rhs_block_size");
        auto scales=getOperation()->getAttrOfType<DenseF32ArrayAttr>("rhs_block_scales");
        if (!block || block.getInt()<=0 || !scales || !rhs_type.getElementType().isInteger(8) ||
            getRhsScale().convertToDouble()!=1. || getN()<=0 || getK()<=0)
            return emitOpError("requires static W8 blocks, a scale table and unit rhs_scale");
        const int64_t side=block.getInt(), rows=1+(getN()-1)/side, cols=1+(getK()-1)/side;
        if (scales.size()/rows!=cols || scales.size()%rows ||
            llvm::any_of(scales.asArrayRef(),[](float x){return !std::isfinite(x) || x<=0.f;}))
            return emitOpError("invalid [N blocks,K blocks] scale grid");
    }
    return success();
}

LogicalResult BlockFp8QuantizeOp::verify()
{
    const auto input = getInput().getType();
    const auto values = getValues().getType();
    const auto scales = getScales().getType();
    if (!input.hasStaticShape() || input.getRank() != 2 || input.getDimSize(0) <= 0
        || input.getDimSize(1) <= 0 || input.getDimSize(1) % 32 != 0
        || !input.getElementType().isBF16())
        return emitOpError("requires a positive static BF16 input [M,K] with K divisible by 32");
    if (values.getShape() != input.getShape()
        || !llvm::isa<Float8E4M3FNType>(values.getElementType()))
        return emitOpError("requires E4M3FN values matching the input shape");
    if (scales.getRank() != 2 || scales.getDimSize(0) != input.getDimSize(0)
        || scales.getDimSize(1) != input.getDimSize(1) / 32
        || !llvm::isa<Float8E8M0FNUType>(scales.getElementType()))
        return emitOpError("requires UE8M0 activation scales [M,K/32]");
    return success();
}

LogicalResult BlockFp8MatmulOp::verify()
{
    const auto lhs = getLhs().getType();
    const auto weights = getWeights().getType();
    if (!lhs.hasStaticShape() || lhs.getRank() != 2 || !weights.hasStaticShape()
        || weights.getRank() != 2 || !llvm::isa<Float8E4M3FNType>(lhs.getElementType())
        || !llvm::isa<Float8E4M3FNType>(weights.getElementType()))
        return emitOpError("requires static E4M3FN operands X[M,K] and W[N,K]");
    const auto m = lhs.getDimSize(0), n = weights.getDimSize(0), k = lhs.getDimSize(1);
    if (m <= 0 || n <= 0 || k <= 0 || k % 32 || n % 32 || weights.getDimSize(1) != k)
        return emitOpError("requires matching K, positive dimensions and N/K divisible by 32");
    const auto validScales = [&](RankedTensorType type, int64_t rows) {
        return type.getRank() == 2 && type.getDimSize(0) == rows && type.getDimSize(1) == k / 32
            && llvm::isa<Float8E8M0FNUType>(type.getElementType());
    };
    if (!validScales(getLhsScales().getType(), m) || !validScales(getWeightScales().getType(), n / 32))
        return emitOpError("requires UE8M0 scales [M,K/32] and [N/32,K/32]");
    const auto result = getResult().getType();
    if (result.getRank() != 2 || result.getDimSize(0) != m || result.getDimSize(1) != n
        || !result.getElementType().isBF16())
        return emitOpError("requires a BF16 result [M,N]");
    return success();
}

LogicalResult BlockFp8ProjectionOp::verify()
{
    const auto x = getInput().getType(), w = getWeights().getType();
    const auto s = getWeightScales().getType(), y = getResult().getType();
    const auto groupsAttr=(*this)->getAttrOfType<IntegerAttr>("groups");
    const int64_t groups=groupsAttr?groupsAttr.getInt():1;
    if(groups<=0)return emitOpError("groups must be positive");
    if (!x.hasStaticShape() || !w.hasStaticShape() || !s.hasStaticShape() || !y.hasStaticShape()
        || x.getRank() != 2 || w.getRank() != 2 || s.getRank() != 2 || y.getRank() != 2)
        return emitOpError("requires four static rank-2 tensors");
    if (!x.getElementType().isBF16() || !y.getElementType().isBF16()
        || !isa<Float8E4M3FNType>(w.getElementType()) || !isa<Float8E8M0FNUType>(s.getElementType()))
        return emitOpError("requires BF16 activation/output, E4M3FN weights and UE8M0 scales");
    const auto m = x.getDimSize(0), k = x.getDimSize(1), n = w.getDimSize(0);
    if (m <= 0 || k <= 0 || k % (32*groups) || n <= 0 || n % (64*groups)
        || w.getDimSize(1) != k/groups || s.getDimSize(0) != n / 32 || s.getDimSize(1) != k/groups / 32
        || y.getDimSize(0) != m || y.getDimSize(1) != n)
        return emitOpError("requires positive M, K32, N64 and matching scale/output shapes");
    return success();
}

LogicalResult PackedFp4ProjectionOp::verify()
{
    const auto x=getInput().getType(), w=getWeights().getType();
    const auto scales=getScales().getType(), y=getResult().getType();
    if (!x.hasStaticShape() || x.getRank()!=2 || !w.hasStaticShape() || w.getRank()!=2 ||
        !scales.hasStaticShape() || scales.getRank()!=2 || !y.hasStaticShape() || y.getRank()!=2)
        return emitOpError("requires four static rank-two tensors");
    const auto m=x.getDimSize(0), k=x.getDimSize(1), n=w.getDimSize(0);
    if (m<=0 || n<=0 || k<=0 || k%32 || !x.getElementType().isBF16() ||
        !w.getElementType().isInteger(8) || !isa<Float8E8M0FNUType>(scales.getElementType()) ||
        !(y.getElementType().isBF16() || y.getElementType().isF32()) ||
        w.getDimSize(1)!=k/2 || scales.getDimSize(0)!=n || scales.getDimSize(1)!=k/32 ||
        y.getDimSize(0)!=m || y.getDimSize(1)!=n)
        return emitOpError("requires BF16 X[M,K], packed W[N,K/2], UE8M0 S[N,K/32], and BF16 or FP32 Y[M,N]");
    return success();
}

LogicalResult BlockFp8ScaleOp::verify()
{
    const auto input = getInput().getType();
    const auto result = getResult().getType();
    if (!input.hasStaticShape() || input.getRank() != 2 || input.getDimSize(0) <= 0 ||
        input.getDimSize(1) != 32 || !input.getElementType().isBF16())
        return emitOpError("requires a static BF16 input [groups,32] with groups > 0");
    if (result.getRank() != 2 || result.getDimSize(0) != input.getDimSize(0) ||
        result.getDimSize(1) != 1 || !result.getElementType().isF32())
        return emitOpError("requires an FP32 scale result [groups,1]");
    return success();
}

static bool hcStreamType(RankedTensorType type, bool partialTokens=false) {
    return type.hasStaticShape() && type.getRank()==3 && type.getElementType().isBF16()
        && type.getDimSize(0)>0 && (partialTokens || type.getDimSize(0)%32==0)
        && type.getDimSize(1)>=2 && type.getDimSize(1)<=8
        && type.getDimSize(2)>0 && type.getDimSize(2)%32==0;
}
static bool hcTensorType(RankedTensorType type, ArrayRef<int64_t> shape) {
    return type.hasStaticShape() && type.getElementType().isBF16() && type.getShape()==shape;
}
LogicalResult HcMixesOp::verify() {
    auto x=getInput().getType();
    if(!hcStreamType(x,true)) return emitOpError("requires BF16 X[T,H,D], positive T, D aligned to 32, 2 <= H <= 8");
    const int64_t t=x.getDimSize(0),h=x.getDimSize(1),d=x.getDimSize(2),fields=h*(h+2);
    if(!hcTensorType(getWeight().getType(),{fields,h*d}) || !hcTensorType(getScale().getType(),{3})
       || !hcTensorType(getBase().getType(),{fields}) || !hcTensorType(getPre().getType(),{t,h})
       || !hcTensorType(getPost().getType(),{t,h}) || !hcTensorType(getComb().getType(),{t,h,h})
       || !hcTensorType(getProjection().getType(),{t,fields}))
        return emitOpError("mismatched BF16 parameter/coefficient shapes");
    if(getIterations()<1 || getIterations()>64 || !std::isfinite(getEpsilon().convertToFloat())
       || getEpsilon().convertToFloat()<=0 || !std::isfinite(getNormEpsilon().convertToFloat())
       || getNormEpsilon().convertToFloat()<=0)
        return emitOpError("requires 1..64 Sinkhorn iterations and finite positive epsilons");
    return success();
}
LogicalResult EngramGateOp::verify() {
    const auto x=getInput().getType();
    if(!hcStreamType(x))return emitOpError("requires BF16 [T,H,D], T/D aligned to 32");
    const int64_t t=x.getDimSize(0),h=x.getDimSize(1),d=x.getDimSize(2);
    if(getKey().getType()!=x || getResult().getType()!=x ||
       !hcTensorType(getValue().getType(),{t,d}) ||
       !hcTensorType(getQWeight().getType(),{h,d}) ||
       !hcTensorType(getKWeight().getType(),{h,d}))
        return emitOpError("mismatched Engram stream/key/value/normalization weights");
    const auto g=getGate().getType();
    if(g.getShape()!=ArrayRef<int64_t>({t,h}) || !g.getElementType().isF32())
        return emitOpError("requires FP32 gate[T,H]");
    if(!std::isfinite(getEpsilon().convertToFloat()) || getEpsilon().convertToFloat()<=0 ||
       !std::isfinite(getClampMin().convertToFloat()) || getClampMin().convertToFloat()<1e-6f)
        return emitOpError("requires positive epsilon and clamp_min >= 1e-6");
    return success();
}
LogicalResult CsaCompressorOp::verify() {
    auto x=getInput().getType(),w=getKvWeight().getType();
    if(!x.hasStaticShape() || x.getRank()!=2 || !x.getElementType().isBF16() ||
       !w.hasStaticShape() || w.getRank()!=2 || !w.getElementType().isBF16())
        return emitOpError("requires static BF16 X[T,D] and Wkv[H,D]");
    const int64_t t=x.getDimSize(0),d=x.getDimSize(1),h=w.getDimSize(0);
    if(t<1 || d<32 || d%32 || h<32 || h%32 || w.getDimSize(1)!=d ||
       getGateWeight().getType()!=w || !hcTensorType(getNormWeight().getType(),{h}))
        return emitOpError("requires positive T, D/H multiples of 32, matching weights");
    if(getStartPos()<0 || !std::isfinite(getEpsilon().convertToFloat()) || getEpsilon().convertToFloat()<=0)
        return emitOpError("requires nonnegative start_pos and positive finite epsilon");
    const auto state=getPendingKv().getType();
    if(!state.hasStaticShape() || state.getRank()!=2 || state.getDimSize(0)<1)
        return emitOpError("requires a positive pending-state batch dimension");
    const int64_t batch=state.getDimSize(0);
    if(t%batch)return emitOpError("X must contain complete time-major batches");
    const int64_t groups=((getStartPos()%2+t/batch)/2)*batch;
    const auto fp32=[](RankedTensorType ty,ArrayRef<int64_t> shape) {
        return ty.hasStaticShape() && ty.getShape()==shape && ty.getElementType().isF32();
    };
    if(!hcTensorType(getResult().getType(),{groups,h}) ||
       !fp32(state,{batch,h}) || !fp32(getPendingScore().getType(),{batch,h}) ||
       !fp32(getNextKv().getType(),{batch,h}) || !fp32(getNextScore().getType(),{batch,h}) ||
       !fp32(getProjectedKv().getType(),{t,h}) || !fp32(getProjectedScore().getType(),{t,h}) ||
       !fp32(getPooled().getType(),{groups,h}))
        return emitOpError("mismatched compressor outputs or FP32 pending state");
    return success();
}
LogicalResult IndexerScoresOp::verify() {
    auto q=getQuery().getType(),k=getKey().getType();
    if(!q.hasStaticShape() || q.getRank()!=3 || !q.getElementType().isBF16() ||
       !k.hasStaticShape() || k.getRank()!=2 || !k.getElementType().isBF16())
        return emitOpError("requires BF16 Q[T,H,D] and K[C,D]");
    const int64_t t=q.getDimSize(0),h=q.getDimSize(1),d=q.getDimSize(2),c=k.getDimSize(0);
    if(t<1 || h<1 || h%2 || d<32 || d%32 || c<1 || k.getDimSize(1)!=d ||
       !hcTensorType(getHeadWeights().getType(),{t,h}) || !hcTensorType(getResult().getType(),{t,c}))
        return emitOpError("requires positive T, even H, D32, compatible head weights/output");
    return success();
}
LogicalResult PositionTopKOp::verify() {
    auto s=getScores().getType(),o=getResult().getType();
    if(!s.hasStaticShape() || s.getRank()!=2 ||
       (!s.getElementType().isF32() && !s.getElementType().isBF16()))
        return emitOpError("requires finite BF16/FP32 scores[T,C]");
    const int64_t t=s.getDimSize(0),c=s.getDimSize(1);
    const auto slots=std::min<int64_t>(getK(),c);
    const bool packed=(*this)->hasAttr("ftlpu.dma_index_bytes");
    SmallVector<int64_t,2> shape=packed ? SmallVector<int64_t,2>{((t+7)/8)*slots,32} : SmallVector<int64_t,2>{t,slots};
    if((packed && getOffset()!=0) || t<1 || c<1 || c>1024 || getK()<1 || getK()>1024 ||
       getQueryPosition()<0 || getQueryPosition()>16777215-t || getCompressRatio()<1 ||
       getOffset()<0 || getOffset()>16777215-c ||
       !o.getElementType().isF32() || o.getShape()!=ArrayRef<int64_t>(shape))
        return emitOpError("requires positive T, C/K1..1024, nonnegative positions, exact FP32 index range");
    return success();
}
LogicalResult CandidateBlockMaskOp::verify() {
    auto s=getScores().getType(),o=getResult().getType();
    if(!s.hasStaticShape() || s.getRank()!=2 || !s.getElementType().isF32())
        return emitOpError("requires finite FP32 scores[T,C]");
    const int64_t t=s.getDimSize(0),c=s.getDimSize(1),w=getBlockSize(),k=getKeepBlocks();
    if(t<1 || t>32 || c<1 || c>16777216 || w<1 || k<1 || k>16777215 ||
       getQueryPosition()<0 || getQueryPosition()>16777216-t)
        return emitOpError("invalid causal block selection geometry");
    const int64_t blocks=1+(c-1)/w;
    if(!o.getElementType().isF32() || o.getShape()!=ArrayRef<int64_t>({t,blocks}))
        return emitOpError("requires one FP32 indicator per query and block");
    return success();
}
LogicalResult HcPreOp::verify() {
    auto x=getInput().getType();
    if(!hcStreamType(x,true) || !hcTensorType(getPre().getType(),{x.getDimSize(0),x.getDimSize(1)})
       || !hcTensorType(getResult().getType(),{x.getDimSize(0),x.getDimSize(2)}))
        return emitOpError("requires BF16 X[T,H,D], pre[T,H] and result[T,D], positive T and D aligned to 32");
    return success();
}
LogicalResult HcPostOp::verify() {
    auto x=getResidual().getType();
    if(!hcStreamType(x,true))return emitOpError("requires BF16 residual[T,H,D], positive T and D aligned to 32");
    const int64_t t=x.getDimSize(0),h=x.getDimSize(1),d=x.getDimSize(2);
    if(!hcTensorType(getInput().getType(),{t,d}) || !hcTensorType(getPost().getType(),{t,h})
       || !hcTensorType(getComb().getType(),{t,h,h}) || getResult().getType()!=x)
        return emitOpError("mismatched BF16 post-mix inputs/output");
    return success();
}

LogicalResult BlockFp8QdqOp::verify()
{
    const auto input = getInput().getType();
    if (!input.hasStaticShape() || input.getRank() != 2 || input.getDimSize(0) <= 0 ||
        input.getDimSize(1) <= 0 || input.getDimSize(1)%32 || !input.getElementType().isBF16() ||
        input != getResult().getType())
        return emitOpError("requires matching positive static BF16 matrices with columns aligned to 32");
    return success();
}

LogicalResult BiasAddOp::verify()
{
    const auto input = getInput().getType();
    const auto bias = getBias().getType();
    const auto result = getResult().getType();
    if (!input.hasStaticShape() || !bias.hasStaticShape()
        || input.getRank() != 2 || bias.getRank() != 1 || result.getShape() != input.getShape())
        return emitOpError(
            "requires a static rank-2 input/result and rank-1 bias");
    const bool roundSum = input.getElementType().isF32()
        && bias.getElementType().isBF16() && result.getElementType().isBF16();
    if (bias.getDimSize(0) != input.getDimSize(1)
        || (!roundSum && (bias.getElementType() != input.getElementType() || result != input)))
        return emitOpError(
            "requires a bias matching the final input dimension");
    return success();
}

LogicalResult LayerNormOp::verify()
{
    auto x = getInput().getType();
    if (!x.hasStaticShape() || x.getRank() != 2 || x.getDimSize(0) <= 0 ||
        x.getDimSize(1) <= 0 || !(x.getElementType().isF32() || x.getElementType().isBF16()) ||
        getResult().getType().getShape()!=x.getShape() ||
        !(getResult().getType().getElementType().isF32() || getResult().getType().getElementType().isBF16()) ||
        !std::isfinite(getEpsilon().convertToFloat()) || getEpsilon().convertToFloat() <= 0)
        return emitOpError("requires BF16 or FP32 [tokens,channels] and finite positive epsilon");
    for (auto p : {getGain().getType(), getShift().getType()})
        if (p.getRank() != 1 || p.getDimSize(0) != x.getDimSize(1) || !p.getElementType().isF32())
            return emitOpError("requires FP32 gain and shift with one value per channel");
    return success();
}

LogicalResult GridRotaryRmsNormOp::verify()
{
    const auto x=getInput().getType(), gamma=getGamma().getType(), out=getResult().getType();
    if (!x.hasStaticShape() || x.getRank()!=2 || x.getDimSize(0)<=0 || x.getDimSize(1)<=0 ||
        !x.getElementType().isBF16() || gamma.getRank()!=1 || gamma.getDimSize(0)!=x.getDimSize(1) ||
        !gamma.getElementType().isF32() || out.getShape()!=x.getShape() || !out.getElementType().isF32())
        return emitOpError("requires BF16 X[S,D], FP32 gamma[D], and FP32 output[S,D]");
    if (getHeadDim()<6 || getHeadDim()%2 || x.getDimSize(1)%getHeadDim() || getGrid().size()!=3 ||
        !std::isfinite(getEpsilon().convertToFloat()) || getEpsilon().convertToFloat()<=0 ||
        !std::isfinite(getTheta().convertToFloat()) || getTheta().convertToFloat()<=0)
        return emitOpError("invalid grid rotation parameters");
    int64_t remaining=x.getDimSize(0);
    for (auto extent:getGrid()) {
        if (extent<1 || remaining%extent) return emitOpError("grid must cover all token positions");
        remaining/=extent;
    }
    return success(remaining==1);
}

LogicalResult ReshapeOp::verify()
{
    const auto input = getInput().getType();
    const auto result = getResult().getType();
    if (!input.hasStaticShape() || !result.hasStaticShape())
        return emitOpError("requires static tensor shapes");
    if (input.getNumElements() != result.getNumElements()
        || input.getElementType() != result.getElementType())
        return emitOpError("must preserve element count and element type");
    return success();
}

LogicalResult UpdateRowsOp::verify()
{
    const auto input=getInput().getType(),update=getUpdate().getType();
    if(!input.hasStaticShape() || !update.hasStaticShape() ||
       input.getRank()!=2 || update.getRank()!=2 ||
       input.getDimSize(0)<1 || input.getDimSize(1)<1 || input.getDimSize(1)%32 ||
       input.getDimSize(1)!=update.getDimSize(1) ||
       input.getElementType()!=update.getElementType() ||
       (!input.getElementType().isBF16() && !input.getElementType().isF32()) ||
       getResult().getType()!=input || getOffset()<0 ||
       getOffset()>input.getDimSize(0) ||
       update.getDimSize(0)>input.getDimSize(0)-getOffset())
        return emitOpError("requires matching static BF16/FP32 matrices with D32 and an in-bounds row update");
    return success();
}

LogicalResult IndexedViewOp::verify()
{
    const auto output = getResult().getType();
    if (!output.hasStaticShape() || getSources().size() != output.getNumElements()
        || getIndices().size() != getSources().size())
        return emitOpError("requires one logical source/index per output element");
    for (auto [source, index] : llvm::zip(getSources(), getIndices())) {
        if (source < 0 || source >= getInputs().size())
            return emitOpError("source operand index is out of bounds");
        auto input = llvm::cast<RankedTensorType>(getInputs()[source].getType());
        const bool highPlanes = (*this)->hasAttr("truncate_bf16")
            && input.getElementType().isF32() && output.getElementType().isBF16();
        if (!input.hasStaticShape() || (!highPlanes && input.getElementType() != output.getElementType())
            || index < 0 || index >= input.getNumElements())
            return emitOpError("view element is out of bounds or has a different type");
    }
    return success();
}

LogicalResult TransposeOp::verify()
{
    const auto input = getInput().getType();
    const auto result = getResult().getType();
    const auto permutation = getPermutation();
    if (!input.hasStaticShape() || !result.hasStaticShape()
        || input.getRank() != result.getRank()
        || static_cast<int64_t>(permutation.size()) != input.getRank())
        return emitOpError("requires static equal-rank tensors and a full permutation");
    llvm::SmallVector<bool> seen(permutation.size(), false);
    for (std::size_t index = 0; index < permutation.size(); ++index) {
        const int64_t source = permutation[index];
        if (source < 0 || source >= input.getRank() || seen[source]
            || result.getDimSize(index) != input.getDimSize(source))
            return emitOpError("has an invalid permutation or result shape");
        seen[source] = true;
    }
    return success();
}

LogicalResult RopeOp::verify()
{
    if (const auto dim = (*this)->getAttrOfType<mlir::IntegerAttr>("rotary_dim"))
        if (dim.getInt() <= 0 || dim.getInt() > getHeadDim() || dim.getInt() % 2)
            return emitOpError("rotary_dim must be positive, even and <= head_dim");
    if (const auto factor = (*this)->getAttrOfType<mlir::FloatAttr>("attention_factor"))
        if (!std::isfinite(factor.getValueAsDouble()) || factor.getValueAsDouble() <= 0)
            return emitOpError("attention_factor must be finite and positive");
    const auto input = getInput().getType();
    const auto result = getResult().getType();
    if (!input.hasStaticShape() || input.getRank() != 3
        || result != input || input.getDimSize(1) != getHeads()
        || input.getDimSize(2) != getHeadDim() || getHeadDim() % 2 != 0)
        return emitOpError("requires [sequence, heads, even head_dim] input and matching result");
    if (!std::isfinite(getTheta().convertToFloat())
        || getTheta().convertToFloat() <= 1.0f)
        return emitOpError("requires a finite theta greater than one");
    return success();
}

LogicalResult MultiAxisRopeOp::verify()
{
    auto x = getInput().getType(), pos = getPositions().getType(), out = getResult().getType();
    if (!x.hasStaticShape() || !pos.hasStaticShape() || x.getRank() != 3 || pos.getRank() != 2 ||
        out.getShape() != x.getShape() || pos.getDimSize(0) != x.getDimSize(0) ||
        llvm::any_of(x.getShape(), [](int64_t n){ return n <= 0; }) ||
        !(x.getElementType().isBF16() || x.getElementType().isF32()) ||
        !pos.getElementType().isF32() || !out.getElementType().isBF16())
        return emitOpError("expected x[S,H,D], FP32 positions[S,A] and matching BF16 output");
    const int64_t axes = pos.getDimSize(1), frequencies = getFrequenciesPerAxis();
    if (axes <= 0 || frequencies <= 0 || frequencies > x.getDimSize(2) / 2 / axes ||
        !std::isfinite(getTheta().convertToFloat()) || getTheta().convertToFloat() <= 1)
        return emitOpError("invalid frequency count, axis count or rotary base");
    return success();
}

LogicalResult GqaBroadcastOp::verify()
{
    const auto input = getInput().getType();
    const auto result = getResult().getType();
    if (!input.hasStaticShape() || !result.hasStaticShape()
        || input.getRank() != 3 || result.getRank() != 3
        || getQueryHeads() <= 0 || getKvHeads() <= 0
        || getQueryHeads() % getKvHeads() != 0
        || input.getDimSize(1) != getKvHeads()
        || result.getDimSize(1) != getQueryHeads()
        || input.getDimSize(0) != result.getDimSize(0)
        || input.getDimSize(2) != result.getDimSize(2)
        || input.getElementType() != result.getElementType())
        return emitOpError("requires a valid grouped-query head expansion");
    return success();
}

LogicalResult BatchMatmulOp::verify()
{
    const auto lhs = getLhs().getType();
    const auto rhs = getRhs().getType();
    const auto result = getResult().getType();
    if (!lhs.hasStaticShape() || !rhs.hasStaticShape() || !result.hasStaticShape()
        || lhs.getRank() != 3 || rhs.getRank() != 3 || result.getRank() != 3)
        return emitOpError("requires static rank-3 tensors");
    const int64_t rhs_k = getTransposeRhs() ? rhs.getDimSize(2) : rhs.getDimSize(1);
    const int64_t rhs_n = getTransposeRhs() ? rhs.getDimSize(1) : rhs.getDimSize(2);
    if (lhs.getDimSize(0) != rhs.getDimSize(0)
        || lhs.getDimSize(0) != result.getDimSize(0)
        || lhs.getDimSize(2) != rhs_k
        || lhs.getDimSize(1) != result.getDimSize(1)
        || rhs_n != result.getDimSize(2))
        return emitOpError("tensor shapes do not satisfy batched matmul");
    if (getRole() != "qk" && getRole() != "pv")
        return emitOpError("role must be qk or pv");
    return success();
}

LogicalResult FlashAttentionOp::verify()
{
    const auto q=getQuery().getType(), k=getKey().getType(), v=getValue().getType();
    const auto o=getResult().getType();
    auto precision=(*this)->getAttrOfType<StringAttr>("operand_precision");
    if (precision && precision.getValue()!="bf16_qkp") return emitOpError("unknown operand_precision");
    if (precision && !getCausal() && getQueryPosition()!=0)
        return emitOpError("bf16_qkp query_position requires causal attention");
    for(auto t : {q,k,v,o})
        if(!t.hasStaticShape() || t.getRank()!=4 ||
            !(t.getElementType().isBF16() || (precision && t.getElementType().isF32()))
            || llvm::any_of(t.getShape(), [](int64_t d){return d<=0;}))
            return emitOpError("invalid precision or shape for [batch,tokens,heads,width]");
    if (precision && !v.getElementType().isBF16()) return emitOpError("bf16_qkp requires BF16 V");
    if(q.getDimSize(0)!=k.getDimSize(0) || k.getDimSize(0)!=v.getDimSize(0)
        || k.getDimSize(1)!=v.getDimSize(1) || k.getDimSize(2)!=v.getDimSize(2)
        || q.getDimSize(2)%k.getDimSize(2) || q.getDimSize(3)!=k.getDimSize(3)
        || q.getDimSize(3)%32 || v.getDimSize(3)%32
        || o.getDimSize(0)!=q.getDimSize(0) || o.getDimSize(1)!=q.getDimSize(1)
        || o.getDimSize(2)!=q.getDimSize(2) || o.getDimSize(3)!=v.getDimSize(3))
        return emitOpError("requires compatible GQA shapes and 32-aligned QK/value widths");
    if(getQueryPosition()<0 || !std::isfinite(getScale().convertToFloat())
        || getScale().convertToFloat()<=0.f)
        return emitOpError("requires nonnegative query position and finite positive scale");
    return success();
}

LogicalResult DenseAttentionOp::verify()
{
    const auto q=getQuery().getType(), k=getKey().getType(), v=getValue().getType();
    const auto o=getResult().getType();
    if (auto sinks=(*this)->getAttrOfType<DenseF32ArrayAttr>("attention_sinks"))
        if(q.getRank()!=4 || sinks.size()!=q.getDimSize(2)
            || llvm::any_of(sinks.asArrayRef(),[](float x){return !std::isfinite(x);}))
            return emitOpError("attention_sinks requires one finite FP32 value per query head");
    if (auto window=(*this)->getAttrOfType<IntegerAttr>("sliding_window"))
        if(window.getInt()<=0 || !getCausal())
            return emitOpError("sliding_window requires a positive causal window");
    for(auto t : {q,k,v,o})
        if(!t.hasStaticShape() || t.getRank()!=4 || !t.getElementType().isBF16()
            || llvm::any_of(t.getShape(), [](int64_t d){return d<=0;}))
            return emitOpError("requires positive static BF16 [batch,tokens,heads,width] tensors");
    if(q.getDimSize(0)!=k.getDimSize(0) || k!=v
        || q.getDimSize(2)%k.getDimSize(2) || q.getDimSize(3)!=k.getDimSize(3)
        || q.getDimSize(3)%32 || o!=q)
        return emitOpError("requires compatible GQA shapes, equal QK/value width, and 32-aligned head width");
    if(getQueryPosition()<0 || getQueryPosition()+q.getDimSize(1)>k.getDimSize(1)
        || !std::isfinite(getScale().convertToFloat()) || getScale().convertToFloat()<=0.f)
        return emitOpError("requires a finite positive scale and K/V covering all query positions");
    return success();
}

LogicalResult AttentionCoreOp::verify()
{
    const auto q=getQuery().getType(), k=getKey().getType(), v=getValue().getType();
    for(auto t : {q,k,v,getResult().getType()})
        if(!t.hasStaticShape() || t.getRank()!=2 || !t.getElementType().isBF16()
            || llvm::any_of(t.getShape(), [](int64_t d){return d<=0;}))
            return emitOpError("requires positive static rank-2 BF16 tensors");
    auto cfg=getConfig();
    const auto integer=[&](StringRef key) -> int64_t {
        auto value=cfg.getAs<IntegerAttr>(key); return value?value.getInt():-1;
    };
    const auto hq=integer("query_heads"), hkv=integer("kv_heads"), d=integer("head_dim");
    if (auto sinks=cfg.getAs<DenseF32ArrayAttr>("attention_sinks"))
        if(sinks.size()!=hq || llvm::any_of(sinks.asArrayRef(),[](float x){return !std::isfinite(x);}))
            return emitOpError("attention_sinks requires one finite FP32 value per query head");
    const auto n=integer("seq_len"), kv=integer("kv_seq_len"), pos=integer("position_offset");
    const auto currentAttr=cfg.getAs<IntegerAttr>("current_len");
    const auto live=currentAttr?currentAttr.getInt():n;
    if (auto sink=getSinkValues()) {
        auto t=llvm::cast<RankedTensorType>(sink.getType());
        auto strategy=cfg.getAs<StringAttr>("attention_strategy");
        if(!strategy || strategy.getValue()!="flash_tile" || hkv<=0 || hkv%2 || hq%hkv
            || !t.hasStaticShape() || t.getRank()!=2 || !t.getElementType().isF32()
            || t.getDimSize(0)!=n*hq/32 || t.getDimSize(1)!=32)
            return emitOpError("sink_values requires planar flash tile FP32 [query_tiles,32]");
    }
    const auto validKeys=integer("actual_kv_len");
    if (live<=0 || live>n || pos<0 || pos%32 || validKeys>kv ||
        live>validKeys || pos>validKeys-live)
        return emitOpError("invalid live query range: start=") << pos << ", rows=" << live
            << ", query tile rows=" << n << ", valid keys=" << validKeys << ", key storage rows=" << kv;
    if(hq<=0 || hkv<=0 || hq%hkv || d<=0 || d%32 || n<=0 || kv<=0 || kv%32
        || kv!=k.getDimSize(0)
        || q.getDimSize(0)!=n || q.getDimSize(1)!=hq*d || k.getDimSize(1)!=hkv*d
        || k!=v || q!=getResult().getType())
        return emitOpError("config and tensor shapes do not describe compatible padded GQA attention");
    return success();
}

LogicalResult SoftmaxOp::verify()
{
    const auto input = getInput().getType();
    const auto result = getResult().getType();
    if (!input.hasStaticShape() || result != input)
        return emitOpError("requires matching static input and result tensors");
    const int64_t axis = getAxisAttr().getInt();
    const int64_t rank = input.getRank();
    if (axis < -rank || axis >= rank)
        return emitOpError("axis is outside the tensor rank");
    if (!std::isfinite(getScale().convertToFloat())
        || getScale().convertToFloat() <= 0.0f)
        return emitOpError("requires a finite positive scale");
    return success();
}

LogicalResult L2NormOp::verify()
{
    const auto input = getInput().getType();
    const int64_t axis = getAxisAttr().getInt();
    if (!input.hasStaticShape() || input.getRank() != 2
        || input.getDimSize(0) <= 0 || input.getDimSize(1) <= 0
        || (!input.getElementType().isBF16() && !input.getElementType().isF16())
        || getResult().getType() != input || (axis != 1 && axis != -1))
        return emitOpError("requires a static rank-2 16-bit floating input/result and final axis");
    if (!std::isfinite(getEpsilon().convertToFloat()) || getEpsilon().convertToFloat() <= 0
        || !std::isfinite(getScale().convertToFloat()))
        return emitOpError("requires positive finite epsilon and finite scale");
    return success();
}

LogicalResult RmsNormOp::verify()
{
    const auto input = getInput().getType();
    const auto weight = getWeight().getType();
    const auto result = getResult().getType();
    const bool promote = input.getElementType().isBF16() &&
        (result.getElementType().isF32() || result.getElementType().isBF16()) &&
        weight.getElementType().isF32();
    if (!input.hasStaticShape() || !weight.hasStaticShape()
        || input.getRank() != 2 || weight.getRank() != 1 || result.getShape() != input.getShape()
        || (!promote && result != input))
        return emitOpError(
            "requires a static rank-2 input/result and rank-1 scale");
    const int64_t axis = getAxisAttr().getInt();
    const int64_t normalizedAxis = axis < 0 ? axis + input.getRank() : axis;
    if (normalizedAxis != input.getRank() - 1
        || weight.getDimSize(0) != input.getDimSize(normalizedAxis)
        || (!promote && weight.getElementType() != input.getElementType()))
        return emitOpError(
            "requires a scale matching the final input dimension");
    if (!std::isfinite(getEpsilon().convertToFloat())
        || getEpsilon().convertToFloat() <= 0.0f)
        return emitOpError("requires a finite positive epsilon");
    return success();
}

LogicalResult SwishOp::verify()
{
    if (getInput().getType() != getResult().getType())
        return emitOpError("requires matching input and result types");
    return success();
}

LogicalResult ScaledMatvecOp::verify()
{
    const auto m=llvm::cast<RankedTensorType>(getMatrix().getType());
    const auto d=llvm::cast<RankedTensorType>(getScale().getType());
    const auto k=llvm::cast<RankedTensorType>(getVector().getType());
    const auto p=llvm::cast<RankedTensorType>(getProduct().getType());
    const auto offset=static_cast<int64_t>(getGroupOffset());
    if(m.getRank()!=2 || d.getRank()!=2 || k.getRank()!=2 || p.getRank()!=2)
        return emitOpError("requires rank-two matrix, scale, vector and product");
    if(!m.hasStaticShape() || !d.hasStaticShape() || !k.hasStaticShape() || !p.hasStaticShape()
        || k.getDimSize(0)<=0 || m.getDimSize(0)<=0 || m.getDimSize(1)<=0
        || m.getDimSize(0)%k.getDimSize(0)
        || d.getDimSize(0)!=1 || offset<0 || offset>d.getDimSize(1)
        || d.getDimSize(1)-offset<k.getDimSize(0)
        || m.getDimSize(1)!=k.getDimSize(1) || getScaled().getType()!=m
        || p.getDimSize(0)!=k.getDimSize(0)
        || p.getDimSize(1)!=m.getDimSize(0)/k.getDimSize(0))
        return emitOpError("inconsistent grouped scaled matvec shapes");
    if(getEpilogue().size()!=0 && getEpilogue().size()!=2 && getEpilogue().size()!=3)
        return emitOpError("epilogue requires value, coefficient and optional readout vector operands");
    if(getEpilogue().empty() ? !getCorrection().empty() :
        getEpilogue().size()==3 ? getCorrection().size()!=3 :
        (getCorrection().size()!=1 && getCorrection().size()!=2))
        return emitOpError("epilogue requires correction, optional updated matrix, and readout when its vector is provided");
    if(!getEpilogue().empty()) {
        auto v=llvm::cast<RankedTensorType>(getEpilogue()[0].getType());
        auto b=llvm::cast<RankedTensorType>(getEpilogue()[1].getType());
        if(v.getShape()!=p.getShape() || (!v.getElementType().isBF16() && !v.getElementType().isF32())
            || b!=d || getCorrection()[0].getType()!=p)
            return emitOpError("epilogue needs BF16/FP32 value shaped like product, coefficient shaped like scale, and matching correction");
        if(getCorrection().size()>=2 && getCorrection()[1].getType()!=m)
            return emitOpError("rank-one updated matrix must match matrix type");
        if(getEpilogue().size()==3 && (getEpilogue()[2].getType()!=k || getCorrection()[2].getType()!=p))
            return emitOpError("readout vector must match vector type and readout result must match product type");
    }
    return success();
}

LogicalResult VectorAluOp::verify()
{
    if(auto reduction=(*this)->getAttrOfType<StringAttr>("reduction_kind")) {
        if(!getReduce() || (reduction.getValue()!="add" && reduction.getValue()!="max"))
            return emitOpError("reduction_kind requires reduce=true and add or max");
        const auto seed=(*this)->getAttrOfType<BoolAttr>("reduction_seed_first");
        const bool first=seed && seed.getValue();
        if(reduction.getValue()=="max" && (!getUseImmediate() ||
            (first ? (getKind()!="multiply" || getImmediate().convertToFloat()!=1.f)
                   : (getKind()!="max" || getImmediate().convertToFloat()!=0.f))))
            return emitOpError("max reduction requires explicit zero clamp or multiply-by-one with reduction_seed_first");
    }
    const auto lhs = getLhs().getType();
    const auto rhs = getRhs().getType();
    const auto result = getResult().getType();
    const auto floating = [](Type t) {
        return t.isBF16() || t.isF16() || t.isF32();
    };
    if(getKind()=="head_last_row_scale_transpose" || getKind()=="head_cross_product") {
        if(!lhs.hasStaticShape() || !rhs.hasStaticShape() || !result.hasStaticShape() ||
           lhs.getRank()!=2 || rhs.getRank()!=2 || result.getRank()!=2 || getUseImmediate() || getReduce())
            return emitOpError("weighted head product requires static rank-two operands");
        const int64_t h=rhs.getDimSize(0)/32;
        if(h<=0 || h>32 || h%2 || rhs.getDimSize(0)!=h*32 || !lhs.getElementType().isBF16())
            return emitOpError("weighted head product requires even H<=32 and BF16 keys");
        if(getKind()=="head_last_row_scale_transpose") {
            if(lhs.getDimSize(0)!=32 || lhs.getDimSize(1)%(h*32) || !rhs.getElementType().isBF16() ||
               rhs.getDimSize(1)!=32 || !result.getElementType().isBF16() || result.getDimSize(0)!=lhs.getDimSize(1) || result.getDimSize(1)!=32)
                return emitOpError("scale-transpose needs K[32,H*K], R[H*32,32] and BF16 result[H*K,32]");
        } else if(lhs.getDimSize(0)%(h*32) || lhs.getDimSize(1)!=32 || !rhs.getElementType().isF32() ||
                  rhs.getDimSize(1)<=0 || rhs.getDimSize(1)%32 || !result.getElementType().isF32() ||
                  result.getDimSize(0)!=lhs.getDimSize(0) || result.getDimSize(1)!=rhs.getDimSize(1))
            return emitOpError("cross-product needs BF16 A[H*K,32], FP32 D[H*32,V] and FP32 result[H*K,V]");
        return success();
    }
    if (getKind()=="head_scale" || (getKind()=="unit_lower_solve" || getKind()=="unit_lower_solve_blocked") || getKind()=="unit_lower_inverse" || getKind()=="head_matmul") {
        const bool solve=getKind()!="head_scale";
        const auto precision=(*this)->getAttrOfType<StringAttr>("mxm_precision");
        const bool singleBf16=getKind()=="head_matmul" && precision && precision.getValue()=="bf16";
        const auto matrixInput=[&](Type t) {
            return t.isF32() || (singleBf16 && t.isBF16());
        };
        if(!lhs.hasStaticShape() || !rhs.hasStaticShape() || !result.hasStaticShape() ||
           lhs.getRank()!=2 || rhs.getRank()!=2 || result.getRank()!=2 ||
           getUseImmediate() || getReduce() || (!result.getElementType().isF32() &&
               !(singleBf16 && result.getElementType().isBF16())))
            return emitOpError("head_scale/solve require static rank-two tensors and FP32 output");
        const int64_t heads=solve?lhs.getDimSize(0)/32:rhs.getDimSize(1);
        const int64_t dim=solve?rhs.getDimSize(1):lhs.getDimSize(1)/std::max<int64_t>(1,heads);
          const int64_t contraction=singleBf16?lhs.getDimSize(1):32;
          const bool nativeContraction=singleBf16 && contraction>32 && heads==2 && dim==32 &&
              contraction%32==0 && lhs.getElementType().isBF16() && rhs.getElementType().isBF16() &&
              rhs.getDimSize(0)==heads*contraction;
        if((result.getElementType().isBF16() && !nativeContraction) ||
           heads<=0 || heads>32 || heads%2 || dim<=0 || dim%32 ||
           result.getDimSize(0)!=heads*32 || result.getDimSize(1)!=dim ||
           !matrixInput(rhs.getElementType()) ||
             (solve ? (!matrixInput(lhs.getElementType()) || lhs.getDimSize(0)!=heads*32 ||
                       (!nativeContraction && (lhs.getDimSize(1)!=32 || rhs.getShape()!=result.getShape())))
                  : (!lhs.getElementType().isBF16() || lhs.getDimSize(0)!=32 || rhs.getDimSize(0)!=32 || lhs.getDimSize(1)!=heads*dim)))
            return emitOpError("head_scale needs BF16 V[32,H*D], FP32 beta[32,H]; solve needs FP32 L[H*32,32], B[H*32,D]; head_matmul with mxm_precision=bf16 also accepts BF16 inputs; even H<=32, D multiple of 32");
        if(getKind()=="unit_lower_inverse" && dim!=32) return emitOpError("inverse requires 32x32 identity RHS per head");
        if(precision)
            if(getKind()!="head_matmul" || (precision.getValue()!="bf16" && precision.getValue()!="fp32-components"))
                return emitOpError("mxm_precision requires head_matmul and bf16 or fp32-components");
        return success();
    }
    if(getKind()=="gram_row_scale" || getKind()=="head_mask") {
        const int64_t heads=lhs.getRank()==2?lhs.getDimSize(0)/32:0;
        const bool scale=getKind()=="gram_row_scale";
        if(!lhs.hasStaticShape() || !rhs.hasStaticShape() || lhs.getRank()!=2 || rhs.getRank()!=2 ||
           heads<=0 || heads>32 || heads%2 || lhs.getDimSize(0)!=heads*32 || lhs.getDimSize(1)!=32 ||
           result!=lhs || !lhs.getElementType().isF32() || getUseImmediate() || getReduce() ||
           rhs.getDimSize(0)!=32 || rhs.getDimSize(1)!=(scale?heads:32) ||
           (scale?!rhs.getElementType().isF32():!rhs.getElementType().isBF16()))
            return emitOpError("gram_row_scale/head_mask require FP32 [H*32,32], FP32 scale[32,H] or BF16 mask[32,32]");
        return success();
    }
    if (getKind()=="cross_gram") {
        const int64_t heads=result.getRank()==2?result.getDimSize(0)/32:0;
        if (!lhs.hasStaticShape() || !rhs.hasStaticShape() || !result.hasStaticShape() ||
            lhs.getRank()!=2 || rhs!=lhs || result.getRank()!=2 ||
            lhs.getDimSize(0)!=32 || heads<=0 || heads>32 || heads%2 ||
            result.getDimSize(0)!=heads*32 || result.getDimSize(1)!=32 ||
            lhs.getDimSize(1)<=0 || lhs.getDimSize(1)%(32*heads) ||
            !lhs.getElementType().isBF16() || !result.getElementType().isF32() || getUseImmediate() || getReduce())
            return emitOpError("cross_gram needs BF16 Q/K[32,H*D], FP32 result[H*32,32], even H<=32 and D multiple of 32");
        return success();
    }
    if (getKind()=="weighted_gram") {
        const bool transposed=rhs.getElementType().isBF16();
        const int64_t heads=rhs.getRank()==2 ? (transposed?rhs.getDimSize(0)/32:rhs.getDimSize(1)) : 0;
        // Output rows group even heads before odd heads. This matches the
        // native bilateral stream drain and avoids an output interleave copy.
        if (!lhs.hasStaticShape() || !rhs.hasStaticShape() || !result.hasStaticShape() ||
            lhs.getRank()!=2 || rhs.getRank()!=2 || result.getRank()!=2 ||
            lhs.getDimSize(0)!=32 || heads<=0 || heads>32 || heads%2 ||
            (transposed ? (rhs.getDimSize(0)!=32*heads || rhs.getDimSize(1)!=32) : rhs.getDimSize(0)!=1024) ||
            lhs.getDimSize(1)<=0 || lhs.getDimSize(1)%(32*heads) ||
            !lhs.getElementType().isBF16() || !(transposed || rhs.getElementType().isF32()) ||
            !result.getElementType().isF32() || getUseImmediate() || getReduce() ||
            result.getDimSize(0)!=32*heads || result.getDimSize(1)!=32)
            return emitOpError("weighted_gram requires BF16 K[32,H*D], FP32 weights[1024,H] or native BF16 weights[32*H,32] in [i,h,j] order, FP32 result[H*32,32], even H<=32 and D multiple of 32");
        return success();
    }
    if (getKind() == "causal_exp_difference") {
        const auto transpose=(*this)->getAttrOfType<BoolAttr>("transpose_result");
        const bool transposed=transpose && transpose.getValue();
        const auto scaling=(*this)->getAttrOfType<BoolAttr>("row_scale");
        const bool rowScale=scaling && scaling.getValue();
        // Optional RHS scales each output row; strict_lower excludes its diagonal.
        // A generic pairwise map: y[i*T+j,h] = exp(x[i,h]-x[j,h])
        // below the diagonal, one on the diagonal, and zero above it.
        // transpose_result fuses the lane/time transpose and upper-plane
        // BF16 truncation: y[i*H+h,j], with T=32 for wide SXM capture.
        if (!lhs.hasStaticShape() || !result.hasStaticShape() || lhs.getRank()!=2 ||
            result.getRank()!=2 || lhs.getDimSize(0)<=0 || lhs.getDimSize(0)>32 ||
            lhs.getDimSize(1)<=0 || lhs.getDimSize(1)>32 || rhs!=lhs ||
            !(lhs.getElementType().isF32() || lhs.getElementType().isBF16()) ||
            !(transposed?result.getElementType().isBF16():result.getElementType().isF32()) || getUseImmediate()==rowScale || getReduce() ||
            (transposed && lhs.getDimSize(0)!=32) ||
            result.getDimSize(0)!=lhs.getDimSize(0)*(transposed?lhs.getDimSize(1):lhs.getDimSize(0)) ||
            result.getDimSize(1)!=(transposed?lhs.getDimSize(0):lhs.getDimSize(1)))
            return emitOpError("causal_exp_difference requires [T,H] BF16/FP32 input (same-shaped RHS when row_scale=true) and [T*T,H] FP32 output; transpose_result requires T=32 and BF16 [T*H,T] output, 1<=T,H<=32");
        return success();
    }
    const auto axis=(*this)->getAttrOfType<IntegerAttr>("reduction_axis");
    if ((*this)->hasAttr("reduction_axis") && (!axis || !getReduce() || (axis.getInt()!=0 && axis.getInt()!=1)))
        return emitOpError("reduction_axis must be 0 or 1 on a reduction");
    const bool temporal=axis && axis.getInt()==0;
    if (temporal) {
        const auto kind=(*this)->getAttrOfType<StringAttr>("reduction_kind");
        const auto seed=(*this)->getAttrOfType<BoolAttr>("reduction_seed_first");
        if (!kind || !getUseImmediate() || getKind()!="multiply" || getImmediate().convertToFloat()!=1.f ||
            (kind.getValue()=="max" && !(seed && seed.getValue())) || !result.getElementType().isF32())
            return emitOpError("axis 0 requires a unary FP32 sum or first-seeded maximum");
    }
    if (!lhs.hasStaticShape() || !rhs.hasStaticShape() || !result.hasStaticShape()
        || lhs.getRank() != 2 || lhs.getDimSize(0) <= 0 || lhs.getDimSize(1) <= 0
        || rhs.getRank() != 2 || result.getRank() != 2
        || (rhs.getDimSize(0) != 1 && rhs.getDimSize(0) != lhs.getDimSize(0))
        || (rhs.getDimSize(1) != 1 && rhs.getDimSize(1) != lhs.getDimSize(1))
        || !floating(lhs.getElementType()) || !floating(rhs.getElementType())
        || !floating(result.getElementType())
        || result.getDimSize(0) != (temporal ? 1 : lhs.getDimSize(0))
        || result.getDimSize(1) != (getReduce() && !temporal ? 1 : lhs.getDimSize(1)))
        return emitOpError("requires static rank-2 floating operands, broadcast-compatible RHS and a map or reduction result");
    if (getKind() != "add" && getKind() != "subtract"
        && getKind() != "multiply" && getKind() != "max"
        && getKind() != "negate" && getKind() != "cast"
        && getKind() != "exp" && getKind() != "reciprocal"
        && getKind() != "rsqrt" && getKind() != "log" && getKind() != "sigmoid"
        && getKind() != "gelu_tanh" && getKind() != "silu" && getKind() != "softplus" && getKind() != "sqrtsoftplus" && getKind() != "cumsum_rows")
        return emitOpError("unsupported generic vector ALU operation");
    if ((getKind()=="gelu_tanh" || getKind()=="silu") && (!getUseImmediate() || getReduce()))
        return emitOpError("activation requires one non-reducing input");
    if (getKind() == "cumsum_rows" &&
        (!getUseImmediate() || getReduce() || !result.getElementType().isF32()
         || lhs.getDimSize(1)>32 || !(lhs.getElementType().isF32() || lhs.getElementType().isBF16())))
        return emitOpError("cumsum_rows requires unary BF16/FP32 input, FP32 output, and at most 32 columns; inclusive scan along rows");
    if ((getKind() == "sigmoid" || getKind() == "softplus" || getKind() == "sqrtsoftplus") &&
        (!getUseImmediate() || getReduce() || !result.getElementType().isF32()))
        return emitOpError("semantic sigmoid/softplus require unary non-reducing FP32 output");
    const auto reduction=(*this)->getAttrOfType<StringAttr>("reduction_kind");
    if (getReduce() && getKind() != "multiply" && !(reduction && reduction.getValue()=="max"))
        return emitOpError("row reduction requires a product sum or explicit clamped maximum");
    return success();
}

LogicalResult DepthwiseConv1DOp::verify()
{
    const auto input = getInput().getType();
    const auto weight = getWeight().getType();
    const auto result = getResult().getType();
    if (!input.hasStaticShape() || !weight.hasStaticShape()
        || input.getRank() != 2 || weight.getRank() != 2
        || result != input)
        return emitOpError(
            "requires static [tokens, channels] input/result and "
            "[channels, kernel] weight");
    if (getKernelSize() <= 0
        || weight.getDimSize(0) != input.getDimSize(1)
        || weight.getDimSize(1) != getKernelSize()
        || weight.getElementType() != input.getElementType())
        return emitOpError("weight shape or type does not match the input");
    if (!getCausal())
        return emitOpError("currently requires causal=true");
    if (getActivation() != "none" && getActivation() != "silu")
        return emitOpError("activation must be none or silu");
    return success();
}

LogicalResult GatedDeltaRuleOp::verify()
{
    const auto query = getQuery().getType();
    const auto key = getKey().getType();
    const auto value = getValue().getType();
    const auto decay = getDecay().getType();
    const auto beta = getBeta().getType();
    const auto state = getInitialState().getType();
    const auto output = getOutput().getType();
    const auto finalState = getFinalState().getType();
    if (!query.hasStaticShape() || !key.hasStaticShape()
        || !value.hasStaticShape() || !decay.hasStaticShape()
        || !beta.hasStaticShape() || !state.hasStaticShape()
        || !output.hasStaticShape() || !finalState.hasStaticShape()
        || query.getRank() != 2 || key.getRank() != 2
        || value.getRank() != 2 || decay.getRank() != 2
        || beta.getRank() != 2 || state.getRank() != 2
        || output.getRank() != 2 || finalState.getRank() != 2)
        return emitOpError("requires static rank-2 tensors");
    if (getHeads() <= 0 || getKeyDim() <= 0 || getValueDim() <= 0)
        return emitOpError("heads and head dimensions must be positive");
    const int64_t tokens = query.getDimSize(0);
    if (key.getShape() != query.getShape()
        || query.getDimSize(1) != getHeads() * getKeyDim()
        || value.getDimSize(0) != tokens
        || value.getDimSize(1) != getHeads() * getValueDim()
        || output.getShape() != value.getShape()
        || decay.getDimSize(0) != tokens
        || decay.getDimSize(1) != getHeads()
        || beta.getShape() != decay.getShape()
        || state.getDimSize(0) != getHeads() * getKeyDim()
        || state.getDimSize(1) != getValueDim()
        || finalState != state)
        return emitOpError("tensor shapes do not match the recurrent domain");
    if (query.getElementType() != key.getElementType()
        || query.getElementType() != value.getElementType()
        || query.getElementType() != output.getElementType()
        || (!query.getElementType().isF16()
            && !query.getElementType().isBF16()))
        return emitOpError("Q/K/V/output must use one 16-bit float type");
    if ((!state.getElementType().isF32() && !state.getElementType().isBF16())
        || decay.getElementType()!=state.getElementType()
        || beta.getElementType()!=state.getElementType())
        return emitOpError("decay, beta, and recurrent state must share FP32 or BF16 storage");
    return success();
}

LogicalResult ElementwiseOp::verify()
{
    if (getLhs().getType() != getRhs().getType()
        || getLhs().getType() != getResult().getType())
        return emitOpError("requires matching operand and result types");
    if (getKind() != "multiply" && getKind() != "add")
        return emitOpError("kind must be multiply or add");
    return success();
}

LogicalResult SwigluOp::verify()
{
    const auto input = getInput().getType();
    const auto gate = getGateWeight().getType();
    const auto up = getUpWeight().getType();
    const auto result = getResult().getType();
    if (input.getRank() != 2 || gate.getRank() != 2 || up.getRank() != 2
        || result.getRank() != 2 || !input.hasStaticShape() || !gate.hasStaticShape()
        || !up.hasStaticShape() || !result.hasStaticShape())
        return emitOpError("requires static rank-2 tensors");
    if (input.getDimSize(0) != getM() || input.getDimSize(1) != getK()
        || gate.getDimSize(0) != getK() || gate.getDimSize(1) != getN()
        || up.getShape() != gate.getShape() || result.getDimSize(0) != getM()
        || result.getDimSize(1) != getN())
        return emitOpError("tensor shapes do not match m, n, and k");
    if (!input.getElementType().isInteger(8) || !gate.getElementType().isInteger(8)
        || !up.getElementType().isInteger(8) || !result.getElementType().isInteger(8))
        return emitOpError("requires int8 inputs, weights, and output");
    if (!std::isfinite(getGateScale().convertToFloat())
        || !std::isfinite(getUpScale().convertToFloat())
        || !std::isfinite(getOutputScale().convertToFloat())
        || getOutputScale().convertToFloat() <= 0.0f)
        return emitOpError("requires finite scales and a positive output scale");
    return success();
}

LogicalResult MoeOp::verify()
{
    const auto hidden = getHidden().getType();
    const auto router = getRouter().getType();
    const auto gateUp = getGateUp().getType();
    const auto down = getDown().getType();
    const auto tensor = [](RankedTensorType type, ArrayRef<int64_t> shape, Type element) {
        return type.hasStaticShape() && type.getShape() == shape &&
               type.getElementType() == element;
    };
    if (!hidden.hasStaticShape() || hidden.getRank() != 2 ||
        hidden.getDimSize(0) <= 0 || hidden.getDimSize(1) <= 0 ||
        getResult().getType() != hidden)
        return emitOpError("requires matching nonempty static [T,H] hidden and result tensors");
    if (!router.hasStaticShape() || router.getRank() != 2 ||
        !down.hasStaticShape() || down.getRank() != 3)
        return emitOpError("requires static router [E,H] and expert down [E,H,F]");
    const auto experts = router.getDimSize(0);
    const auto width = hidden.getDimSize(1);
    const auto intermediate = down.getDimSize(2);
    const auto element = hidden.getElementType();
    if (experts <= 0 || intermediate <= 0 ||
        intermediate > std::numeric_limits<int64_t>::max() / 2 ||
        !tensor(router, {experts, width}, element) ||
        !tensor(gateUp, {experts, 2 * intermediate, width}, element) ||
        !tensor(down, {experts, width, intermediate}, element))
        return emitOpError("requires compatible router and SwiGLU expert weights");
    if ((getScoreFunction() != "softmax" && getScoreFunction() != "sigmoid") ||
        (getGroupReduce() != "none" && getGroupReduce() != "max" &&
         getGroupReduce() != "top2_sum") ||
        !std::isfinite(getRoutedScale().convertToDouble()) ||
        getRoutedScale().convertToDouble() <= 0)
        return emitOpError("invalid router score, group reduction, or scale");
    const auto groups = getGroupsAttr().getInt();
    const auto topGroups = getTopGroupsAttr().getInt();
    const auto k = getKAttr().getInt();
    if (groups <= 0 || experts % groups || topGroups <= 0 || topGroups > groups ||
        k <= 0 || k > experts / groups * topGroups ||
        (getGroupReduce() == "none" && (groups != 1 || topGroups != 1)) ||
        (getGroupReduce() == "top2_sum" && experts / groups < 2))
        return emitOpError("invalid expert Top-K or group configuration");

    // Extra operands are ordered as choice bias, shared gate/up, shared down,
    // and optional shared sigmoid gate.
    const auto params = getRoutingParameters();
    const auto shared = getSharedExpert();
    const bool gated = shared == "sigmoid";
    if (shared != "none" && shared != "add" && !gated)
        return emitOpError("invalid shared expert mode");
    const unsigned bias = getChoiceBias() ? 1 : 0;
    const unsigned sharedOperands = shared == "none" ? 0 : (gated ? 3 : 2);
    if (params.size() != bias + sharedOperands)
        return emitOpError("invalid number of choice bias or shared expert tensors");
    if (bias && !tensor(cast<RankedTensorType>(params[0].getType()),
                        {experts}, Float32Type::get(getContext())))
        return emitOpError("requires FP32 choice bias [E]");
    if (sharedOperands) {
        const auto sharedDown = cast<RankedTensorType>(params[bias + 1].getType());
        if (!sharedDown.hasStaticShape() || sharedDown.getRank() != 2 ||
            sharedDown.getDimSize(0) != width || sharedDown.getDimSize(1) <= 0 ||
            sharedDown.getDimSize(1) > std::numeric_limits<int64_t>::max() / 2 ||
            !tensor(sharedDown, {width, sharedDown.getDimSize(1)}, element) ||
            !tensor(cast<RankedTensorType>(params[bias].getType()),
                    {2 * sharedDown.getDimSize(1), width}, element) ||
            (gated && !tensor(cast<RankedTensorType>(params[bias + 2].getType()),
                              {1, width}, element)))
            return emitOpError("invalid shared expert or gate weights");
    }
    return success();
}

} // namespace ftlpu::compiler::kernel
