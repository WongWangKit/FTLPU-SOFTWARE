include "mlir/IR/OpBase.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

def KernelDialect : Dialect {
  let name = "ftlpu.kernel";
  let cppNamespace = "::ftlpu::compiler::kernel";
}

class FTLPU_Kernel_Op<string mnemonic, list<Trait> traits = []>
    : Op<KernelDialect, mnemonic, traits>;

def MatmulOp : FTLPU_Kernel_Op<"matmul", [Pure]> {
  let summary = "Matrix multiplication mapped to the LPU MXM unit";
  let arguments = (ins AnyRankedTensor:$lhs, AnyRankedTensor:$rhs,
                       I64Attr:$m, I64Attr:$n, I64Attr:$k,
                       StrAttr:$unit, F32Attr:$rhs_scale);
  let results = (outs AnyRankedTensor:$result);
  let builders = [
    OpBuilder<(ins "::mlir::Value":$lhs, "::mlir::Value":$rhs,
                   "::mlir::Type":$result_type, "int64_t":$m,
                   "int64_t":$n, "int64_t":$k), [{
      $_state.addOperands({lhs, rhs});
      $_state.addTypes(result_type);
      $_state.addAttribute("m", $_builder.getI64IntegerAttr(m));
      $_state.addAttribute("n", $_builder.getI64IntegerAttr(n));
      $_state.addAttribute("k", $_builder.getI64IntegerAttr(k));
      $_state.addAttribute("unit", $_builder.getStringAttr("MXM"));
      $_state.addAttribute("rhs_scale", $_builder.getF32FloatAttr(1.0f));
    }]>
  ];
  let hasVerifier = 1;
}

def BlockFp8QuantizeOp : FTLPU_Kernel_Op<"block_fp8_quantize", [Pure]> {
  let summary = "Dynamic BF16 to E4M3FN quantization per row and group of 32";
  let description = [{
    For each contiguous group of 32, take amax = max(max(abs(x)), 1e-4).
    The UE8M0 scale is the smallest power of two >= amax * float32(1/448).
    Divide by that scale, round to nearest even and saturate to finite E4M3FN.
    Both the quantized values and the runtime scales are observable.
  }];
  let arguments = (ins AnyRankedTensor:$input);
  let results = (outs AnyRankedTensor:$values, AnyRankedTensor:$scales);
  let assemblyFormat = "$input attr-dict `:` functional-type(operands, results)";
  let hasVerifier = 1;
}

def BlockFp8MatmulOp : FTLPU_Kernel_Op<"block_fp8_matmul", [Pure]> {
  let summary = "E4M3FN projection with per-row K32 and per-weight-tile E8M0 scales";
  let description = [{
    Values are stored as X[M,K] and W[N,K]. Each output is a sum in increasing
    K32 group order. Accumulate a 32-term dot in FP32 and apply the two
    corresponding power-of-two scales. Accumulate the groups in FP32 and
    round once to BF16. Exact BF16 expansion can precede each dot when
    equivalent under the target's floating-point and reduction rules.
  }];
  let arguments = (ins AnyRankedTensor:$lhs, AnyRankedTensor:$lhs_scales,
                       AnyRankedTensor:$weights, AnyRankedTensor:$weight_scales);
  let results = (outs AnyRankedTensor:$result);
  let assemblyFormat = "$lhs `,` $lhs_scales `,` $weights `,` $weight_scales attr-dict `:` functional-type(operands, results)";
  let hasVerifier = 1;
}

def BlockFp8ProjectionOp : FTLPU_Kernel_Op<"block_fp8_projection", [Pure]> {
  let summary = "Block-scaled FP8 weight projection with optional activation QDQ";
  let description = [{
    BF16 X[M,K], checkpoint E4M3FN W[N,K], and constant UE8M0 S[N/32,K/32].
    By default quantize X dynamically per row and K32 group with the
    block_fp8_qdq semantics. With quantize_activation=false, consume the
    original BF16 X directly. Dequantize weights at IW, compute each K32 partial in FP32,
    sum partials in K order in FP32, and round the final result to BF16.
  }];
  let arguments = (ins AnyRankedTensor:$input, AnyRankedTensor:$weights,
                       AnyRankedTensor:$weight_scales,
                       OptionalAttr<BoolAttr>:$quantize_activation);
  let results = (outs AnyRankedTensor:$result);
  let assemblyFormat = "$input `,` $weights `,` $weight_scales attr-dict `:` functional-type(operands, results)";
  let hasVerifier = 1;
}

def PackedFp4ProjectionOp : FTLPU_Kernel_Op<"packed_fp4_projection", [Pure]> {
  let summary = "BF16 projection with two E2M1 codes per byte and one UE8M0 scale per output row and K32";
  let arguments = (ins AnyRankedTensor:$input, AnyRankedTensor:$weights,
                       AnyRankedTensor:$scales);
  let results = (outs AnyRankedTensor:$result);
  let assemblyFormat = "$input `,` $weights `,` $scales attr-dict `:` functional-type(operands, results)";
  let hasVerifier = 1;
}

def BlockFp8ScaleOp : FTLPU_Kernel_Op<"block_fp8_scale", [Pure]> {
  let summary = "Compute the decoded E8M0 scale for each group of 32 finite BF16 values";
  let description = [{
    For each row return 2^ceil(log2(max(1e-4, max(abs(x))) / 448)).
    The result is the scale represented in FP32, used for E4M3FN activation
    quantization. Input and result shapes are [groups,32] and [groups,1].
  }];
  let arguments = (ins AnyRankedTensor:$input);
  let results = (outs AnyRankedTensor:$result);
  let assemblyFormat = "$input attr-dict `:` functional-type(operands, results)";
  let hasVerifier = 1;
}

def BlockFp8QdqOp : FTLPU_Kernel_Op<"block_fp8_qdq", [Pure]> {
  let summary = "Apply group-of-32 E4M3FN dynamic quantize/dequantize to BF16";
  let description = [{
    Scale each group of 32 finite BF16 inputs with the block_fp8_scale rule,
    quantize each normalized value to E4M3FN with round-to-nearest-even,
    then multiply by the group scale and round to BF16.
  }];
  let arguments = (ins AnyRankedTensor:$input);
  let results = (outs AnyRankedTensor:$result);
  let assemblyFormat = "$input attr-dict `:` functional-type(operands, results)";
  let hasVerifier = 1;
}

def BiasAddOp : FTLPU_Kernel_Op<"bias_add", [Pure]> {
  let summary = "Broadcast a rank-1 projection bias over matrix rows";
  let arguments = (ins AnyRankedTensor:$input, AnyRankedTensor:$bias);
  let results = (outs AnyRankedTensor:$result);
  let assemblyFormat = "$input `,` $bias attr-dict `:` functional-type(operands, results)";
  let hasVerifier = 1;
}

def LayerNormOp : FTLPU_Kernel_Op<"layer_norm", [Pure]> {
  let summary = "FP32 last-axis layer normalization with channel scale and shift";
  let arguments = (ins AnyRankedTensor:$input, AnyRankedTensor:$gain,
      AnyRankedTensor:$shift, F32Attr:$epsilon);
  let results = (outs AnyRankedTensor:$result);
  let assemblyFormat = "$input `,` $gain `,` $shift attr-dict `:` functional-type(operands, results)";
  let hasVerifier = 1;
}

def GridRotaryRmsNormOp : FTLPU_Kernel_Op<"grid_rotary_rms_norm", [Pure]> {
  let summary = "Full-width RMSNorm followed by per-head adjacent-pair T/H/W rotation";
  let arguments = (ins AnyRankedTensor:$input, AnyRankedTensor:$gamma,
      I64Attr:$head_dim, DenseI64ArrayAttr:$grid, F32Attr:$epsilon, F32Attr:$theta);
  let results = (outs AnyRankedTensor:$result);
  let assemblyFormat = "$input `,` $gamma attr-dict `:` functional-type(operands, results)";
  let hasVerifier = 1;
}

def HcMixesOp : FTLPU_Kernel_Op<"hc_mixes", [Pure]> {
  let summary = "Hyper-connection coefficients from a BF16 residual stream";
  let description = [{
    X[T,H,D], W[H*(H+2),H*D], scale[3], base[H*(H+2)] are BF16.
    Normalize the FP32 projection by the flattened input RMS. Round this
    normalized projection to BF16, then compute sigmoid gates and the
    specified full Sinkhorn iteration in FP32. Return BF16 pre[T,H],
    post[T,H], comb[T,H,H] and normalized projection[T,H*(H+2)].
    pre belongs to the next sublayer; the current hc_pre receives its own
    incoming coefficient tensor. No model computation runs on the host.
  }];
  let arguments = (ins AnyRankedTensor:$input, AnyRankedTensor:$weight,
      AnyRankedTensor:$scale, AnyRankedTensor:$base,
      I64Attr:$iterations, F32Attr:$epsilon, F32Attr:$norm_epsilon);
  let results = (outs AnyRankedTensor:$pre, AnyRankedTensor:$post,
      AnyRankedTensor:$comb, AnyRankedTensor:$projection);
  let hasVerifier = 1;
}

def EngramGateOp : FTLPU_Kernel_Op<"engram_gate", [Pure]> {
  let summary = "Context-normalized Engram gate and four-stream residual update";
  let arguments = (ins AnyRankedTensor:$input, AnyRankedTensor:$key,
      AnyRankedTensor:$value, AnyRankedTensor:$q_weight, AnyRankedTensor:$k_weight,
      F32Attr:$epsilon, F32Attr:$clamp_min);
  let results = (outs AnyRankedTensor:$result, AnyRankedTensor:$gate);
  let hasVerifier = 1;
}

def CsaCompressorOp : FTLPU_Kernel_Op<"csa_compressor", [Pure]> {
  let summary = "Ratio-two learned CSA pooling with explicit FP32 pending state";
  let description = [{
    BF16 time-major X[T*B,D] and BF16 Wkv/Wgate[H,D] project to FP32.
    Adjacent tokens of each request are pooled with a per-channel softmax.
    Pooling remains FP32, then rounds to BF16 before ordinary RMSNorm.
    start_pos mod 2 describes whether pending_kv/score[B,H] are valid.
    Output pending state is valid iff (start_pos+T) mod 2 is one; its
    payload is unspecified otherwise. Outputs precede RoPE and cache QDQ.
  }];
  let arguments = (ins AnyRankedTensor:$input, AnyRankedTensor:$kv_weight,
      AnyRankedTensor:$gate_weight, AnyRankedTensor:$norm_weight,
      AnyRankedTensor:$pending_kv, AnyRankedTensor:$pending_score,
      I64Attr:$start_pos, F32Attr:$epsilon);
  let results = (outs AnyRankedTensor:$result, AnyRankedTensor:$next_kv,
      AnyRankedTensor:$next_score, AnyRankedTensor:$projected_kv,
      AnyRankedTensor:$projected_score, AnyRankedTensor:$pooled);
  let hasVerifier = 1;
}

def IndexerScoresOp : FTLPU_Kernel_Op<"indexer_scores", [Pure]> {
  let summary = "BF16 multi-head rectified index scores with learned head weights";
  let arguments = (ins AnyRankedTensor:$query, AnyRankedTensor:$key,
      AnyRankedTensor:$head_weights);
  let results = (outs AnyRankedTensor:$result);
  let hasVerifier = 1;
}

def PositionTopKOp : FTLPU_Kernel_Op<"position_topk", [Pure]> {
  let summary = "Causal top-k scores, returning position-sorted exact FP32 indices";
  let description = [{
    Scores[T,C] are finite BF16 or FP32, strictly greater than -FLT_MAX
    (reserved for masked entries). Query t sees positions strictly
    below min(C,(query_position+t+1)/compress_ratio). Select min(k,C)
    entries, sort selected positions numerically, and replace unreachable
    entries by -1; reachable indices have offset added. Tied scores may
    select either position. FP32 indices are exact within the verified
    index domain; they are not yet an integer dynamic-gather address ABI.
  }];
  let arguments = (ins AnyRankedTensor:$scores, I64Attr:$k,
      I64Attr:$query_position, I64Attr:$compress_ratio, I64Attr:$offset);
  let results = (outs AnyRankedTensor:$result);
  let hasVerifier = 1;
}

def CandidateBlockMaskOp : FTLPU_Kernel_Op<"candidate_block_mask", [Pure]> {
  let summary = "Causal per-block maximum ranking, with the newest block pinned";
  let arguments = (ins AnyRankedTensor:$scores, I64Attr:$block_size,
      I64Attr:$keep_blocks, I64Attr:$query_position);
  let results = (outs AnyRankedTensor:$result);
  let hasVerifier = 1;
}

def HcPreOp : FTLPU_Kernel_Op<"hc_pre", [Pure]> {
  let summary = "BF16 residual stream weighted collapse with FP32 accumulation";
  let arguments = (ins AnyRankedTensor:$input, AnyRankedTensor:$pre);
  let results = (outs AnyRankedTensor:$result);
  let hasVerifier = 1;
}

def HcPostOp : FTLPU_Kernel_Op<"hc_post", [Pure]> {
  let summary = "BF16 sublayer output expansion and residual mixing";
  let description = [{
    Y[T,D], residual[T,H,D], post[T,H], comb[T,H,H] -> output[T,H,D].
    output[t,j,d] = post[t,j]*Y[t,d] + sum_i comb[t,i,j]*residual[t,i,d].
    Products and sums are FP32; the final result is BF16 RNE.
  }];
  let arguments = (ins AnyRankedTensor:$input, AnyRankedTensor:$residual,
      AnyRankedTensor:$post, AnyRankedTensor:$comb);
  let results = (outs AnyRankedTensor:$result);
  let hasVerifier = 1;
}

def ReshapeOp : FTLPU_Kernel_Op<"reshape", [Pure]> {
  let summary = "Logical tensor reshape preserved in LPU Kernel IR";
  let arguments = (ins AnyRankedTensor:$input);
  let results = (outs AnyRankedTensor:$result);
  let assemblyFormat = "$input attr-dict `:` functional-type(operands, results)";
  let hasVerifier = 1;
}

def SliceRowsOp : FTLPU_Kernel_Op<"slice_rows", [Pure]> {
  let summary = "Contiguous row interval of a matrix";
  let arguments = (ins AnyRankedTensor:$input, I64Attr:$offset);
  let results = (outs AnyRankedTensor:$result);
}

def UpdateRowsOp : FTLPU_Kernel_Op<"update_rows", [Pure]> {
  let summary = "Functional replacement of a statically positioned tensor row range";
  let description = [{
    Replace input[offset:offset+update.rows,:] with update and preserve all
    other rows. BF16/FP32 matrices have a channel width divisible by 32.
    This expresses a logical cache/state update, not an in-place
    alias guarantee. The compiler selects storage and transport; consumers
    may read the original producer addresses without an archive copy.
  }];
  let arguments = (ins AnyRankedTensor:$input, AnyRankedTensor:$update,
      I64Attr:$offset);
  let results = (outs AnyRankedTensor:$result);
  let hasVerifier = 1;
}

def IndexedViewOp : FTLPU_Kernel_Op<"indexed_view", [Pure]> {
  let summary = "Logical gather/concatenation view, with no physical storage";
  let arguments = (ins Variadic<AnyRankedTensor>:$inputs,
      DenseI64ArrayAttr:$sources, DenseI64ArrayAttr:$indices);
  let results = (outs AnyRankedTensor:$result);
  let hasVerifier = 1;
}

def VideoPatchesOp : FTLPU_Kernel_Op<"video_patches", [Pure]> {
  let summary = "Pack CTHW convolution patches or unpack pixel-major prediction patches";
  let arguments = (ins AnyRankedTensor:$input, DenseI64ArrayAttr:$grid,
      DenseI64ArrayAttr:$patch, BoolAttr:$unpack);
  let results = (outs AnyRankedTensor:$result);
}

def TimeFourierOp : FTLPU_Kernel_Op<"time_fourier", [Pure]> {
  let summary = "FP32 Fourier features of dynamic diffusion timesteps in [0,1000]";
  let arguments = (ins AnyRankedTensor:$input);
  let results = (outs AnyRankedTensor:$result);
}

def CausalVideoWindowsOp : FTLPU_Kernel_Op<"causal_video_windows", [Pure]> {
  let summary = "Stride-one causal THWC windows and trailing time history";
  let arguments = (ins AnyRankedTensor:$history, AnyRankedTensor:$frames,
      DenseI64ArrayAttr:$kernel);
  let results = (outs AnyRankedTensor:$windows, AnyRankedTensor:$next_history);
}

def TransposeOp : FTLPU_Kernel_Op<"transpose", [Pure]> {
  let summary = "Logical tensor permutation preserved for layout planning";
  let arguments = (ins AnyRankedTensor:$input, DenseI64ArrayAttr:$permutation);
  let results = (outs AnyRankedTensor:$result);
  let assemblyFormat = "$input attr-dict `:` functional-type(operands, results)";
  let hasVerifier = 1;
}

def RopeOp : FTLPU_Kernel_Op<"rope", [Pure]> {
  let summary = "Rotary positional embedding over one Q or K tensor";
  let arguments = (ins AnyRankedTensor:$input, I64Attr:$heads,
      I64Attr:$head_dim, F32Attr:$theta);
  let results = (outs AnyRankedTensor:$result);
  let assemblyFormat = "$input attr-dict `:` functional-type(operands, results)";
  let hasVerifier = 1;
}

def MultiAxisRopeOp : FTLPU_Kernel_Op<"multi_axis_rope", [Pure]> {
  let summary = "Half-split BF16 rotation with packed per-token axis coordinates";
  let arguments = (ins AnyRankedTensor:$input, AnyRankedTensor:$positions,
      I64Attr:$frequencies_per_axis, F32Attr:$theta);
  let results = (outs AnyRankedTensor:$result);
  let assemblyFormat = "$input `,` $positions attr-dict `:` functional-type(operands, results)";
  let hasVerifier = 1;
}

def GqaBroadcastOp : FTLPU_Kernel_Op<"gqa_broadcast", [Pure]> {
  let summary = "Broadcast KV heads to query heads for grouped-query attention";
  let arguments = (ins AnyRankedTensor:$input, I64Attr:$query_heads,
      I64Attr:$kv_heads);
  let results = (outs AnyRankedTensor:$result);
  let assemblyFormat = "$input attr-dict `:` functional-type(operands, results)";
  let hasVerifier = 1;
}

def BatchMatmulOp : FTLPU_Kernel_Op<"batch_matmul", [Pure]> {
  let summary = "Rank-3 batched matrix multiplication";
  let arguments = (ins AnyRankedTensor:$lhs, AnyRankedTensor:$rhs,
      BoolAttr:$transpose_rhs, StrAttr:$role);
  let results = (outs AnyRankedTensor:$result);
  let assemblyFormat = "$lhs `,` $rhs attr-dict `:` functional-type(operands, results)";
  let hasVerifier = 1;
}

def FlashAttentionOp : FTLPU_Kernel_Op<"flash_attention", [Pure]> {
  let summary = "Grouped scaled dot-product attention, tiled with online softmax";
  let arguments = (ins AnyRankedTensor:$query, AnyRankedTensor:$key,
      AnyRankedTensor:$value, F32Attr:$scale, BoolAttr:$causal,
      I64Attr:$query_position);
  let results = (outs AnyRankedTensor:$result);
  let assemblyFormat = "$query `,` $key `,` $value attr-dict `:` functional-type(operands, results)";
  let hasVerifier = 1;
}

def DenseAttentionOp : FTLPU_Kernel_Op<"dense_attention", [Pure]> {
  let summary = "Grouped scaled dot-product attention through the native dense schedule";
  let arguments = (ins AnyRankedTensor:$query, AnyRankedTensor:$key,
      AnyRankedTensor:$value, F32Attr:$scale, BoolAttr:$causal,
      I64Attr:$query_position);
  let results = (outs AnyRankedTensor:$result);
  let assemblyFormat = "$query `,` $key `,` $value attr-dict `:` functional-type(operands, results)";
  let hasVerifier = 1;
}

def AttentionCoreOp : FTLPU_Kernel_Op<"attention_core", [Pure]> {
  let summary = "Single-request native dense attention with flattened head dimensions";
  let arguments = (ins AnyRankedTensor:$query, AnyRankedTensor:$key,
      AnyRankedTensor:$value, Optional<AnyRankedTensor>:$sink_values, DictionaryAttr:$config,
      OptionalAttr<DictionaryAttr>:$memory_plan);
  let results = (outs AnyRankedTensor:$result);
  let assemblyFormat = "$query `,` $key `,` $value (`sink` $sink_values^)? attr-dict `:` functional-type(operands, results)";
  let hasVerifier = 1;
}

def IndexerScoreOp : FTLPU_Kernel_Op<"indexer_score", [Pure]> {
  let summary = "FP32 weighted sum of rectified query/key dots";
  let arguments = (ins AnyRankedTensor:$query, AnyRankedTensor:$keys,
                       AnyRankedTensor:$head_weights);
  let results = (outs AnyRankedTensor:$scores);
  let assemblyFormat = "$query `,` $keys `,` $head_weights attr-dict `:` functional-type(operands, results)";
  let hasVerifier = 1;
}

def Top512IndicesOp : FTLPU_Kernel_Op<"top512_indices", [Pure]> {
  let summary = "Select up to 512 score positions and return them in ascending order";
  let description = [{
    Higher scores win, and lower original positions win ties. Inputs have no
    NaNs. The result contains the original (nonnegative) positions as i32.
  }];
  let arguments = (ins AnyRankedTensor:$scores);
  let results = (outs AnyRankedTensor:$indices);
  let assemblyFormat = "$scores attr-dict `:` functional-type(operands, results)";
  let hasVerifier = 1;
}

def SoftmaxOp : FTLPU_Kernel_Op<"softmax", [Pure]> {
  let summary = "Row softmax with optional causal masking";
  let arguments = (ins AnyRankedTensor:$input, I64Attr:$axis,
      F32Attr:$scale, BoolAttr:$causal);
  let results = (outs AnyRankedTensor:$result);
  let assemblyFormat = "$input attr-dict `:` functional-type(operands, results)";
  let hasVerifier = 1;
}

def L2NormOp : FTLPU_Kernel_Op<"l2_norm", [Pure]> {
  let summary = "scale * input * rsqrt(sum(input squared) + epsilon)";
  let arguments = (ins AnyRankedTensor:$input, I64Attr:$axis,
      F32Attr:$epsilon, F32Attr:$scale);
  let results = (outs AnyRankedTensor:$result);
  let assemblyFormat = "$input attr-dict `:` functional-type(operands, results)";
  let hasVerifier = 1;
}

def RmsNormOp : FTLPU_Kernel_Op<"rms_norm", [Pure]> {
  let summary = "Root-mean-square normalization over one tensor axis";
  let arguments = (ins AnyRankedTensor:$input, AnyRankedTensor:$weight,
      I64Attr:$axis, F32Attr:$epsilon);
  let results = (outs AnyRankedTensor:$result);
  let assemblyFormat = "$input `,` $weight attr-dict `:` functional-type(operands, results)";
  let hasVerifier = 1;
}

def SigmoidMultiplyOp : FTLPU_Kernel_Op<"sigmoid_multiply", [Pure]> {
  let summary = "Elementwise input times sigmoid(gate)";
  let arguments = (ins AnyRankedTensor:$input, AnyRankedTensor:$gate);
  let results = (outs AnyRankedTensor:$result);
  let assemblyFormat = "$input `,` $gate attr-dict `:` functional-type(operands, results)";
}

def SwishOp : FTLPU_Kernel_Op<"swish", [Pure]> {
  let summary = "Elementwise x times sigmoid(x) activation";
  let arguments = (ins AnyRankedTensor:$input);
  let results = (outs AnyRankedTensor:$result);
  let assemblyFormat = "$input attr-dict `:` functional-type(operands, results)";
  let hasVerifier = 1;
}

def ScaledMatvecOp : FTLPU_Kernel_Op<"scaled_matvec", [Pure]> {
  let summary = "Grouped matrix scaling with retained matrix and vector contraction";
  let description = [{
    Matrix is [groups * columns, reduction], vector is [groups, reduction],
    and scale is [1, scale_groups]. Returns scale[group_offset + group] * matrix and its
    contraction with vector over reduction. Both results are observable.
    This storage orientation permits streaming scaled columns into MXM IW.
    Optional epilogue operands (value, coefficient) return
    coefficient[group_offset + group] * (value - product).
    A second optional epilogue result retains the rank-one update:
    updated[group, column, reduction] = scaled + correction * vector.
    With a third epilogue operand (readout vector), return a third epilogue
    result contracting the updated matrix with that vector over reduction.
  }];
  let arguments = (ins AnyRankedTensor:$matrix, AnyRankedTensor:$scale,
                       AnyRankedTensor:$vector, Variadic<AnyRankedTensor>:$epilogue,
                       DefaultValuedAttr<I64Attr, "0">:$group_offset);
  let results = (outs AnyRankedTensor:$scaled, AnyRankedTensor:$product,
                      Variadic<AnyRankedTensor>:$correction);
  let assemblyFormat = "$matrix `,` $scale `,` $vector (`epilogue` `(` $epilogue^ `)`)? attr-dict `:` functional-type(operands, results)";
  let hasVerifier = 1;
}

def VectorAluOp : FTLPU_Kernel_Op<"vector_alu", [Pure]> {
  let summary = "Generic scalar-broadcast vector arithmetic and row reduction";
  let arguments = (ins AnyRankedTensor:$lhs, AnyRankedTensor:$rhs,
      StrAttr:$kind, BoolAttr:$use_immediate, F32Attr:$immediate,
      BoolAttr:$reduce);
  let results = (outs AnyRankedTensor:$result);
  let assemblyFormat = "$lhs `,` $rhs attr-dict `:` functional-type(operands, results)";
  let hasVerifier = 1;
}

def DepthwiseConv1DOp : FTLPU_Kernel_Op<"depthwise_conv1d", [Pure]> {
  let summary = "Channel-wise causal one-dimensional convolution";
  let description = [{
    A model-independent depthwise convolution over a [tokens, channels]
    tensor.  Each channel owns one kernel and no cross-channel reduction is
    performed.  Causal mode supplies zeros before the first token.
  }];
  let arguments = (ins AnyRankedTensor:$input, AnyRankedTensor:$weight,
      I64Attr:$kernel_size, BoolAttr:$causal, StrAttr:$activation);
  let results = (outs AnyRankedTensor:$result);
  let assemblyFormat = "$input `,` $weight attr-dict `:` functional-type(operands, results)";
  let hasVerifier = 1;
}

def GatedDeltaRuleOp : FTLPU_Kernel_Op<"gated_delta_rule", [Pure]> {
  let summary = "Stateful recurrent gated delta-rule scan";
  let description = [{
    A model-independent recurrent linear-attention primitive. Query and key
    are normalized before this operation; decay contains the multiplicative
    state coefficient. The operation returns both token outputs and the final
    FP32 state so prefill and decode use the same state ABI.
  }];
  let arguments = (ins AnyRankedTensor:$query, AnyRankedTensor:$key,
      AnyRankedTensor:$value, AnyRankedTensor:$decay,
      AnyRankedTensor:$beta, AnyRankedTensor:$initial_state,
      I64Attr:$heads, I64Attr:$key_dim, I64Attr:$value_dim);
  let results = (outs AnyRankedTensor:$output,
      AnyRankedTensor:$final_state);
  let assemblyFormat = "$query `,` $key `,` $value `,` $decay `,` $beta `,` $initial_state attr-dict `:` functional-type(operands, results)";
  let hasVerifier = 1;
}

def ElementwiseOp : FTLPU_Kernel_Op<"elementwise", [Pure]> {
  let summary = "Binary elementwise operation";
  let arguments = (ins AnyRankedTensor:$lhs, AnyRankedTensor:$rhs,
      StrAttr:$kind);
  let results = (outs AnyRankedTensor:$result);
  let assemblyFormat = "$lhs `,` $rhs attr-dict `:` functional-type(operands, results)";
  let hasVerifier = 1;
}

def SwigluOp : FTLPU_Kernel_Op<"swiglu", [Pure]> {
  let summary = "Two MXM projections followed by a quantized VXM SwiGLU";
  let arguments = (ins AnyRankedTensor:$input, AnyRankedTensor:$gate_weight,
      AnyRankedTensor:$up_weight, I64Attr:$m, I64Attr:$n, I64Attr:$k,
      F32Attr:$gate_scale, F32Attr:$up_scale, F32Attr:$output_scale,
      I64Attr:$output_zero_point);
  let results = (outs AnyRankedTensor:$result);
  let builders = [OpBuilder<(ins "::mlir::Value":$input,
      "::mlir::Value":$gate_weight, "::mlir::Value":$up_weight,
      "::mlir::Type":$result_type, "int64_t":$m, "int64_t":$n,
      "int64_t":$k, "float":$gate_scale, "float":$up_scale,
      "float":$output_scale, "int64_t":$output_zero_point), [{
    $_state.addOperands({input, gate_weight, up_weight});
    $_state.addTypes(result_type);
    $_state.addAttribute("m", $_builder.getI64IntegerAttr(m));
    $_state.addAttribute("n", $_builder.getI64IntegerAttr(n));
    $_state.addAttribute("k", $_builder.getI64IntegerAttr(k));
    $_state.addAttribute("gate_scale", $_builder.getF32FloatAttr(gate_scale));
    $_state.addAttribute("up_scale", $_builder.getF32FloatAttr(up_scale));
    $_state.addAttribute("output_scale", $_builder.getF32FloatAttr(output_scale));
    $_state.addAttribute("output_zero_point", $_builder.getI64IntegerAttr(output_zero_point));
  }] >];
  let assemblyFormat = "$input `,` $gate_weight `,` $up_weight attr-dict `:` functional-type(operands, results)";
  let hasVerifier = 1;
}

def MoeOp : FTLPU_Kernel_Op<"moe", [Pure]> {
  let summary = "Inference routing, expert dispatch, and token-major merge";
  let arguments = (ins AnyRankedTensor:$hidden, AnyRankedTensor:$router,
      AnyRankedTensor:$gate_up, AnyRankedTensor:$down,
      Variadic<AnyRankedTensor>:$routing_parameters,
      I64Attr:$k, StrAttr:$score_function, StrAttr:$group_reduce,
      I64Attr:$groups, I64Attr:$top_groups, BoolAttr:$choice_bias,
      BoolAttr:$normalize, F32Attr:$routed_scale, StrAttr:$shared_expert);
  let results = (outs AnyRankedTensor:$result);
  let hasVerifier = 1;
}
