// Fixed W8A16 fixture from qwen2_5_1_5b_decode_reference_test.make_fixture.
// The seven dequantization scales are part of the compiled native parameters.
module {
  func.func @qwen2_5_1_5b_decoder_layer_seq32(%arg0: tensor<32x1536xbf16>, %arg1: tensor<1536xbf16>, %arg2: tensor<1536x1536xi8>, %arg3: tensor<1536x256xi8>, %arg4: tensor<1536x256xi8>, %arg5: tensor<1536x1536xi8>, %arg6: tensor<1536xbf16>, %arg7: tensor<256xbf16>, %arg8: tensor<256xbf16>, %arg9: tensor<1536xbf16>, %arg10: tensor<1536x8960xi8>, %arg11: tensor<1536x8960xi8>, %arg12: tensor<8960x1536xi8>) -> tensor<32x1536xbf16> {
    %0 = ftlpu.kernel.rms_norm %arg0, %arg1 {axis = -1 : i64, epsilon = 9.99999997E-7 : f32} : (tensor<32x1536xbf16>, tensor<1536xbf16>) -> tensor<32x1536xbf16>
    %1 = "ftlpu.kernel.matmul"(%0, %arg2) <{k = 1536 : i64, m = 32 : i64, n = 1536 : i64, rhs_scale = 0.0078125 : f32, unit = "MXM"}> : (tensor<32x1536xbf16>, tensor<1536x1536xi8>) -> tensor<32x1536xbf16>
    %2 = "ftlpu.kernel.matmul"(%0, %arg3) <{k = 1536 : i64, m = 32 : i64, n = 256 : i64, rhs_scale = 0.009765625 : f32, unit = "MXM"}> : (tensor<32x1536xbf16>, tensor<1536x256xi8>) -> tensor<32x256xbf16>
    %3 = "ftlpu.kernel.matmul"(%0, %arg4) <{k = 1536 : i64, m = 32 : i64, n = 256 : i64, rhs_scale = 0.01171875 : f32, unit = "MXM"}> : (tensor<32x1536xbf16>, tensor<1536x256xi8>) -> tensor<32x256xbf16>
    %4 = ftlpu.kernel.bias_add %1, %arg6 : (tensor<32x1536xbf16>, tensor<1536xbf16>) -> tensor<32x1536xbf16>
    %5 = ftlpu.kernel.bias_add %2, %arg7 : (tensor<32x256xbf16>, tensor<256xbf16>) -> tensor<32x256xbf16>
    %6 = ftlpu.kernel.bias_add %3, %arg8 : (tensor<32x256xbf16>, tensor<256xbf16>) -> tensor<32x256xbf16>
    %7 = ftlpu.kernel.reshape %4 : (tensor<32x1536xbf16>) -> tensor<32x12x128xbf16>
    %8 = ftlpu.kernel.reshape %5 : (tensor<32x256xbf16>) -> tensor<32x2x128xbf16>
    %9 = ftlpu.kernel.reshape %6 : (tensor<32x256xbf16>) -> tensor<32x2x128xbf16>
    %10 = ftlpu.kernel.rope %7 {attention_factor = 1.000000e+00 : f32, head_dim = 128 : i64, heads = 12 : i64, rotary_dim = 128 : i64, theta = 1.000000e+06 : f32} : (tensor<32x12x128xbf16>) -> tensor<32x12x128xbf16>
    %11 = ftlpu.kernel.rope %8 {attention_factor = 1.000000e+00 : f32, head_dim = 128 : i64, heads = 2 : i64, rotary_dim = 128 : i64, theta = 1.000000e+06 : f32} : (tensor<32x2x128xbf16>) -> tensor<32x2x128xbf16>
    %12 = ftlpu.kernel.gqa_broadcast %11 {kv_heads = 2 : i64, query_heads = 12 : i64} : (tensor<32x2x128xbf16>) -> tensor<32x12x128xbf16>
    %13 = ftlpu.kernel.gqa_broadcast %9 {kv_heads = 2 : i64, query_heads = 12 : i64} : (tensor<32x2x128xbf16>) -> tensor<32x12x128xbf16>
    %14 = ftlpu.kernel.transpose %10 {permutation = array<i64: 1, 0, 2>} : (tensor<32x12x128xbf16>) -> tensor<12x32x128xbf16>
    %15 = ftlpu.kernel.transpose %12 {permutation = array<i64: 1, 0, 2>} : (tensor<32x12x128xbf16>) -> tensor<12x32x128xbf16>
    %16 = ftlpu.kernel.transpose %13 {permutation = array<i64: 1, 0, 2>} : (tensor<32x12x128xbf16>) -> tensor<12x32x128xbf16>
    %17 = ftlpu.kernel.batch_matmul %14, %15 {role = "qk", transpose_rhs = true} : (tensor<12x32x128xbf16>, tensor<12x32x128xbf16>) -> tensor<12x32x32xbf16>
    %18 = ftlpu.kernel.softmax %17 {axis = -1 : i64, causal = true, scale = 0.0883883461 : f32} : (tensor<12x32x32xbf16>) -> tensor<12x32x32xbf16>
    %19 = ftlpu.kernel.batch_matmul %18, %16 {role = "pv", transpose_rhs = false} : (tensor<12x32x32xbf16>, tensor<12x32x128xbf16>) -> tensor<12x32x128xbf16>
    %20 = ftlpu.kernel.transpose %19 {permutation = array<i64: 1, 0, 2>} : (tensor<12x32x128xbf16>) -> tensor<32x12x128xbf16>
    %21 = ftlpu.kernel.reshape %20 : (tensor<32x12x128xbf16>) -> tensor<32x1536xbf16>
    %22 = "ftlpu.kernel.matmul"(%21, %arg5) <{k = 1536 : i64, m = 32 : i64, n = 1536 : i64, rhs_scale = 0.0068359375 : f32, unit = "MXM"}> : (tensor<32x1536xbf16>, tensor<1536x1536xi8>) -> tensor<32x1536xbf16>
    %23 = ftlpu.kernel.elementwise %arg0, %22 {kind = "add"} : (tensor<32x1536xbf16>, tensor<32x1536xbf16>) -> tensor<32x1536xbf16>
    %24 = ftlpu.kernel.rms_norm %23, %arg9 {axis = -1 : i64, epsilon = 9.99999997E-7 : f32} : (tensor<32x1536xbf16>, tensor<1536xbf16>) -> tensor<32x1536xbf16>
    %25 = "ftlpu.kernel.matmul"(%24, %arg10) <{k = 1536 : i64, m = 32 : i64, n = 8960 : i64, rhs_scale = 0.005859375 : f32, unit = "MXM"}> : (tensor<32x1536xbf16>, tensor<1536x8960xi8>) -> tensor<32x8960xf32>
    %26 = "ftlpu.kernel.matmul"(%24, %arg11) <{k = 1536 : i64, m = 32 : i64, n = 8960 : i64, rhs_scale = 0.0048828125 : f32, unit = "MXM"}> : (tensor<32x1536xbf16>, tensor<1536x8960xi8>) -> tensor<32x8960xf32>
    %27 = ftlpu.kernel.swish %25 : (tensor<32x8960xf32>) -> tensor<32x8960xf32>
    %28 = ftlpu.kernel.elementwise %27, %26 {kind = "multiply"} : (tensor<32x8960xf32>, tensor<32x8960xf32>) -> tensor<32x8960xf32>
    %29 = "ftlpu.kernel.matmul"(%28, %arg12) <{k = 8960 : i64, m = 32 : i64, n = 1536 : i64, rhs_scale = 0.00390625 : f32, unit = "MXM"}> : (tensor<32x8960xf32>, tensor<8960x1536xi8>) -> tensor<32x1536xbf16>
    %30 = ftlpu.kernel.elementwise %23, %29 {kind = "add"} : (tensor<32x1536xbf16>, tensor<32x1536xbf16>) -> tensor<32x1536xbf16>
    return %30 : tensor<32x1536xbf16>
  }
}
