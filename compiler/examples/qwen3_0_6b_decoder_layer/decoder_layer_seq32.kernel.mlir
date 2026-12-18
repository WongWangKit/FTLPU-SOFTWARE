module {
  func.func @qwen3_0_6b_decoder_layer_seq32(%arg0: tensor<32x1024xbf16>, %arg1: tensor<1024xbf16>, %arg2: tensor<1024x2048xi8>, %arg3: tensor<1024x1024xi8>, %arg4: tensor<1024x1024xi8>, %arg5: tensor<2048x1024xi8>, %arg6: tensor<128xbf16>, %arg7: tensor<128xbf16>, %arg8: tensor<1024xbf16>, %arg9: tensor<1024x3072xi8>, %arg10: tensor<1024x3072xi8>, %arg11: tensor<3072x1024xi8>) -> tensor<32x1024xbf16> {
    %0 = ftlpu.kernel.rms_norm %arg0, %arg1 {axis = -1 : i64, epsilon = 9.99999997E-7 : f32} : (tensor<32x1024xbf16>, tensor<1024xbf16>) -> tensor<32x1024xbf16>
    %1 = "ftlpu.kernel.matmul"(%0, %arg2) <{k = 1024 : i64, m = 32 : i64, n = 2048 : i64, rhs_scale = 1.000000e+00 : f32, unit = "MXM"}> : (tensor<32x1024xbf16>, tensor<1024x2048xi8>) -> tensor<32x2048xbf16>
    %2 = "ftlpu.kernel.matmul"(%0, %arg3) <{k = 1024 : i64, m = 32 : i64, n = 1024 : i64, rhs_scale = 1.000000e+00 : f32, unit = "MXM"}> : (tensor<32x1024xbf16>, tensor<1024x1024xi8>) -> tensor<32x1024xbf16>
    %3 = "ftlpu.kernel.matmul"(%0, %arg4) <{k = 1024 : i64, m = 32 : i64, n = 1024 : i64, rhs_scale = 1.000000e+00 : f32, unit = "MXM"}> : (tensor<32x1024xbf16>, tensor<1024x1024xi8>) -> tensor<32x1024xbf16>
    %4 = ftlpu.kernel.reshape %1 : (tensor<32x2048xbf16>) -> tensor<512x128xbf16>
    %5 = ftlpu.kernel.rms_norm %4, %arg6 {axis = -1 : i64, epsilon = 9.99999997E-7 : f32} : (tensor<512x128xbf16>, tensor<128xbf16>) -> tensor<512x128xbf16>
    %6 = ftlpu.kernel.reshape %5 : (tensor<512x128xbf16>) -> tensor<32x16x128xbf16>
    %7 = ftlpu.kernel.reshape %2 : (tensor<32x1024xbf16>) -> tensor<256x128xbf16>
    %8 = ftlpu.kernel.rms_norm %7, %arg7 {axis = -1 : i64, epsilon = 9.99999997E-7 : f32} : (tensor<256x128xbf16>, tensor<128xbf16>) -> tensor<256x128xbf16>
    %9 = ftlpu.kernel.reshape %8 : (tensor<256x128xbf16>) -> tensor<32x8x128xbf16>
    %10 = ftlpu.kernel.reshape %3 : (tensor<32x1024xbf16>) -> tensor<32x8x128xbf16>
    %11 = ftlpu.kernel.rope %6 {attention_factor = 1.000000e+00 : f32, head_dim = 128 : i64, heads = 16 : i64, rotary_dim = 128 : i64, theta = 1.000000e+06 : f32} : (tensor<32x16x128xbf16>) -> tensor<32x16x128xbf16>
    %12 = ftlpu.kernel.rope %9 {attention_factor = 1.000000e+00 : f32, head_dim = 128 : i64, heads = 8 : i64, rotary_dim = 128 : i64, theta = 1.000000e+06 : f32} : (tensor<32x8x128xbf16>) -> tensor<32x8x128xbf16>
    %13 = ftlpu.kernel.gqa_broadcast %12 {kv_heads = 8 : i64, query_heads = 16 : i64} : (tensor<32x8x128xbf16>) -> tensor<32x16x128xbf16>
    %14 = ftlpu.kernel.gqa_broadcast %10 {kv_heads = 8 : i64, query_heads = 16 : i64} : (tensor<32x8x128xbf16>) -> tensor<32x16x128xbf16>
    %15 = ftlpu.kernel.transpose %11 {permutation = array<i64: 1, 0, 2>} : (tensor<32x16x128xbf16>) -> tensor<16x32x128xbf16>
    %16 = ftlpu.kernel.transpose %13 {permutation = array<i64: 1, 0, 2>} : (tensor<32x16x128xbf16>) -> tensor<16x32x128xbf16>
    %17 = ftlpu.kernel.transpose %14 {permutation = array<i64: 1, 0, 2>} : (tensor<32x16x128xbf16>) -> tensor<16x32x128xbf16>
    %18 = ftlpu.kernel.batch_matmul %15, %16 {role = "qk", transpose_rhs = true} : (tensor<16x32x128xbf16>, tensor<16x32x128xbf16>) -> tensor<16x32x32xbf16>
    %19 = ftlpu.kernel.softmax %18 {axis = -1 : i64, causal = true, scale = 0.0883883461 : f32} : (tensor<16x32x32xbf16>) -> tensor<16x32x32xbf16>
    %20 = ftlpu.kernel.batch_matmul %19, %17 {role = "pv", transpose_rhs = false} : (tensor<16x32x32xbf16>, tensor<16x32x128xbf16>) -> tensor<16x32x128xbf16>
    %21 = ftlpu.kernel.transpose %20 {permutation = array<i64: 1, 0, 2>} : (tensor<16x32x128xbf16>) -> tensor<32x16x128xbf16>
    %22 = ftlpu.kernel.reshape %21 : (tensor<32x16x128xbf16>) -> tensor<32x2048xbf16>
    %23 = "ftlpu.kernel.matmul"(%22, %arg5) <{k = 2048 : i64, m = 32 : i64, n = 1024 : i64, rhs_scale = 1.000000e+00 : f32, unit = "MXM"}> : (tensor<32x2048xbf16>, tensor<2048x1024xi8>) -> tensor<32x1024xbf16>
    %24 = ftlpu.kernel.elementwise %arg0, %23 {kind = "add"} : (tensor<32x1024xbf16>, tensor<32x1024xbf16>) -> tensor<32x1024xbf16>
    %25 = ftlpu.kernel.rms_norm %24, %arg8 {axis = -1 : i64, epsilon = 9.99999997E-7 : f32} : (tensor<32x1024xbf16>, tensor<1024xbf16>) -> tensor<32x1024xbf16>
    %26 = "ftlpu.kernel.matmul"(%25, %arg9) <{k = 1024 : i64, m = 32 : i64, n = 3072 : i64, rhs_scale = 1.000000e+00 : f32, unit = "MXM"}> : (tensor<32x1024xbf16>, tensor<1024x3072xi8>) -> tensor<32x3072xf32>
    %27 = "ftlpu.kernel.matmul"(%25, %arg10) <{k = 1024 : i64, m = 32 : i64, n = 3072 : i64, rhs_scale = 1.000000e+00 : f32, unit = "MXM"}> : (tensor<32x1024xbf16>, tensor<1024x3072xi8>) -> tensor<32x3072xf32>
    %28 = ftlpu.kernel.swish %26 : (tensor<32x3072xf32>) -> tensor<32x3072xf32>
    %29 = ftlpu.kernel.elementwise %28, %27 {kind = "multiply"} : (tensor<32x3072xf32>, tensor<32x3072xf32>) -> tensor<32x3072xf32>
    %30 = "ftlpu.kernel.matmul"(%29, %arg11) <{k = 3072 : i64, m = 32 : i64, n = 1024 : i64, rhs_scale = 1.000000e+00 : f32, unit = "MXM"}> : (tensor<32x3072xf32>, tensor<3072x1024xi8>) -> tensor<32x1024xbf16>
    %31 = ftlpu.kernel.elementwise %24, %30 {kind = "add"} : (tensor<32x1024xbf16>, tensor<32x1024xbf16>) -> tensor<32x1024xbf16>
    return %31 : tensor<32x1024xbf16>
  }
}
