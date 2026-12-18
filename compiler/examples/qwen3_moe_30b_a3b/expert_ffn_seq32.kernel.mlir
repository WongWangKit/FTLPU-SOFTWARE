module {
  func.func @qwen3_moe_30b_a3b_expert_ffn_seq32(%arg0: tensor<32x2048xbf16>, %arg1: tensor<2048x768xi8>, %arg2: tensor<2048x768xi8>, %arg3: tensor<768x2048xi8>) -> tensor<32x2048xbf16> {
    %0 = "ftlpu.kernel.matmul"(%arg0, %arg1) <{k = 2048 : i64, m = 32 : i64, n = 768 : i64, rhs_scale = 1.000000e+00 : f32, unit = "MXM"}> : (tensor<32x2048xbf16>, tensor<2048x768xi8>) -> tensor<32x768xf32>
    %1 = "ftlpu.kernel.matmul"(%arg0, %arg2) <{k = 2048 : i64, m = 32 : i64, n = 768 : i64, rhs_scale = 1.000000e+00 : f32, unit = "MXM"}> : (tensor<32x2048xbf16>, tensor<2048x768xi8>) -> tensor<32x768xf32>
    %2 = ftlpu.kernel.swish %0 : (tensor<32x768xf32>) -> tensor<32x768xf32>
    %3 = ftlpu.kernel.elementwise %2, %1 {kind = "multiply"} : (tensor<32x768xf32>, tensor<32x768xf32>) -> tensor<32x768xf32>
    %4 = "ftlpu.kernel.matmul"(%3, %arg3) <{k = 768 : i64, m = 32 : i64, n = 2048 : i64, rhs_scale = 1.000000e+00 : f32, unit = "MXM"}> : (tensor<32x768xf32>, tensor<768x2048xi8>) -> tensor<32x2048xbf16>
    return %4 : tensor<32x2048xbf16>
  }
}
