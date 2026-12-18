module {
  func.func @qwen2_5_1_5b_ffn_seq32(%arg0: tensor<32x1536xbf16>, %arg1: tensor<1536x8960xi8>, %arg2: tensor<1536x8960xi8>, %arg3: tensor<8960x1536xi8>) -> tensor<32x1536xbf16> {
    %0 = "ftlpu.kernel.matmul"(%arg0, %arg1) <{k = 1536 : i64, m = 32 : i64, n = 8960 : i64, rhs_scale = 1.000000e+00 : f32, unit = "MXM"}> : (tensor<32x1536xbf16>, tensor<1536x8960xi8>) -> tensor<32x8960xf32>
    %1 = "ftlpu.kernel.matmul"(%arg0, %arg2) <{k = 1536 : i64, m = 32 : i64, n = 8960 : i64, rhs_scale = 1.000000e+00 : f32, unit = "MXM"}> : (tensor<32x1536xbf16>, tensor<1536x8960xi8>) -> tensor<32x8960xf32>
    %2 = ftlpu.kernel.swish %0 : (tensor<32x8960xf32>) -> tensor<32x8960xf32>
    %3 = ftlpu.kernel.elementwise %2, %1 {kind = "multiply"} : (tensor<32x8960xf32>, tensor<32x8960xf32>) -> tensor<32x8960xf32>
    %4 = "ftlpu.kernel.matmul"(%3, %arg3) <{k = 8960 : i64, m = 32 : i64, n = 1536 : i64, rhs_scale = 1.000000e+00 : f32, unit = "MXM"}> : (tensor<32x8960xf32>, tensor<8960x1536xi8>) -> tensor<32x1536xbf16>
    return %4 : tensor<32x1536xbf16>
  }
}
