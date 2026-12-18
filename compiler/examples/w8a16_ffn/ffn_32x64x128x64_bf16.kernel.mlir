module {
  func.func @w8a16_ffn_32x64x128x64_bf16(%arg0: tensor<32x64xbf16>, %arg1: tensor<64x128xi8>, %arg2: tensor<64x128xi8>, %arg3: tensor<128x64xi8>) -> tensor<32x64xbf16> {
    %0 = "ftlpu.kernel.matmul"(%arg0, %arg1) <{k = 64 : i64, m = 32 : i64, n = 128 : i64, rhs_scale = 1.000000e+00 : f32, unit = "MXM"}> : (tensor<32x64xbf16>, tensor<64x128xi8>) -> tensor<32x128xf32>
    %1 = "ftlpu.kernel.matmul"(%arg0, %arg2) <{k = 64 : i64, m = 32 : i64, n = 128 : i64, rhs_scale = 1.000000e+00 : f32, unit = "MXM"}> : (tensor<32x64xbf16>, tensor<64x128xi8>) -> tensor<32x128xf32>
    %2 = ftlpu.kernel.swish %0 : (tensor<32x128xf32>) -> tensor<32x128xf32>
    %3 = ftlpu.kernel.elementwise %2, %1 {kind = "multiply"} : (tensor<32x128xf32>, tensor<32x128xf32>) -> tensor<32x128xf32>
    %4 = "ftlpu.kernel.matmul"(%3, %arg3) <{k = 128 : i64, m = 32 : i64, n = 64 : i64, rhs_scale = 1.000000e+00 : f32, unit = "MXM"}> : (tensor<32x128xf32>, tensor<128x64xi8>) -> tensor<32x64xbf16>
    return %4 : tensor<32x64xbf16>
  }
}
