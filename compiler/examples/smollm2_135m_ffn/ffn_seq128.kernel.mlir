module {
  func.func @smollm2_135m_ffn_seq128(%arg0: tensor<128x576xbf16>, %arg1: tensor<576x1536xi8>, %arg2: tensor<576x1536xi8>, %arg3: tensor<1536x576xi8>) -> tensor<128x576xbf16> {
    %0 = "ftlpu.kernel.matmul"(%arg0, %arg1) <{k = 576 : i64, m = 128 : i64, n = 1536 : i64, rhs_scale = 1.000000e+00 : f32, unit = "MXM"}> : (tensor<128x576xbf16>, tensor<576x1536xi8>) -> tensor<128x1536xf32>
    %1 = "ftlpu.kernel.matmul"(%arg0, %arg2) <{k = 576 : i64, m = 128 : i64, n = 1536 : i64, rhs_scale = 1.000000e+00 : f32, unit = "MXM"}> : (tensor<128x576xbf16>, tensor<576x1536xi8>) -> tensor<128x1536xf32>
    %2 = ftlpu.kernel.swish %0 : (tensor<128x1536xf32>) -> tensor<128x1536xf32>
    %3 = ftlpu.kernel.elementwise %2, %1 {kind = "multiply"} : (tensor<128x1536xf32>, tensor<128x1536xf32>) -> tensor<128x1536xf32>
    %4 = "ftlpu.kernel.matmul"(%3, %arg3) <{k = 1536 : i64, m = 128 : i64, n = 576 : i64, rhs_scale = 1.000000e+00 : f32, unit = "MXM"}> : (tensor<128x1536xf32>, tensor<1536x576xi8>) -> tensor<128x576xbf16>
    return %4 : tensor<128x576xbf16>
  }
}
