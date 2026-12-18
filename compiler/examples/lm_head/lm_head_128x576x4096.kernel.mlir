module {
  func.func @lm_head_shard(%arg0: tensor<128x576xf16>, %arg1: tensor<576x4096xf16>) -> tensor<128x4096xf16> {
    %0 = "ftlpu.kernel.matmul"(%arg0, %arg1) <{k = 576 : i64, m = 128 : i64, n = 4096 : i64, rhs_scale = 1.000000e+00 : f32, unit = "MXM"}> : (tensor<128x576xf16>, tensor<576x4096xf16>) -> tensor<128x4096xf16>
    return %0 : tensor<128x4096xf16>
  }
}
