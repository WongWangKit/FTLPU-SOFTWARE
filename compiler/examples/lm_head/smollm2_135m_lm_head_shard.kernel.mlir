module {
  func.func @smollm2_135m_lm_head_shard(%arg0: tensor<32x576xbf16>, %arg1: tensor<576x4096xi8>) -> tensor<32x4096xbf16> {
    %0 = "ftlpu.kernel.matmul"(%arg0, %arg1) <{k = 576 : i64, m = 32 : i64, n = 4096 : i64, rhs_scale = 0.0100097656 : f32, unit = "MXM"}> : (tensor<32x576xbf16>, tensor<576x4096xi8>) -> tensor<32x4096xbf16>
    return %0 : tensor<32x4096xbf16>
  }
}
