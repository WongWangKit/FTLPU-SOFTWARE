module {
  func.func @rmsnorm_128x576(%arg0: tensor<128x576xbf16>, %arg1: tensor<576xbf16>) -> tensor<128x576xbf16> {
    %0 = ftlpu.kernel.rms_norm %arg0, %arg1 {axis = -1 : i64, epsilon = 9.99999974E-6 : f32} : (tensor<128x576xbf16>, tensor<576xbf16>) -> tensor<128x576xbf16>
    return %0 : tensor<128x576xbf16>
  }
}
