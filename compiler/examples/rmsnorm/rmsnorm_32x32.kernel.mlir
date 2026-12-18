module {
  func.func @rmsnorm_32x32(%arg0: tensor<32x32xbf16>, %arg1: tensor<32xbf16>) -> tensor<32x32xbf16> {
    %0 = ftlpu.kernel.rms_norm %arg0, %arg1 {axis = -1 : i64, epsilon = 9.99999974E-6 : f32} : (tensor<32x32xbf16>, tensor<32xbf16>) -> tensor<32x32xbf16>
    return %0 : tensor<32x32xbf16>
  }
}
