module {
  func.func @rmsnorm_32x1536(%arg0: tensor<32x1536xbf16>, %arg1: tensor<1536xbf16>) -> tensor<32x1536xbf16> {
    %0 = ftlpu.kernel.rms_norm %arg0, %arg1 {axis = -1 : i64, epsilon = 9.99999997E-7 : f32} : (tensor<32x1536xbf16>, tensor<1536xbf16>) -> tensor<32x1536xbf16>
    return %0 : tensor<32x1536xbf16>
  }
}
