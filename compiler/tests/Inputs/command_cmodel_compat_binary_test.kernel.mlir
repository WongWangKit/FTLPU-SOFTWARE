module {
  func.func @main(%x: tensor<3x64xbf16>, %w: tensor<37x64xi8>) -> tensor<3x37xbf16> {
    %t = "ftlpu.kernel.transpose"(%w) {permutation = array<i64: 1, 0>} : (tensor<37x64xi8>) -> tensor<64x37xi8>
    %y = "ftlpu.kernel.matmul"(%x, %t) {m = 3 : i64, k = 64 : i64, n = 37 : i64, unit = "MXM", rhs_scale = 0.125 : f32} : (tensor<3x64xbf16>, tensor<64x37xi8>) -> tensor<3x37xbf16>
    return %y : tensor<3x37xbf16>
  }
}
