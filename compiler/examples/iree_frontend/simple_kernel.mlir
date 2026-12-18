module {
  func.func @main(%arg0: tensor<320x320xi8>, %arg1: tensor<320x320xi8>) -> tensor<320x320xi32> {
    %0 = "ftlpu.kernel.matmul"(%arg0, %arg1) <{k = 320 : i64, m = 320 : i64, n = 320 : i64, rhs_scale = 1.000000e+00 : f32, unit = "MXM"}> : (tensor<320x320xi8>, tensor<320x320xi8>) -> tensor<320x320xi32>
    return %0 : tensor<320x320xi32>
  }
}
