module {
  func.func @main(%arg0: tensor<160x320xi8>, %arg1: tensor<320x640xi8>, %arg2: tensor<320x640xi8>, %arg3: tensor<640x320xi8>) -> tensor<160x320xi8> {
    %0 = "ftlpu.kernel.matmul"(%arg0, %arg1) <{k = 320 : i64, m = 160 : i64, n = 640 : i64, rhs_scale = 1.000000e+00 : f32, unit = "MXM"}> : (tensor<160x320xi8>, tensor<320x640xi8>) -> tensor<160x640xi32>
    %1 = "ftlpu.kernel.matmul"(%arg0, %arg2) <{k = 320 : i64, m = 160 : i64, n = 640 : i64, rhs_scale = 1.000000e+00 : f32, unit = "MXM"}> : (tensor<160x320xi8>, tensor<320x640xi8>) -> tensor<160x640xi32>
    %2 = ftlpu.kernel.swish %0 : (tensor<160x640xi32>) -> tensor<160x640xi32>
    %3 = ftlpu.kernel.elementwise %2, %1 {kind = "multiply"} : (tensor<160x640xi32>, tensor<160x640xi32>) -> tensor<160x640xi32>
    %4 = "ftlpu.kernel.matmul"(%3, %arg3) <{k = 640 : i64, m = 160 : i64, n = 320 : i64, rhs_scale = 1.000000e+00 : f32, unit = "MXM"}> : (tensor<160x640xi32>, tensor<640x320xi8>) -> tensor<160x320xi8>
    return %4 : tensor<160x320xi8>
  }
}
