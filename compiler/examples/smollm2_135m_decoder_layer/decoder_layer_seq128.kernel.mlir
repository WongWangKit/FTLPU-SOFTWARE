module {
  func.func @smollm2_135m_decoder_layer_seq128(%arg0: tensor<128x576xbf16>, %arg1: tensor<576xbf16>, %arg2: tensor<576x576xi8>, %arg3: tensor<576x192xi8>, %arg4: tensor<576x192xi8>, %arg5: tensor<576x576xi8>, %arg6: tensor<576xbf16>, %arg7: tensor<576x1536xi8>, %arg8: tensor<576x1536xi8>, %arg9: tensor<1536x576xi8>) -> tensor<128x576xbf16> {
    %0 = ftlpu.kernel.rms_norm %arg0, %arg1 {axis = -1 : i64, epsilon = 9.99999974E-6 : f32} : (tensor<128x576xbf16>, tensor<576xbf16>) -> tensor<128x576xbf16>
    %1 = "ftlpu.kernel.matmul"(%0, %arg2) <{k = 576 : i64, m = 128 : i64, n = 576 : i64, rhs_scale = 1.000000e+00 : f32, unit = "MXM"}> : (tensor<128x576xbf16>, tensor<576x576xi8>) -> tensor<128x576xbf16>
    %2 = "ftlpu.kernel.matmul"(%0, %arg3) <{k = 576 : i64, m = 128 : i64, n = 192 : i64, rhs_scale = 1.000000e+00 : f32, unit = "MXM"}> : (tensor<128x576xbf16>, tensor<576x192xi8>) -> tensor<128x192xbf16>
    %3 = "ftlpu.kernel.matmul"(%0, %arg4) <{k = 576 : i64, m = 128 : i64, n = 192 : i64, rhs_scale = 1.000000e+00 : f32, unit = "MXM"}> : (tensor<128x576xbf16>, tensor<576x192xi8>) -> tensor<128x192xbf16>
    %4 = ftlpu.kernel.reshape %1 : (tensor<128x576xbf16>) -> tensor<128x9x64xbf16>
    %5 = ftlpu.kernel.reshape %2 : (tensor<128x192xbf16>) -> tensor<128x3x64xbf16>
    %6 = ftlpu.kernel.reshape %3 : (tensor<128x192xbf16>) -> tensor<128x3x64xbf16>
    %7 = ftlpu.kernel.rope %4 {attention_factor = 1.000000e+00 : f32, head_dim = 64 : i64, heads = 9 : i64, rotary_dim = 64 : i64, theta = 1.000000e+05 : f32} : (tensor<128x9x64xbf16>) -> tensor<128x9x64xbf16>
    %8 = ftlpu.kernel.rope %5 {attention_factor = 1.000000e+00 : f32, head_dim = 64 : i64, heads = 3 : i64, rotary_dim = 64 : i64, theta = 1.000000e+05 : f32} : (tensor<128x3x64xbf16>) -> tensor<128x3x64xbf16>
    %9 = ftlpu.kernel.gqa_broadcast %8 {kv_heads = 3 : i64, query_heads = 9 : i64} : (tensor<128x3x64xbf16>) -> tensor<128x9x64xbf16>
    %10 = ftlpu.kernel.gqa_broadcast %6 {kv_heads = 3 : i64, query_heads = 9 : i64} : (tensor<128x3x64xbf16>) -> tensor<128x9x64xbf16>
    %11 = ftlpu.kernel.transpose %7 {permutation = array<i64: 1, 0, 2>} : (tensor<128x9x64xbf16>) -> tensor<9x128x64xbf16>
    %12 = ftlpu.kernel.transpose %9 {permutation = array<i64: 1, 0, 2>} : (tensor<128x9x64xbf16>) -> tensor<9x128x64xbf16>
    %13 = ftlpu.kernel.transpose %10 {permutation = array<i64: 1, 0, 2>} : (tensor<128x9x64xbf16>) -> tensor<9x128x64xbf16>
    %14 = ftlpu.kernel.batch_matmul %11, %12 {role = "qk", transpose_rhs = true} : (tensor<9x128x64xbf16>, tensor<9x128x64xbf16>) -> tensor<9x128x128xbf16>
    %15 = ftlpu.kernel.softmax %14 {axis = -1 : i64, causal = true, scale = 1.250000e-01 : f32} : (tensor<9x128x128xbf16>) -> tensor<9x128x128xbf16>
    %16 = ftlpu.kernel.batch_matmul %15, %13 {role = "pv", transpose_rhs = false} : (tensor<9x128x128xbf16>, tensor<9x128x64xbf16>) -> tensor<9x128x64xbf16>
    %17 = ftlpu.kernel.transpose %16 {permutation = array<i64: 1, 0, 2>} : (tensor<9x128x64xbf16>) -> tensor<128x9x64xbf16>
    %18 = ftlpu.kernel.reshape %17 : (tensor<128x9x64xbf16>) -> tensor<128x576xbf16>
    %19 = "ftlpu.kernel.matmul"(%18, %arg5) <{k = 576 : i64, m = 128 : i64, n = 576 : i64, rhs_scale = 1.000000e+00 : f32, unit = "MXM"}> : (tensor<128x576xbf16>, tensor<576x576xi8>) -> tensor<128x576xbf16>
    %20 = ftlpu.kernel.elementwise %arg0, %19 {kind = "add"} : (tensor<128x576xbf16>, tensor<128x576xbf16>) -> tensor<128x576xbf16>
    %21 = ftlpu.kernel.rms_norm %20, %arg6 {axis = -1 : i64, epsilon = 9.99999974E-6 : f32} : (tensor<128x576xbf16>, tensor<576xbf16>) -> tensor<128x576xbf16>
    %22 = "ftlpu.kernel.matmul"(%21, %arg7) <{k = 576 : i64, m = 128 : i64, n = 1536 : i64, rhs_scale = 1.000000e+00 : f32, unit = "MXM"}> : (tensor<128x576xbf16>, tensor<576x1536xi8>) -> tensor<128x1536xf32>
    %23 = "ftlpu.kernel.matmul"(%21, %arg8) <{k = 576 : i64, m = 128 : i64, n = 1536 : i64, rhs_scale = 1.000000e+00 : f32, unit = "MXM"}> : (tensor<128x576xbf16>, tensor<576x1536xi8>) -> tensor<128x1536xf32>
    %24 = ftlpu.kernel.swish %22 : (tensor<128x1536xf32>) -> tensor<128x1536xf32>
    %25 = ftlpu.kernel.elementwise %24, %23 {kind = "multiply"} : (tensor<128x1536xf32>, tensor<128x1536xf32>) -> tensor<128x1536xf32>
    %26 = "ftlpu.kernel.matmul"(%25, %arg9) <{k = 1536 : i64, m = 128 : i64, n = 576 : i64, rhs_scale = 1.000000e+00 : f32, unit = "MXM"}> : (tensor<128x1536xf32>, tensor<1536x576xi8>) -> tensor<128x576xbf16>
    %27 = ftlpu.kernel.elementwise %20, %26 {kind = "add"} : (tensor<128x576xbf16>, tensor<128x576xbf16>) -> tensor<128x576xbf16>
    return %27 : tensor<128x576xbf16>
  }
}
