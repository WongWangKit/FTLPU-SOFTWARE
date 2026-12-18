module {
  func.func @smollm2_attention(%arg0: tensor<128x576xbf16>, %arg1: tensor<576x576xi8>, %arg2: tensor<576x192xi8>, %arg3: tensor<576x192xi8>, %arg4: tensor<576x576xi8>) -> tensor<128x576xbf16> {
    %0 = "ftlpu.kernel.matmul"(%arg0, %arg1) <{k = 576 : i64, m = 128 : i64, n = 576 : i64, rhs_scale = 1.000000e+00 : f32, unit = "MXM"}> : (tensor<128x576xbf16>, tensor<576x576xi8>) -> tensor<128x576xbf16>
    %1 = "ftlpu.kernel.matmul"(%arg0, %arg2) <{k = 576 : i64, m = 128 : i64, n = 192 : i64, rhs_scale = 1.000000e+00 : f32, unit = "MXM"}> : (tensor<128x576xbf16>, tensor<576x192xi8>) -> tensor<128x192xbf16>
    %2 = "ftlpu.kernel.matmul"(%arg0, %arg3) <{k = 576 : i64, m = 128 : i64, n = 192 : i64, rhs_scale = 1.000000e+00 : f32, unit = "MXM"}> : (tensor<128x576xbf16>, tensor<576x192xi8>) -> tensor<128x192xbf16>
    %3 = ftlpu.kernel.reshape %0 : (tensor<128x576xbf16>) -> tensor<128x9x64xbf16>
    %4 = ftlpu.kernel.reshape %1 : (tensor<128x192xbf16>) -> tensor<128x3x64xbf16>
    %5 = ftlpu.kernel.reshape %2 : (tensor<128x192xbf16>) -> tensor<128x3x64xbf16>
    %6 = ftlpu.kernel.rope %3 {attention_factor = 1.000000e+00 : f32, head_dim = 64 : i64, heads = 9 : i64, rotary_dim = 64 : i64, theta = 1.000000e+05 : f32} : (tensor<128x9x64xbf16>) -> tensor<128x9x64xbf16>
    %7 = ftlpu.kernel.rope %4 {attention_factor = 1.000000e+00 : f32, head_dim = 64 : i64, heads = 3 : i64, rotary_dim = 64 : i64, theta = 1.000000e+05 : f32} : (tensor<128x3x64xbf16>) -> tensor<128x3x64xbf16>
    %8 = ftlpu.kernel.gqa_broadcast %7 {kv_heads = 3 : i64, query_heads = 9 : i64} : (tensor<128x3x64xbf16>) -> tensor<128x9x64xbf16>
    %9 = ftlpu.kernel.gqa_broadcast %5 {kv_heads = 3 : i64, query_heads = 9 : i64} : (tensor<128x3x64xbf16>) -> tensor<128x9x64xbf16>
    %10 = ftlpu.kernel.transpose %6 {permutation = array<i64: 1, 0, 2>} : (tensor<128x9x64xbf16>) -> tensor<9x128x64xbf16>
    %11 = ftlpu.kernel.transpose %8 {permutation = array<i64: 1, 0, 2>} : (tensor<128x9x64xbf16>) -> tensor<9x128x64xbf16>
    %12 = ftlpu.kernel.transpose %9 {permutation = array<i64: 1, 0, 2>} : (tensor<128x9x64xbf16>) -> tensor<9x128x64xbf16>
    %13 = ftlpu.kernel.batch_matmul %10, %11 {role = "qk", transpose_rhs = true} : (tensor<9x128x64xbf16>, tensor<9x128x64xbf16>) -> tensor<9x128x128xbf16>
    %14 = ftlpu.kernel.softmax %13 {axis = -1 : i64, causal = true, scale = 1.250000e-01 : f32} : (tensor<9x128x128xbf16>) -> tensor<9x128x128xbf16>
    %15 = ftlpu.kernel.batch_matmul %14, %12 {role = "pv", transpose_rhs = false} : (tensor<9x128x128xbf16>, tensor<9x128x64xbf16>) -> tensor<9x128x64xbf16>
    %16 = ftlpu.kernel.transpose %15 {permutation = array<i64: 1, 0, 2>} : (tensor<9x128x64xbf16>) -> tensor<128x9x64xbf16>
    %17 = ftlpu.kernel.reshape %16 : (tensor<128x9x64xbf16>) -> tensor<128x576xbf16>
    %18 = "ftlpu.kernel.matmul"(%17, %arg4) <{k = 576 : i64, m = 128 : i64, n = 576 : i64, rhs_scale = 1.000000e+00 : f32, unit = "MXM"}> : (tensor<128x576xbf16>, tensor<576x576xi8>) -> tensor<128x576xbf16>
    return %18 : tensor<128x576xbf16>
  }
}
