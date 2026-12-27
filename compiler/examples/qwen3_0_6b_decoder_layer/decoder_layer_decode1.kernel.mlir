// Single current token. Bind past length and cache capacity through the compiler.
module {
  func.func @qwen3_0_6b_decoder_layer_decode1(
      %x: tensor<1x1024xbf16>, %gamma: tensor<1024xbf16>,
      %wq: tensor<1024x2048xi8>, %wk: tensor<1024x1024xi8>, %wv: tensor<1024x1024xi8>,
      %wo: tensor<2048x1024xi8>, %qgain: tensor<128xbf16>, %kgain: tensor<128xbf16>,
      %post: tensor<1024xbf16>, %gate: tensor<1024x3072xi8>,
      %up: tensor<1024x3072xi8>, %down: tensor<3072x1024xi8>) -> tensor<1x1024xbf16> {
    %z = ftlpu.kernel.rms_norm %x, %gamma {axis = -1 : i64, epsilon = 9.99999997E-7 : f32} : (tensor<1x1024xbf16>, tensor<1024xbf16>) -> tensor<1x1024xbf16>
    %q = "ftlpu.kernel.matmul"(%z, %wq) <{k = 1024 : i64, m = 1 : i64, n = 2048 : i64, rhs_scale = 1.000000e+00 : f32, unit = "MXM"}> : (tensor<1x1024xbf16>, tensor<1024x2048xi8>) -> tensor<1x2048xbf16>
    %k = "ftlpu.kernel.matmul"(%z, %wk) <{k = 1024 : i64, m = 1 : i64, n = 1024 : i64, rhs_scale = 1.000000e+00 : f32, unit = "MXM"}> : (tensor<1x1024xbf16>, tensor<1024x1024xi8>) -> tensor<1x1024xbf16>
    %v = "ftlpu.kernel.matmul"(%z, %wv) <{k = 1024 : i64, m = 1 : i64, n = 1024 : i64, rhs_scale = 1.000000e+00 : f32, unit = "MXM"}> : (tensor<1x1024xbf16>, tensor<1024x1024xi8>) -> tensor<1x1024xbf16>
    %qr = ftlpu.kernel.reshape %q : (tensor<1x2048xbf16>) -> tensor<16x128xbf16>
    %qn = ftlpu.kernel.rms_norm %qr, %qgain {axis = -1 : i64, epsilon = 9.99999997E-7 : f32} : (tensor<16x128xbf16>, tensor<128xbf16>) -> tensor<16x128xbf16>
    %qh = ftlpu.kernel.reshape %qn : (tensor<16x128xbf16>) -> tensor<1x16x128xbf16>
    %kr = ftlpu.kernel.reshape %k : (tensor<1x1024xbf16>) -> tensor<8x128xbf16>
    %kn = ftlpu.kernel.rms_norm %kr, %kgain {axis = -1 : i64, epsilon = 9.99999997E-7 : f32} : (tensor<8x128xbf16>, tensor<128xbf16>) -> tensor<8x128xbf16>
    %kh = ftlpu.kernel.reshape %kn : (tensor<8x128xbf16>) -> tensor<1x8x128xbf16>
    %vh = ftlpu.kernel.reshape %v : (tensor<1x1024xbf16>) -> tensor<1x8x128xbf16>
    %rotQ = ftlpu.kernel.rope %qh {attention_factor = 1.000000e+00 : f32, head_dim = 128 : i64, heads = 16 : i64, rotary_dim = 128 : i64, theta = 1.000000e+06 : f32} : (tensor<1x16x128xbf16>) -> tensor<1x16x128xbf16>
    %rotK = ftlpu.kernel.rope %kh {attention_factor = 1.000000e+00 : f32, head_dim = 128 : i64, heads = 8 : i64, rotary_dim = 128 : i64, theta = 1.000000e+06 : f32} : (tensor<1x8x128xbf16>) -> tensor<1x8x128xbf16>
    %keys = ftlpu.kernel.gqa_broadcast %rotK {kv_heads = 8 : i64, query_heads = 16 : i64} : (tensor<1x8x128xbf16>) -> tensor<1x16x128xbf16>
    %values = ftlpu.kernel.gqa_broadcast %vh {kv_heads = 8 : i64, query_heads = 16 : i64} : (tensor<1x8x128xbf16>) -> tensor<1x16x128xbf16>
    %qt = ftlpu.kernel.transpose %rotQ {permutation = array<i64: 1, 0, 2>} : (tensor<1x16x128xbf16>) -> tensor<16x1x128xbf16>
    %kt = ftlpu.kernel.transpose %keys {permutation = array<i64: 1, 0, 2>} : (tensor<1x16x128xbf16>) -> tensor<16x1x128xbf16>
    %vt = ftlpu.kernel.transpose %values {permutation = array<i64: 1, 0, 2>} : (tensor<1x16x128xbf16>) -> tensor<16x1x128xbf16>
    %scores = ftlpu.kernel.batch_matmul %qt, %kt {role = "qk", transpose_rhs = true} : (tensor<16x1x128xbf16>, tensor<16x1x128xbf16>) -> tensor<16x1x1xbf16>
    %prob = ftlpu.kernel.softmax %scores {axis = -1 : i64, causal = true, scale = 0.0883883461 : f32} : (tensor<16x1x1xbf16>) -> tensor<16x1x1xbf16>
    %context = ftlpu.kernel.batch_matmul %prob, %vt {role = "pv", transpose_rhs = false} : (tensor<16x1x1xbf16>, tensor<16x1x128xbf16>) -> tensor<16x1x128xbf16>
    %heads = ftlpu.kernel.transpose %context {permutation = array<i64: 1, 0, 2>} : (tensor<16x1x128xbf16>) -> tensor<1x16x128xbf16>
    %flat = ftlpu.kernel.reshape %heads : (tensor<1x16x128xbf16>) -> tensor<1x2048xbf16>
    %out = "ftlpu.kernel.matmul"(%flat, %wo) <{k = 2048 : i64, m = 1 : i64, n = 1024 : i64, rhs_scale = 1.000000e+00 : f32, unit = "MXM"}> : (tensor<1x2048xbf16>, tensor<2048x1024xi8>) -> tensor<1x1024xbf16>
    %residual = ftlpu.kernel.elementwise %x, %out {kind = "add"} : (tensor<1x1024xbf16>, tensor<1x1024xbf16>) -> tensor<1x1024xbf16>
    %post_norm = ftlpu.kernel.rms_norm %residual, %post {axis = -1 : i64, epsilon = 9.99999997E-7 : f32} : (tensor<1x1024xbf16>, tensor<1024xbf16>) -> tensor<1x1024xbf16>
    %g = "ftlpu.kernel.matmul"(%post_norm, %gate) <{k = 1024 : i64, m = 1 : i64, n = 3072 : i64, rhs_scale = 1.000000e+00 : f32, unit = "MXM"}> : (tensor<1x1024xbf16>, tensor<1024x3072xi8>) -> tensor<1x3072xf32>
    %u = "ftlpu.kernel.matmul"(%post_norm, %up) <{k = 1024 : i64, m = 1 : i64, n = 3072 : i64, rhs_scale = 1.000000e+00 : f32, unit = "MXM"}> : (tensor<1x1024xbf16>, tensor<1024x3072xi8>) -> tensor<1x3072xf32>
    %swish = ftlpu.kernel.swish %g : (tensor<1x3072xf32>) -> tensor<1x3072xf32>
    %product = ftlpu.kernel.elementwise %swish, %u {kind = "multiply"} : (tensor<1x3072xf32>, tensor<1x3072xf32>) -> tensor<1x3072xf32>
    %ffn = "ftlpu.kernel.matmul"(%product, %down) <{k = 3072 : i64, m = 1 : i64, n = 1024 : i64, rhs_scale = 1.000000e+00 : f32, unit = "MXM"}> : (tensor<1x3072xf32>, tensor<3072x1024xi8>) -> tensor<1x1024xbf16>
    %result = ftlpu.kernel.elementwise %residual, %ffn {kind = "add"} : (tensor<1x1024xbf16>, tensor<1x1024xbf16>) -> tensor<1x1024xbf16>
    return %result : tensor<1x1024xbf16>
  }
}
