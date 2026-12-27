// One current token. ModelSession owns the historical K/V cache. The compiler
// binds the past length, current length and capacity from the decode options.
module {
  func.func @qwen2_5_1_5b_decoder_layer_decode1(
      %x: tensor<1x1536xbf16>, %norm0: tensor<1536xbf16>,
      %wq: tensor<1536x1536xi8>, %wk: tensor<1536x256xi8>, %wv: tensor<1536x256xi8>, %wo: tensor<1536x1536xi8>,
      %bq: tensor<1536xbf16>, %bk: tensor<256xbf16>, %bv: tensor<256xbf16>, %norm1: tensor<1536xbf16>,
      %wg: tensor<1536x8960xi8>, %wu: tensor<1536x8960xi8>, %wd: tensor<8960x1536xi8>) -> tensor<1x1536xbf16> {
    %normalized = ftlpu.kernel.rms_norm %x, %norm0 {axis = -1 : i64, epsilon = 9.99999997E-7 : f32} : (tensor<1x1536xbf16>, tensor<1536xbf16>) -> tensor<1x1536xbf16>
    %q = "ftlpu.kernel.matmul"(%normalized, %wq) <{k = 1536 : i64, m = 1 : i64, n = 1536 : i64, rhs_scale = 0.0078125 : f32, unit = "MXM"}> : (tensor<1x1536xbf16>, tensor<1536x1536xi8>) -> tensor<1x1536xbf16>
    %k = "ftlpu.kernel.matmul"(%normalized, %wk) <{k = 1536 : i64, m = 1 : i64, n = 256 : i64, rhs_scale = 0.009765625 : f32, unit = "MXM"}> : (tensor<1x1536xbf16>, tensor<1536x256xi8>) -> tensor<1x256xbf16>
    %v = "ftlpu.kernel.matmul"(%normalized, %wv) <{k = 1536 : i64, m = 1 : i64, n = 256 : i64, rhs_scale = 0.01171875 : f32, unit = "MXM"}> : (tensor<1x1536xbf16>, tensor<1536x256xi8>) -> tensor<1x256xbf16>
    %qb = ftlpu.kernel.bias_add %q, %bq : (tensor<1x1536xbf16>, tensor<1536xbf16>) -> tensor<1x1536xbf16>
    %kb = ftlpu.kernel.bias_add %k, %bk : (tensor<1x256xbf16>, tensor<256xbf16>) -> tensor<1x256xbf16>
    %vb = ftlpu.kernel.bias_add %v, %bv : (tensor<1x256xbf16>, tensor<256xbf16>) -> tensor<1x256xbf16>
    %qh = ftlpu.kernel.reshape %qb : (tensor<1x1536xbf16>) -> tensor<1x12x128xbf16>
    %kh = ftlpu.kernel.reshape %kb : (tensor<1x256xbf16>) -> tensor<1x2x128xbf16>
    %vh = ftlpu.kernel.reshape %vb : (tensor<1x256xbf16>) -> tensor<1x2x128xbf16>
    %qr = ftlpu.kernel.rope %qh {attention_factor = 1.000000e+00 : f32, head_dim = 128 : i64, heads = 12 : i64, rotary_dim = 128 : i64, theta = 1.000000e+06 : f32} : (tensor<1x12x128xbf16>) -> tensor<1x12x128xbf16>
    %kr = ftlpu.kernel.rope %kh {attention_factor = 1.000000e+00 : f32, head_dim = 128 : i64, heads = 2 : i64, rotary_dim = 128 : i64, theta = 1.000000e+06 : f32} : (tensor<1x2x128xbf16>) -> tensor<1x2x128xbf16>
    %kg = ftlpu.kernel.gqa_broadcast %kr {kv_heads = 2 : i64, query_heads = 12 : i64} : (tensor<1x2x128xbf16>) -> tensor<1x12x128xbf16>
    %vg = ftlpu.kernel.gqa_broadcast %vh {kv_heads = 2 : i64, query_heads = 12 : i64} : (tensor<1x2x128xbf16>) -> tensor<1x12x128xbf16>
    %qt = ftlpu.kernel.transpose %qr {permutation = array<i64: 1, 0, 2>} : (tensor<1x12x128xbf16>) -> tensor<12x1x128xbf16>
    %kt = ftlpu.kernel.transpose %kg {permutation = array<i64: 1, 0, 2>} : (tensor<1x12x128xbf16>) -> tensor<12x1x128xbf16>
    %vt = ftlpu.kernel.transpose %vg {permutation = array<i64: 1, 0, 2>} : (tensor<1x12x128xbf16>) -> tensor<12x1x128xbf16>
    %scores = ftlpu.kernel.batch_matmul %qt, %kt {role = "qk", transpose_rhs = true} : (tensor<12x1x128xbf16>, tensor<12x1x128xbf16>) -> tensor<12x1x1xbf16>
    %probs = ftlpu.kernel.softmax %scores {axis = -1 : i64, causal = true, scale = 0.0883883461 : f32} : (tensor<12x1x1xbf16>) -> tensor<12x1x1xbf16>
    %pv = ftlpu.kernel.batch_matmul %probs, %vt {role = "pv", transpose_rhs = false} : (tensor<12x1x1xbf16>, tensor<12x1x128xbf16>) -> tensor<12x1x128xbf16>
    %ctx = ftlpu.kernel.transpose %pv {permutation = array<i64: 1, 0, 2>} : (tensor<12x1x128xbf16>) -> tensor<1x12x128xbf16>
    %flat = ftlpu.kernel.reshape %ctx : (tensor<1x12x128xbf16>) -> tensor<1x1536xbf16>
    %attn = "ftlpu.kernel.matmul"(%flat, %wo) <{k = 1536 : i64, m = 1 : i64, n = 1536 : i64, rhs_scale = 0.0068359375 : f32, unit = "MXM"}> : (tensor<1x1536xbf16>, tensor<1536x1536xi8>) -> tensor<1x1536xbf16>
    %residual = ftlpu.kernel.elementwise %x, %attn {kind = "add"} : (tensor<1x1536xbf16>, tensor<1x1536xbf16>) -> tensor<1x1536xbf16>
    %post = ftlpu.kernel.rms_norm %residual, %norm1 {axis = -1 : i64, epsilon = 9.99999997E-7 : f32} : (tensor<1x1536xbf16>, tensor<1536xbf16>) -> tensor<1x1536xbf16>
    %gate = "ftlpu.kernel.matmul"(%post, %wg) <{k = 1536 : i64, m = 1 : i64, n = 8960 : i64, rhs_scale = 0.005859375 : f32, unit = "MXM"}> : (tensor<1x1536xbf16>, tensor<1536x8960xi8>) -> tensor<1x8960xf32>
    %up = "ftlpu.kernel.matmul"(%post, %wu) <{k = 1536 : i64, m = 1 : i64, n = 8960 : i64, rhs_scale = 0.0048828125 : f32, unit = "MXM"}> : (tensor<1x1536xbf16>, tensor<1536x8960xi8>) -> tensor<1x8960xf32>
    %swish = ftlpu.kernel.swish %gate : (tensor<1x8960xf32>) -> tensor<1x8960xf32>
    %mul = ftlpu.kernel.elementwise %swish, %up {kind = "multiply"} : (tensor<1x8960xf32>, tensor<1x8960xf32>) -> tensor<1x8960xf32>
    %down = "ftlpu.kernel.matmul"(%mul, %wd) <{k = 8960 : i64, m = 1 : i64, n = 1536 : i64, rhs_scale = 0.00390625 : f32, unit = "MXM"}> : (tensor<1x8960xf32>, tensor<8960x1536xi8>) -> tensor<1x1536xbf16>
    %result = ftlpu.kernel.elementwise %residual, %down {kind = "add"} : (tensor<1x1536xbf16>, tensor<1x1536xbf16>) -> tensor<1x1536xbf16>
    return %result : tensor<1x1536xbf16>
  }
}
