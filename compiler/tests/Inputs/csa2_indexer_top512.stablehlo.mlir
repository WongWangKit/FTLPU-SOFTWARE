module {
  func.func @index_select(%query: tensor<32x128xbf16>,
                          %keys: tensor<16384x128xbf16>,
                          %weights: tensor<32xf32>) -> tensor<512xi32> {
    %q = stablehlo.convert %query : (tensor<32x128xbf16>) -> tensor<32x128xf32>
    %k = stablehlo.convert %keys : (tensor<16384x128xbf16>) -> tensor<16384x128xf32>
    %dot = stablehlo.dot_general %k, %q, contracting_dims = [1] x [1]
      : (tensor<16384x128xf32>, tensor<32x128xf32>) -> tensor<16384x32xf32>
    %zero = stablehlo.constant dense<0.0> : tensor<f32>
    %zeros = stablehlo.broadcast_in_dim %zero, dims = []
      : (tensor<f32>) -> tensor<16384x32xf32>
    %positive = stablehlo.maximum %dot, %zeros : tensor<16384x32xf32>
    %broadcast = stablehlo.broadcast_in_dim %weights, dims = [1]
      : (tensor<32xf32>) -> tensor<16384x32xf32>
    %weighted = stablehlo.multiply %positive, %broadcast : tensor<16384x32xf32>
    %scores = "stablehlo.reduce"(%weighted, %zero) ({
    ^bb0(%lhs: tensor<f32>, %rhs: tensor<f32>):
      %sum = stablehlo.add %lhs, %rhs : tensor<f32>
      stablehlo.return %sum : tensor<f32>
    }) {dimensions = array<i64: 1>} : (tensor<16384x32xf32>, tensor<f32>) -> tensor<16384xf32>
    %original = stablehlo.iota dim = 0 : tensor<16384xi32>
    %sorted:2 = "stablehlo.sort"(%scores, %original) ({
    ^bb0(%lhs: tensor<f32>, %rhs: tensor<f32>, %lhs_id: tensor<i32>, %rhs_id: tensor<i32>):
      %greater = stablehlo.compare GT, %lhs, %rhs, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
      stablehlo.return %greater : tensor<i1>
    }) {dimension = 0 : i64, is_stable = true}
      : (tensor<16384xf32>, tensor<16384xi32>) -> (tensor<16384xf32>, tensor<16384xi32>)
    %prefix = stablehlo.slice %sorted#1 [0:512] : (tensor<16384xi32>) -> tensor<512xi32>
    %indices = "stablehlo.sort"(%prefix) ({
    ^bb0(%lhs: tensor<i32>, %rhs: tensor<i32>):
      %less = stablehlo.compare LT, %lhs, %rhs, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
      stablehlo.return %less : tensor<i1>
    }) {dimension = 0 : i64} : (tensor<512xi32>) -> tensor<512xi32>
    return %indices : tensor<512xi32>
  }
}
