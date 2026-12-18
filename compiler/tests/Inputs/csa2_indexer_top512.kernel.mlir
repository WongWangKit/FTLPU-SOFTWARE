module {
  func.func @index_select(%arg0: tensor<32x128xbf16>, %arg1: tensor<16384x128xbf16>, %arg2: tensor<32xf32>) -> tensor<512xi32> {
    %0 = ftlpu.kernel.indexer_score %arg0, %arg1, %arg2 : (tensor<32x128xbf16>, tensor<16384x128xbf16>, tensor<32xf32>) -> tensor<16384xf32>
    %1 = ftlpu.kernel.top512_indices %0 : (tensor<16384xf32>) -> tensor<512xi32>
    return %1 : tensor<512xi32>
  }
}
