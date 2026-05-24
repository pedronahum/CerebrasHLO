module {
  fabric.program dims [16, 6] {
    %0 = fabric.rect shape [4, 4] {
      %6 = fabric.dist "g0" : <f32, [16, 16], shard[4, 4]>
      %7 = fabric.dist "g1" : <f32, [16, 16], shard[4, 4]>
      %8 = fabric.kernel @gemm(%6, %7) : (!fabric.dtensor<f32, [16, 16], shard[4, 4]>, !fabric.dtensor<f32, [16, 16], shard[4, 4]>) -> !fabric.dtensor<f32, [16, 16], shard[4, 4]>
      fabric.yield %8 : !fabric.dtensor<f32, [16, 16], shard[4, 4]>
    } -> !fabric.dtensor<f32, [16, 16], shard[4, 4]>
    %1 = fabric.relayout %0 : <f32, [16, 16], shard[4, 4]> -> <f32, [16, 16]>
    %2 = fabric.rect shape [1, 1] {
      %6 = fabric.dist "g2" : <f32, [16, 16]>
      %7 = fabric.kernel @add(%1, %6) : (!fabric.dtensor<f32, [16, 16]>, !fabric.dtensor<f32, [16, 16]>) -> !fabric.dtensor<f32, [16, 16]>
      fabric.yield %7 : !fabric.dtensor<f32, [16, 16]>
    } -> !fabric.dtensor<f32, [16, 16]>
    %3 = fabric.relayout %2 : <f32, [16, 16]> -> <f32, [16, 16], shard[4, 4]>
    %4 = fabric.rect shape [4, 4] {
      %6 = fabric.dist "g3" : <f32, [16, 16], shard[4, 4]>
      %7 = fabric.kernel @gemm(%3, %6) : (!fabric.dtensor<f32, [16, 16], shard[4, 4]>, !fabric.dtensor<f32, [16, 16], shard[4, 4]>) -> !fabric.dtensor<f32, [16, 16], shard[4, 4]>
      fabric.yield %7 : !fabric.dtensor<f32, [16, 16], shard[4, 4]>
    } -> !fabric.dtensor<f32, [16, 16], shard[4, 4]>
    %5 = fabric.relayout %4 : <f32, [16, 16], shard[4, 4]> -> <f32, [16, 16]>
    fabric.rect shape [1, 1] {
      %6 = fabric.dist "g4" : <f32, [16, 16]>
      %7 = fabric.kernel @add(%5, %6) : (!fabric.dtensor<f32, [16, 16]>, !fabric.dtensor<f32, [16, 16]>) -> !fabric.dtensor<f32, [16, 16]>
      fabric.collect "Y", %7 : <f32, [16, 16]>
    }
  }
}

