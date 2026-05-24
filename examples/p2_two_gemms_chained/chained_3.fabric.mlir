module {
  fabric.program dims [18, 6] {
    %0 = fabric.rect shape [4, 4] {
      %10 = fabric.dist "g0" : <f32, [16, 16], shard[4, 4]>
      %11 = fabric.dist "g1" : <f32, [16, 16], shard[4, 4]>
      %12 = fabric.kernel @gemm(%10, %11) : (!fabric.dtensor<f32, [16, 16], shard[4, 4]>, !fabric.dtensor<f32, [16, 16], shard[4, 4]>) -> !fabric.dtensor<f32, [16, 16], shard[4, 4]>
      fabric.yield %12 : !fabric.dtensor<f32, [16, 16], shard[4, 4]>
    } -> !fabric.dtensor<f32, [16, 16], shard[4, 4]>
    %1 = fabric.relayout %0 : <f32, [16, 16], shard[4, 4]> -> <f32, [16, 16]>
    %2 = fabric.rect shape [1, 1] {
      %10 = fabric.dist "g2" : <f32, [16, 16]>
      %11 = fabric.kernel @add(%1, %10) : (!fabric.dtensor<f32, [16, 16]>, !fabric.dtensor<f32, [16, 16]>) -> !fabric.dtensor<f32, [16, 16]>
      fabric.yield %11 : !fabric.dtensor<f32, [16, 16]>
    } -> !fabric.dtensor<f32, [16, 16]>
    %3 = fabric.relayout %2 : <f32, [16, 16]> -> <f32, [16, 16], shard[4, 4]>
    %4 = fabric.rect shape [4, 4] {
      %10 = fabric.dist "g3" : <f32, [16, 16], shard[4, 4]>
      %11 = fabric.kernel @gemm(%3, %10) : (!fabric.dtensor<f32, [16, 16], shard[4, 4]>, !fabric.dtensor<f32, [16, 16], shard[4, 4]>) -> !fabric.dtensor<f32, [16, 16], shard[4, 4]>
      fabric.yield %11 : !fabric.dtensor<f32, [16, 16], shard[4, 4]>
    } -> !fabric.dtensor<f32, [16, 16], shard[4, 4]>
    %5 = fabric.relayout %4 : <f32, [16, 16], shard[4, 4]> -> <f32, [16, 16]>
    %6 = fabric.rect shape [1, 1] {
      %10 = fabric.dist "g4" : <f32, [16, 16]>
      %11 = fabric.kernel @add(%5, %10) : (!fabric.dtensor<f32, [16, 16]>, !fabric.dtensor<f32, [16, 16]>) -> !fabric.dtensor<f32, [16, 16]>
      fabric.yield %11 : !fabric.dtensor<f32, [16, 16]>
    } -> !fabric.dtensor<f32, [16, 16]>
    %7 = fabric.relayout %6 : <f32, [16, 16]> -> <f32, [16, 16], shard[4, 4]>
    %8 = fabric.rect shape [4, 4] {
      %10 = fabric.dist "g5" : <f32, [16, 16], shard[4, 4]>
      %11 = fabric.kernel @gemm(%7, %10) : (!fabric.dtensor<f32, [16, 16], shard[4, 4]>, !fabric.dtensor<f32, [16, 16], shard[4, 4]>) -> !fabric.dtensor<f32, [16, 16], shard[4, 4]>
      fabric.yield %11 : !fabric.dtensor<f32, [16, 16], shard[4, 4]>
    } -> !fabric.dtensor<f32, [16, 16], shard[4, 4]>
    %9 = fabric.relayout %8 : <f32, [16, 16], shard[4, 4]> -> <f32, [16, 16]>
    fabric.rect shape [1, 1] {
      %10 = fabric.dist "g6" : <f32, [16, 16]>
      %11 = fabric.kernel @add(%9, %10) : (!fabric.dtensor<f32, [16, 16]>, !fabric.dtensor<f32, [16, 16]>) -> !fabric.dtensor<f32, [16, 16]>
      fabric.collect "Y", %11 : <f32, [16, 16]>
    }
  }
}

