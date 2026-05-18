// CerebrasHLO — a composed residual block: y = x + f(x). The root @gemm
// produces x; the sublayer f (@rmsnorm) consumes x; an @add joins x and f(x).
// This is a diamond route DAG — x fans out to both the sublayer and the add,
// and the add fans them back in. The emitter detects the topology, multicasts
// x down the PE row, and barriers the two streams at the add.
fabric.program dims [12, 3] {
  %x = fabric.rect shape [1, 1] {
    %a = fabric.dist "A" : !fabric.dtensor<f32, [16, 24]>
    %b = fabric.dist "B" : !fabric.dtensor<f32, [24, 16]>
    %r = fabric.kernel @gemm(%a, %b)
        : (!fabric.dtensor<f32, [16, 24]>, !fabric.dtensor<f32, [24, 16]>)
        -> !fabric.dtensor<f32, [16, 16]>
    fabric.yield %r : !fabric.dtensor<f32, [16, 16]>
  } -> !fabric.dtensor<f32, [16, 16]>
  %fx = fabric.rect shape [1, 1] {
    %g = fabric.dist "G" : !fabric.dtensor<f32, [16]>
    %r2 = fabric.kernel @rmsnorm(%x, %g)
        : (!fabric.dtensor<f32, [16, 16]>, !fabric.dtensor<f32, [16]>)
        -> !fabric.dtensor<f32, [16, 16]>
    fabric.yield %r2 : !fabric.dtensor<f32, [16, 16]>
  } -> !fabric.dtensor<f32, [16, 16]>
  fabric.rect shape [1, 1] {
    %y = fabric.kernel @add(%x, %fx)
        : (!fabric.dtensor<f32, [16, 16]>, !fabric.dtensor<f32, [16, 16]>)
        -> !fabric.dtensor<f32, [16, 16]>
    fabric.collect "Y", %y : !fabric.dtensor<f32, [16, 16]>
    fabric.yield
  }
}
