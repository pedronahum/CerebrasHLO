// CerebrasHLO — a composed residual block with a multi-stage sublayer:
// y = x + f(x), where f is a 2-stage chain (rmsnorm then gemm). This is a
// multi-level route DAG: x is multicast to the front of the sublayer chain
// and to the add, and the sublayer is itself a linear pipeline.
fabric.program dims [13, 3] {
  %x = fabric.rect shape [1, 1] {
    %a = fabric.dist "A" : !fabric.dtensor<f32, [16, 24]>
    %b = fabric.dist "B" : !fabric.dtensor<f32, [24, 16]>
    %r = fabric.kernel @gemm(%a, %b)
        : (!fabric.dtensor<f32, [16, 24]>, !fabric.dtensor<f32, [24, 16]>)
        -> !fabric.dtensor<f32, [16, 16]>
    fabric.yield %r : !fabric.dtensor<f32, [16, 16]>
  } -> !fabric.dtensor<f32, [16, 16]>
  %h = fabric.rect shape [1, 1] {
    %g1 = fabric.dist "G1" : !fabric.dtensor<f32, [16]>
    %r2 = fabric.kernel @rmsnorm(%x, %g1)
        : (!fabric.dtensor<f32, [16, 16]>, !fabric.dtensor<f32, [16]>)
        -> !fabric.dtensor<f32, [16, 16]>
    fabric.yield %r2 : !fabric.dtensor<f32, [16, 16]>
  } -> !fabric.dtensor<f32, [16, 16]>
  %fx = fabric.rect shape [1, 1] {
    %w2 = fabric.dist "W2" : !fabric.dtensor<f32, [16, 16]>
    %r3 = fabric.kernel @gemm(%h, %w2)
        : (!fabric.dtensor<f32, [16, 16]>, !fabric.dtensor<f32, [16, 16]>)
        -> !fabric.dtensor<f32, [16, 16]>
    fabric.yield %r3 : !fabric.dtensor<f32, [16, 16]>
  } -> !fabric.dtensor<f32, [16, 16]>
  fabric.rect shape [1, 1] {
    %y = fabric.kernel @add(%x, %fx)
        : (!fabric.dtensor<f32, [16, 16]>, !fabric.dtensor<f32, [16, 16]>)
        -> !fabric.dtensor<f32, [16, 16]>
    fabric.collect "Y", %y : !fabric.dtensor<f32, [16, 16]>
    fabric.yield
  }
}
