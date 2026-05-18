// CerebrasHLO — a composed fan-in pipeline: two independent @gemm producers
// whose results are joined by an @add. This is a converging route DAG: the
// final rectangle consumes two earlier rectangles. The emitter detects the
// topology, places the join between the producers, and routes two colors that
// converge on it (the residual-add arity).
fabric.program dims [12, 3] {
  %ca = fabric.rect shape [1, 1] {
    %a0 = fabric.dist "A0" : !fabric.dtensor<f32, [16, 24]>
    %b0 = fabric.dist "B0" : !fabric.dtensor<f32, [24, 16]>
    %r0 = fabric.kernel @gemm(%a0, %b0)
        : (!fabric.dtensor<f32, [16, 24]>, !fabric.dtensor<f32, [24, 16]>)
        -> !fabric.dtensor<f32, [16, 16]>
    fabric.yield %r0 : !fabric.dtensor<f32, [16, 16]>
  } -> !fabric.dtensor<f32, [16, 16]>
  %cb = fabric.rect shape [1, 1] {
    %a1 = fabric.dist "A1" : !fabric.dtensor<f32, [16, 20]>
    %b1 = fabric.dist "B1" : !fabric.dtensor<f32, [20, 16]>
    %r1 = fabric.kernel @gemm(%a1, %b1)
        : (!fabric.dtensor<f32, [16, 20]>, !fabric.dtensor<f32, [20, 16]>)
        -> !fabric.dtensor<f32, [16, 16]>
    fabric.yield %r1 : !fabric.dtensor<f32, [16, 16]>
  } -> !fabric.dtensor<f32, [16, 16]>
  fabric.rect shape [1, 1] {
    %y = fabric.kernel @add(%ca, %cb)
        : (!fabric.dtensor<f32, [16, 16]>, !fabric.dtensor<f32, [16, 16]>)
        -> !fabric.dtensor<f32, [16, 16]>
    fabric.collect "Y", %y : !fabric.dtensor<f32, [16, 16]>
    fabric.yield
  }
}
