// CerebrasHLO — a composed fan-out pipeline: a @gemm root whose result is
// broadcast to two independent leaf stages (a @rmsnorm and a @gemm). This is
// a one-level route DAG, not a linear chain: both leaf rectangles consume the
// root rectangle's result. The emitter detects the topology and generates a
// single multicast color down the PE row.
fabric.program dims [12, 3] {
  %c = fabric.rect shape [1, 1] {
    %a = fabric.dist "A" : !fabric.dtensor<f32, [16, 24]>
    %b = fabric.dist "B" : !fabric.dtensor<f32, [24, 16]>
    %r = fabric.kernel @gemm(%a, %b)
        : (!fabric.dtensor<f32, [16, 24]>, !fabric.dtensor<f32, [24, 16]>)
        -> !fabric.dtensor<f32, [16, 16]>
    fabric.yield %r : !fabric.dtensor<f32, [16, 16]>
  } -> !fabric.dtensor<f32, [16, 16]>
  fabric.rect shape [1, 1] {
    %g1 = fabric.dist "G1" : !fabric.dtensor<f32, [16]>
    %y1 = fabric.kernel @rmsnorm(%c, %g1)
        : (!fabric.dtensor<f32, [16, 16]>, !fabric.dtensor<f32, [16]>)
        -> !fabric.dtensor<f32, [16, 16]>
    fabric.collect "Y1", %y1 : !fabric.dtensor<f32, [16, 16]>
    fabric.yield
  }
  fabric.rect shape [1, 1] {
    %w2 = fabric.dist "W2" : !fabric.dtensor<f32, [16, 8]>
    %y2 = fabric.kernel @gemm(%c, %w2)
        : (!fabric.dtensor<f32, [16, 16]>, !fabric.dtensor<f32, [16, 8]>)
        -> !fabric.dtensor<f32, [16, 8]>
    fabric.collect "Y2", %y2 : !fabric.dtensor<f32, [16, 8]>
    fabric.yield
  }
}
