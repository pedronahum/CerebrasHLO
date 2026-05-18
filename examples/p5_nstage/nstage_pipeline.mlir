// CerebrasHLO — a composed 3-stage linear pipeline: @gemm -> @rmsnorm ->
// @rmsnorm. The emitter places the 3 stages on a 1x3 PE row and routes 2 hop
// colors; each stage's result streams to the next, never touching the host.
fabric.program dims [12, 3] {
  %c = fabric.rect shape [1, 1] {
    %a = fabric.dist "A" : !fabric.dtensor<f32, [16, 24]>
    %b = fabric.dist "B" : !fabric.dtensor<f32, [24, 16]>
    %r = fabric.kernel @gemm(%a, %b)
        : (!fabric.dtensor<f32, [16, 24]>, !fabric.dtensor<f32, [24, 16]>)
        -> !fabric.dtensor<f32, [16, 16]>
    fabric.yield %r : !fabric.dtensor<f32, [16, 16]>
  } -> !fabric.dtensor<f32, [16, 16]>
  %d = fabric.rect shape [1, 1] {
    %g1 = fabric.dist "G1" : !fabric.dtensor<f32, [16]>
    %r2 = fabric.kernel @rmsnorm(%c, %g1)
        : (!fabric.dtensor<f32, [16, 16]>, !fabric.dtensor<f32, [16]>)
        -> !fabric.dtensor<f32, [16, 16]>
    fabric.yield %r2 : !fabric.dtensor<f32, [16, 16]>
  } -> !fabric.dtensor<f32, [16, 16]>
  fabric.rect shape [1, 1] {
    %g2 = fabric.dist "G2" : !fabric.dtensor<f32, [16]>
    %r3 = fabric.kernel @rmsnorm(%d, %g2)
        : (!fabric.dtensor<f32, [16, 16]>, !fabric.dtensor<f32, [16]>)
        -> !fabric.dtensor<f32, [16, 16]>
    fabric.collect "Y", %r3 : !fabric.dtensor<f32, [16, 16]>
    fabric.yield
  }
}
