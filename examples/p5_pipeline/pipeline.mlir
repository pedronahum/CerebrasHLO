// CerebrasHLO B-2 — a composed 2-kernel pipeline in Fabric IR.
// rect-0 runs @gemm; rect-1 runs @rmsnorm on the gemm result. The emitter
// composes them into one on-fabric program — the gemm output streams across
// the fabric directly into rmsnorm.
fabric.program dims [11, 3] {
  %c = fabric.rect shape [1, 1] {
    %a = fabric.dist "A" : !fabric.dtensor<f32, [16, 16]>
    %b = fabric.dist "B" : !fabric.dtensor<f32, [16, 16]>
    %r = fabric.kernel @gemm(%a, %b)
        : (!fabric.dtensor<f32, [16, 16]>, !fabric.dtensor<f32, [16, 16]>)
        -> !fabric.dtensor<f32, [16, 16]>
    fabric.yield %r : !fabric.dtensor<f32, [16, 16]>
  } -> !fabric.dtensor<f32, [16, 16]>
  fabric.rect shape [1, 1] {
    %g = fabric.dist "G" : !fabric.dtensor<f32, [16]>
    %r2 = fabric.kernel @rmsnorm(%c, %g)
        : (!fabric.dtensor<f32, [16, 16]>, !fabric.dtensor<f32, [16]>)
        -> !fabric.dtensor<f32, [16, 16]>
    fabric.collect "Y", %r2 : !fabric.dtensor<f32, [16, 16]>
    fabric.yield
  }
}
