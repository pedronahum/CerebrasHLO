// CerebrasHLO — a composed attention -> rmsnorm pipeline (a real transformer
// sub-block fragment). rect-0 runs @attention; rect-1 runs @rmsnorm on the
// attention output. The emitter generates the composed on-fabric program.
fabric.program dims [11, 3] {
  %o = fabric.rect shape [1, 1] {
    %q = fabric.dist "Q" : !fabric.dtensor<f32, [16, 32]>
    %k = fabric.dist "K" : !fabric.dtensor<f32, [16, 32]>
    %v = fabric.dist "V" : !fabric.dtensor<f32, [16, 32]>
    %r = fabric.kernel @attention(%q, %k, %v)
        : (!fabric.dtensor<f32, [16, 32]>, !fabric.dtensor<f32, [16, 32]>,
           !fabric.dtensor<f32, [16, 32]>)
        -> !fabric.dtensor<f32, [16, 32]>
    fabric.yield %r : !fabric.dtensor<f32, [16, 32]>
  } -> !fabric.dtensor<f32, [16, 32]>
  fabric.rect shape [1, 1] {
    %g = fabric.dist "G" : !fabric.dtensor<f32, [32]>
    %r2 = fabric.kernel @rmsnorm(%o, %g)
        : (!fabric.dtensor<f32, [16, 32]>, !fabric.dtensor<f32, [32]>)
        -> !fabric.dtensor<f32, [16, 32]>
    fabric.collect "Y", %r2 : !fabric.dtensor<f32, [16, 32]>
    fabric.yield
  }
}
