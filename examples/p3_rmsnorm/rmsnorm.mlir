// CerebrasHLO P3 — single-PE RMS normalisation.
// Y[r,:] = X[r,:] / sqrt(mean(X[r,:]²) + eps) · gamma.  X/Y are 16x32 f32,
// gamma is 32 f32.
fabric.program dims [8, 3] {
  fabric.rect shape [1, 1] {
    %x = fabric.dist "X" : !fabric.dtensor<f32, [16, 32]>
    %g = fabric.dist "G" : !fabric.dtensor<f32, [32]>
    %y = fabric.kernel @rmsnorm(%x, %g)
        : (!fabric.dtensor<f32, [16, 32]>, !fabric.dtensor<f32, [32]>)
        -> !fabric.dtensor<f32, [16, 32]>
    fabric.collect "Y", %y : !fabric.dtensor<f32, [16, 32]>
    fabric.yield
  }
}
