// CerebrasHLO — a row-tiled RMS-norm: Y[64,16] = rmsnorm(X[64,16], G[16]),
// the 64 rows split across a 1x4 PE strip (16 rows per PE). rmsnorm is
// per-row, so each PE normalizes its slab independently: X distributed
// row-wise, the gamma G replicated, Y gathered. Tiling increment 2.
fabric.program dims [13, 3] {
  fabric.rect shape [4, 1] {
    %x = fabric.dist "X" : !fabric.dtensor<f32, [64, 16]>
    %g = fabric.dist "G" : !fabric.dtensor<f32, [16]>
    %y = fabric.kernel @rmsnorm(%x, %g)
        : (!fabric.dtensor<f32, [64, 16]>, !fabric.dtensor<f32, [16]>)
        -> !fabric.dtensor<f32, [64, 16]>
    fabric.collect "Y", %y : !fabric.dtensor<f32, [64, 16]>
    fabric.yield
  }
}
