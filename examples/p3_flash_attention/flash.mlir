// CerebrasHLO P3 — on-fabric flash attention on a 4x4 PE rectangle.
// O = softmax(Q Kᵀ / √D) V.  Q/K/V/O are 64x32 f32; keys tiled 4-way across
// the grid columns, queries 4-way across the rows; the softmax reduction runs
// on the fabric (collectives_2d two-pass).
fabric.program dims [11, 6] {
  fabric.rect shape [4, 4] {
    %q = fabric.dist "Q" : !fabric.dtensor<f32, [64, 32]>
    %k = fabric.dist "K" : !fabric.dtensor<f32, [64, 32]>
    %v = fabric.dist "V" : !fabric.dtensor<f32, [64, 32]>
    %o = fabric.kernel @flash_attention(%q, %k, %v)
        : (!fabric.dtensor<f32, [64, 32]>, !fabric.dtensor<f32, [64, 32]>,
           !fabric.dtensor<f32, [64, 32]>)
        -> !fabric.dtensor<f32, [64, 32]>
    fabric.collect "O", %o : !fabric.dtensor<f32, [64, 32]>
    fabric.yield
  }
}
