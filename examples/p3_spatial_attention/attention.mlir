// CerebrasHLO P3 — spatial multi-PE attention on a 4x4 PE rectangle.
// O = softmax(Q Kᵀ / √D) V.  Q/K/V/O are 64x32 f32; the 64 query rows are
// split across the 16 PEs (4 rows each), K/V replicated to every PE.
fabric.program dims [11, 6] {
  fabric.rect shape [4, 4] {
    %q = fabric.dist "Q" : !fabric.dtensor<f32, [64, 32]>
    %k = fabric.dist "K" : !fabric.dtensor<f32, [64, 32]>
    %v = fabric.dist "V" : !fabric.dtensor<f32, [64, 32]>
    %o = fabric.kernel @attention(%q, %k, %v)
        : (!fabric.dtensor<f32, [64, 32]>, !fabric.dtensor<f32, [64, 32]>,
           !fabric.dtensor<f32, [64, 32]>)
        -> !fabric.dtensor<f32, [64, 32]>
    fabric.collect "O", %o : !fabric.dtensor<f32, [64, 32]>
    fabric.yield
  }
}
