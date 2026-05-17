// CerebrasHLO P3 — single-PE fused attention.
// O = softmax(Q Kᵀ / √D) V, with Q/K/V/O all 16x16 f32.
fabric.program dims [8, 3] {
  fabric.rect shape [1, 1] {
    %q = fabric.dist "Q" : !fabric.dtensor<f32, [16, 16]>
    %k = fabric.dist "K" : !fabric.dtensor<f32, [16, 16]>
    %v = fabric.dist "V" : !fabric.dtensor<f32, [16, 16]>
    %o = fabric.kernel @attention(%q, %k, %v)
        : (!fabric.dtensor<f32, [16, 16]>, !fabric.dtensor<f32, [16, 16]>,
           !fabric.dtensor<f32, [16, 16]>)
        -> !fabric.dtensor<f32, [16, 16]>
    fabric.collect "O", %o : !fabric.dtensor<f32, [16, 16]>
    fabric.yield
  }
}
