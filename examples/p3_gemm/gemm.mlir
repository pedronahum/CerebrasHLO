// CerebrasHLO P3 — a spatial GEMM on a 4x4 PE rectangle.
// C = A @ B, 56x56 f32 (= 4x4 grid of 14x14 tiles, SUMMA).
fabric.program dims [11, 6] {
  fabric.rect shape [4, 4] {
    %a = fabric.dist "A" : !fabric.dtensor<f32, [56, 56]>
    %b = fabric.dist "B" : !fabric.dtensor<f32, [56, 56]>
    %c = fabric.kernel @gemm(%a, %b)
        : (!fabric.dtensor<f32, [56, 56]>, !fabric.dtensor<f32, [56, 56]>)
        -> !fabric.dtensor<f32, [56, 56]>
    fabric.collect "C", %c : !fabric.dtensor<f32, [56, 56]>
    fabric.yield
  }
}
