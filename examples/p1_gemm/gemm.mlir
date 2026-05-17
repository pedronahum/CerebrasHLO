// CerebrasHLO P1 vertical slice — single-PE GEMM in Fabric IR.
// C = A @ B, 16x16 f32, on a 1x1 PE rectangle.
fabric.program dims [8, 3] {
  fabric.rect shape [1, 1] {
    %a = fabric.dist "A" : !fabric.dtensor<f32, [16, 16]>
    %b = fabric.dist "B" : !fabric.dtensor<f32, [16, 16]>
    %c = fabric.kernel @gemm(%a, %b)
        : (!fabric.dtensor<f32, [16, 16]>, !fabric.dtensor<f32, [16, 16]>)
        -> !fabric.dtensor<f32, [16, 16]>
    fabric.collect "C", %c : !fabric.dtensor<f32, [16, 16]>
    fabric.yield
  }
}
