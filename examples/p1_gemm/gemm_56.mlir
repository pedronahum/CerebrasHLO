// CerebrasHLO single-PE GEMM at M=K=N=56 — baseline for the head-to-head
// against the 16-PE p3_gemm_subrect SUMMA at the same size.
fabric.program dims [8, 3] {
  fabric.rect shape [1, 1] {
    %a = fabric.dist "A" : !fabric.dtensor<f32, [56, 56]>
    %b = fabric.dist "B" : !fabric.dtensor<f32, [56, 56]>
    %c = fabric.kernel @gemm(%a, %b)
        : (!fabric.dtensor<f32, [56, 56]>, !fabric.dtensor<f32, [56, 56]>)
        -> !fabric.dtensor<f32, [56, 56]>
    fabric.collect "C", %c : !fabric.dtensor<f32, [56, 56]>
    fabric.yield
  }
}
