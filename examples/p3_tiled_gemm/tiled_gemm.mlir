// CerebrasHLO — a row-tiled GEMM: C[64,16] = A[64,16] @ B[16,16], with the
// 64 rows of A (and C) split across a 1x4 PE strip — 16 rows per PE. A
// non-square `fabric.rect shape [T, 1]` selects the row-tiled emitter: each
// PE runs an independent GEMM on its row slab (A distributed row-wise, B
// replicated, C gathered — no inter-PE routing). The first tiling primitive.
fabric.program dims [13, 3] {
  fabric.rect shape [4, 1] {
    %a = fabric.dist "A" : !fabric.dtensor<f32, [64, 16]>
    %b = fabric.dist "B" : !fabric.dtensor<f32, [16, 16]>
    %c = fabric.kernel @gemm(%a, %b)
        : (!fabric.dtensor<f32, [64, 16]>, !fabric.dtensor<f32, [16, 16]>)
        -> !fabric.dtensor<f32, [64, 16]>
    fabric.collect "C", %c : !fabric.dtensor<f32, [64, 16]>
    fabric.yield
  }
}
