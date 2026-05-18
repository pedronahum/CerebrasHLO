// CerebrasHLO — two stacked residual blocks: y = block2(block1(x)), where
// block(z) = z + rmsnorm(z) and x = gemm(A, B). This is an arbitrary route
// DAG with two diamonds in series (two @add joins, fan-out at each block's
// input) — no special-case composer matches it, so the emitter falls through
// to the generic graph composer (DESIGN.md §12.6).
fabric.program dims [14, 3] {
  %x = fabric.rect shape [1, 1] {
    %a = fabric.dist "A" : !fabric.dtensor<f32, [16, 24]>
    %b = fabric.dist "B" : !fabric.dtensor<f32, [24, 16]>
    %r = fabric.kernel @gemm(%a, %b)
        : (!fabric.dtensor<f32, [16, 24]>, !fabric.dtensor<f32, [24, 16]>)
        -> !fabric.dtensor<f32, [16, 16]>
    fabric.yield %r : !fabric.dtensor<f32, [16, 16]>
  } -> !fabric.dtensor<f32, [16, 16]>
  %h1 = fabric.rect shape [1, 1] {
    %g1 = fabric.dist "G1" : !fabric.dtensor<f32, [16]>
    %r1 = fabric.kernel @rmsnorm(%x, %g1)
        : (!fabric.dtensor<f32, [16, 16]>, !fabric.dtensor<f32, [16]>)
        -> !fabric.dtensor<f32, [16, 16]>
    fabric.yield %r1 : !fabric.dtensor<f32, [16, 16]>
  } -> !fabric.dtensor<f32, [16, 16]>
  %a1 = fabric.rect shape [1, 1] {
    %r2 = fabric.kernel @add(%x, %h1)
        : (!fabric.dtensor<f32, [16, 16]>, !fabric.dtensor<f32, [16, 16]>)
        -> !fabric.dtensor<f32, [16, 16]>
    fabric.yield %r2 : !fabric.dtensor<f32, [16, 16]>
  } -> !fabric.dtensor<f32, [16, 16]>
  %h2 = fabric.rect shape [1, 1] {
    %g2 = fabric.dist "G2" : !fabric.dtensor<f32, [16]>
    %r3 = fabric.kernel @rmsnorm(%a1, %g2)
        : (!fabric.dtensor<f32, [16, 16]>, !fabric.dtensor<f32, [16]>)
        -> !fabric.dtensor<f32, [16, 16]>
    fabric.yield %r3 : !fabric.dtensor<f32, [16, 16]>
  } -> !fabric.dtensor<f32, [16, 16]>
  fabric.rect shape [1, 1] {
    %r4 = fabric.kernel @add(%a1, %h2)
        : (!fabric.dtensor<f32, [16, 16]>, !fabric.dtensor<f32, [16, 16]>)
        -> !fabric.dtensor<f32, [16, 16]>
    fabric.collect "Y", %r4 : !fabric.dtensor<f32, [16, 16]>
    fabric.yield
  }
}
