// CerebrasHLO — a row-replicated composed residual block (DESIGN.md §17.5
// step 5): y = x + f(x), with x = A@B and f = RMS norm, every activation
// row-sharded `shard [4,1]`. This is a non-linear (diamond) route DAG — x
// fans out to both the sublayer and the add, which fans them back in. The
// generic graph composer reads the uniform layout and row-replicates its
// boustrophedon placement across 4 PE bands: each band runs the whole
// diamond on 16 of the 64 rows. A is distributed row-wise, the weight B and
// the gamma G are replicated, Y is gathered; no inter-band routing.
fabric.program dims [11, 10] {
  %x = fabric.rect shape [1, 1] {
    %a = fabric.dist "A" : !fabric.dtensor<f32, [64, 24], shard [4, 1]>
    %b = fabric.dist "B" : !fabric.dtensor<f32, [24, 16]>
    %r = fabric.kernel @gemm(%a, %b)
        : (!fabric.dtensor<f32, [64, 24], shard [4, 1]>,
           !fabric.dtensor<f32, [24, 16]>)
        -> !fabric.dtensor<f32, [64, 16], shard [4, 1]>
    fabric.yield %r : !fabric.dtensor<f32, [64, 16], shard [4, 1]>
  } -> !fabric.dtensor<f32, [64, 16], shard [4, 1]>
  %fx = fabric.rect shape [1, 1] {
    %g = fabric.dist "G" : !fabric.dtensor<f32, [16]>
    %r2 = fabric.kernel @rmsnorm(%x, %g)
        : (!fabric.dtensor<f32, [64, 16], shard [4, 1]>,
           !fabric.dtensor<f32, [16]>)
        -> !fabric.dtensor<f32, [64, 16], shard [4, 1]>
    fabric.yield %r2 : !fabric.dtensor<f32, [64, 16], shard [4, 1]>
  } -> !fabric.dtensor<f32, [64, 16], shard [4, 1]>
  fabric.rect shape [1, 1] {
    %y = fabric.kernel @add(%x, %fx)
        : (!fabric.dtensor<f32, [64, 16], shard [4, 1]>,
           !fabric.dtensor<f32, [64, 16], shard [4, 1]>)
        -> !fabric.dtensor<f32, [64, 16], shard [4, 1]>
    fabric.collect "Y", %y : !fabric.dtensor<f32, [64, 16], shard [4, 1]>
    fabric.yield
  }
}
