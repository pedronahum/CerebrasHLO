// CerebrasHLO — a row-replicated composed pipeline (DESIGN.md §17.5 step 5):
// @gemm -> @rmsnorm with every activation row-sharded `shard [4,1]`. The
// composer reads the uniform layout and emits the 2-stage chain on a 2x4 PE
// grid — 4 independent rows, each computing 16 of the 64 output rows. A is
// distributed row-wise across the rows, the weight B and the gamma G are
// replicated onto every row, and Y is gathered. The streamed intermediate
// stays on-fabric within each row; there is no inter-row routing.
fabric.program dims [11, 6] {
  %c = fabric.rect shape [1, 1] {
    %a = fabric.dist "A" : !fabric.dtensor<f32, [64, 16], shard [4, 1]>
    %b = fabric.dist "B" : !fabric.dtensor<f32, [16, 16]>
    %r = fabric.kernel @gemm(%a, %b)
        : (!fabric.dtensor<f32, [64, 16], shard [4, 1]>,
           !fabric.dtensor<f32, [16, 16]>)
        -> !fabric.dtensor<f32, [64, 16], shard [4, 1]>
    fabric.yield %r : !fabric.dtensor<f32, [64, 16], shard [4, 1]>
  } -> !fabric.dtensor<f32, [64, 16], shard [4, 1]>
  fabric.rect shape [1, 1] {
    %g = fabric.dist "G" : !fabric.dtensor<f32, [16]>
    %r2 = fabric.kernel @rmsnorm(%c, %g)
        : (!fabric.dtensor<f32, [64, 16], shard [4, 1]>,
           !fabric.dtensor<f32, [16]>)
        -> !fabric.dtensor<f32, [64, 16], shard [4, 1]>
    fabric.collect "Y", %r2 : !fabric.dtensor<f32, [64, 16], shard [4, 1]>
    fabric.yield
  }
}
