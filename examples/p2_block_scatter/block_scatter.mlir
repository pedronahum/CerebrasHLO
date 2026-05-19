// CerebrasHLO — a 2-D on-fabric relayout scatter (DESIGN.md §17.3 — 2-D
// spatial stages, slice 1b). X is a `[64,64]` tensor resident on PE(0,0).
// The `fabric.relayout` re-shards it to `shard [4,4]` — a 16x16 block on
// each of the 16 PEs of a 4x4 tile — entirely over the fabric: PE(0,0)
// streams the blocks along a boustrophedon (snake) chain, each PE keeping
// its own block and forwarding the rest. No host scatter.
fabric.program dims [13, 13] {
  fabric.rect shape [4, 4] {
    %x = fabric.dist "X" : !fabric.dtensor<f32, [64, 64]>
    %y = fabric.relayout %x
       : !fabric.dtensor<f32, [64, 64]>
      -> !fabric.dtensor<f32, [64, 64], shard [4, 4]>
    fabric.collect "Y", %y : !fabric.dtensor<f32, [64, 64], shard [4, 4]>
    fabric.yield
  }
}
